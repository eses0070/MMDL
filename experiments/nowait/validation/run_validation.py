"""Resumable batched MMMU validation for the completed LoRA adapter."""
import argparse
from collections import defaultdict
from copy import deepcopy
from datetime import datetime, timezone
import fcntl
from itertools import batched
import json
from pathlib import Path
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASELINE = ROOT / "code/MMDL-official-vllm"
PILOT = HERE.parent / "pilot"
UPSTREAM = BASELINE / "upstream/evaluation/mmmu"
sys.path[:0] = [str(BASELINE), str(PILOT), str(UPSTREAM)]

from checkpointing import append_checkpoint, atomic_json, contract_hash, load_checkpoint
from force_answer import FORCE, PREFIX, complete_open
from nowait_mask import PARAM
import nowait_pilot as pilot
from rescore_mc_rules import extract_terminal
from repetition_guard import RepetitionGuard, POLICY
from run import JUDGE_SYSTEM, read_rows, task_for

MAX_SEQS = 32
FORCE_AT = 7500
MAX_TOKENS = 8192
SMOKE = {
    "validation_Accounting_1": 8,
    "validation_Geography_22": 8,
    "validation_Basic_Medical_Science_14": 8,
    "validation_Accounting_2": FORCE_AT,
    "validation_Chemistry_20": FORCE_AT,
}
PREPARED = ROOT / "results/sft/validation/data"


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def rows_from(path):
    with path.open() as handle:
        return list(map(json.loads, handle))


def messages_for(row):
    messages = deepcopy(row["messages"])
    paths = {Path(p).name: PREPARED / p for p in row["image_path"]}
    for message in messages:
        for part in message["content"]:
            if part["type"] == "image":
                part["image"] = str(paths[Path(part["image"]).name])
    return messages


def choice_options(row):
    # Decoding only receives letters present in the source question.
    return {key: row[key] for key in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if key in row}



def guard_evidence(ids, tokenizer, boundary):
    if not ids or len(ids) > boundary or ids[-1] != tokenizer.pad_token_id:
        return None
    guard = RepetitionGuard()
    interval = POLICY["check_every_tokens"]
    for count in range(POLICY["min_tokens"], len(ids), interval):
        prefix = tokenizer.decode(ids[:count], skip_special_tokens=True,
                                  clean_up_tokenization_spaces=False)
        if evidence := guard.check(prefix, count):
            return evidence if count == len(ids) - 1 else None
    return None

def inspect_output(answer, tokenizer, boundary, options, blocked):
    ids = list(answer.token_ids)
    if answer.finish_reason not in {"stop", "length"} or len(ids) > MAX_TOKENS:
        raise ValueError("Generation did not finish with EOS or the configured length cap")
    prefix_ids = tokenizer.encode(PREFIX, add_special_tokens=False)
    if set(ids[:boundary]).intersection(blocked):
        raise ValueError("NoWait emitted a blocked reasoning token")
    switched = len(ids) > boundary
    prefix_complete = ids[boundary:boundary + len(prefix_ids)] == prefix_ids
    stop_ids = {tokenizer.eos_token_id, tokenizer.pad_token_id}
    phase = "REASONING"
    gen = answer.text.split("</think>")[-1].strip()
    actual_text = None
    success = None
    if switched:
        observed = ids[boundary:boundary + len(prefix_ids)]
        if observed != prefix_ids[:len(observed)]:
            raise ValueError("Forced prefix not present at the requested offset")
        tail = ids[boundary + len(prefix_ids):]
        terminal = bool(tail) and tail[-1] in stop_ids and answer.finish_reason == "stop"
        answer_tokens = tail[:-1] if terminal else tail
        actual_text = tokenizer.decode(answer_tokens, skip_special_tokens=True,
                                       clean_up_tokenization_spaces=False).strip()
        extracted = extract_terminal(actual_text, options)[0] if options else complete_open(actual_text)
        success = bool(prefix_complete and terminal and extracted)
        phase = "FINISHED" if success else ("FINAL_ANSWER" if prefix_complete else "FORCE_PREFIX")
        gen = actual_text if success else ""
    elif answer.finish_reason == "stop":
        phase = "FINISHED"
    return dict(gen=gen, switched=switched, forced_answer=actual_text,
                forced_answer_success=success, final_state=phase,
                prefix_complete=switched and prefix_complete, generated_token_ids=ids,
                generated_tokens=len(ids), eos_emitted=bool(ids) and ids[-1] in stop_ids)


def generate(output, seed, adapter, smoke=False):
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    from run_mmmu import prepare_inputs_for_vllm

    manifest = PREPARED / "validation.jsonl"
    rows = rows_from(manifest)
    if smoke:
        rows = [row for row in rows if row["index"] in SMOKE]
    if len(rows) != (len(SMOKE) if smoke else 900):
        raise ValueError("Unexpected validation size")
    tokenizer, catalog = pilot.block_tokens()
    previous = pilot.read_json(HERE.parent / "records/run_config.json")
    if catalog["blocked_ids_sha256"] != previous["blocked_ids_sha256"]:
        raise ValueError("NoWait token list differs from the existing NoWait run")
    blocked = [row["id"] for row in catalog["blocked"]]
    engine_args = dict(pilot.STUDENT_ENGINE, seed=seed, max_num_seqs=MAX_SEQS,
                       enable_lora=True, max_lora_rank=16, logits_processors=["force_answer:ForceAnswerMask"])
    # Leave extra room for large multimodal prefill allocations on recovery.
    if seed == 42:
        engine_args["gpu_memory_utilization"] = 0.86
    sampling = dict(pilot.GENERATION, seed=seed, max_tokens=MAX_TOKENS)
    contract = dict(selected_ids=[row["index"] for row in rows], dataset_sha256=pilot.sha(manifest),
                    adapter_sha256=pilot.sha(adapter / "adapter_model.safetensors"),
                    adapter_config_sha256=pilot.sha(adapter / "adapter_config.json"),
                    engine=engine_args, sampling=sampling, boundary=FORCE_AT,
                    smoke_boundaries=SMOKE if smoke else None, blocked_ids_sha256=catalog["blocked_ids_sha256"],
                    model_files=pilot.snapshot_files(pilot.STUDENT), repetition_guard=POLICY,
                    code={p.name: pilot.sha(p) for p in (Path(__file__), HERE/"force_answer.py",
                                                        PILOT/"nowait_mask.py", PILOT/"nowait_pilot.py",
                                                        UPSTREAM/"run_mmmu.py", BASELINE/"repetition_guard.py",
                                                        BASELINE/"rescore_mc_rules.py", BASELINE/"run.py")})
    config = output / "run_config.json"
    digest = contract_hash(contract)
    if config.exists():
        frozen = json.loads(config.read_text())
        stored = frozen["checkpoint_contract"]
        if frozen["checkpoint_contract_hash"] != digest:
            adjusted = deepcopy(contract)
            adjusted["engine"]["gpu_memory_utilization"] = stored["engine"]["gpu_memory_utilization"]
            adjusted["code"][Path(__file__).name] = stored["code"][Path(__file__).name]
            if seed != 42 or adjusted != stored or stored["engine"]["gpu_memory_utilization"] != 0.90:
                raise ValueError("Generation checkpoint configuration changed")
            atomic_json(output / "runtime-recovery.json", {
                "reason": "CUDA out of memory during multimodal prefill",
                "original_engine": stored["engine"], "resumed_engine": engine_args,
            })
            digest = frozen["checkpoint_contract_hash"]
        pilot.indexed(output / "predictions.jsonl", repair=True)
        saved = load_checkpoint(output, stored)
    else:
        atomic_json(config, dict(checkpoint_contract=contract,
                                checkpoint_contract_hash=digest, started_at=utcnow()))
        atomic_json(output / "blocked_tokens.json", catalog)
        saved = []
    if len(saved) == len(rows):
        print("Generation complete", len(saved))
        return

    processor = AutoProcessor.from_pretrained(pilot.STUDENT, local_files_only=True)
    llm = LLM(**engine_args)
    request = LoRARequest("mmdl-sft", 1, str(adapter))
    with (output / "predictions.jsonl").open("a", encoding="utf-8") as handle:
        for batch in batched(rows[len(saved):], MAX_SEQS):
            started = perf_counter()
            inputs, params, boundaries = [], [], []
            for row in batch:
                boundary = SMOKE[row["index"]] if smoke else FORCE_AT
                boundaries.append(boundary)
                inputs.append(prepare_inputs_for_vllm(messages_for(row), processor))
                params.append(SamplingParams(**sampling, extra_args={
                    PARAM: blocked, FORCE: dict(at=boundary, choices=list(choice_options(row))),
                }))
            predictions = llm.generate(inputs, sampling_params=params, lora_request=request)
            elapsed = (perf_counter() - started) / len(batch)
            for row, response, boundary in zip(batch, predictions, boundaries, strict=True):
                answer = response.outputs[0]
                detail = inspect_output(answer, tokenizer, boundary, choice_options(row), blocked)
                record = dict(question_id=row["index"], annotation=row["annotation"],
                              result=dict(gen=detail.pop("gen"), gen_raw=answer.text),
                              finish_reason=answer.finish_reason, stop_reason=answer.stop_reason,
                              request_seed=seed, force_answer_at=boundary,
                              elapsed_seconds=elapsed, input_tokens=len(response.prompt_token_ids),
                              checkpoint_contract_hash=digest, **detail)
                if evidence := guard_evidence(record["generated_token_ids"], tokenizer, boundary):
                    record.update(finish_reason="repetition_abort", repetition_evidence=evidence,
                                  prediction=None, correct=False, judge_skipped=True)
                    record["result"]["gen"] = ""
                append_checkpoint(handle, record)
                saved.append(record)
                print(f"Saved {len(saved)}/{len(rows)} {row['index']} {answer.finish_reason}"
                      f" tokens={record['generated_tokens']} switch={record['forced_answer_success']}", flush=True)


def grade(output):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    generations = read_rows(output / "predictions.jsonl")
    contract = json.loads((output / "run_config.json").read_text())["checkpoint_contract"]
    if [r["question_id"] for r in generations] != contract["selected_ids"]:
        raise ValueError("Generation needs to finish before judging")
    judge_path = output / "judgments.jsonl"
    existing = list(pilot.indexed(judge_path, repair=True).values())
    if [r["question_id"] for r in existing] != [r["question_id"] for r in generations[:len(existing)]]:
        raise ValueError("Judgment checkpoint IDs differ from generation order")
    judge_contract = dict(generation=pilot.sha(output / "predictions.jsonl"),
                          judge=pilot.snapshot_files(pilot.JUDGE), engine=pilot.JUDGE_ENGINE,
                          sampling=pilot.JUDGE_SAMPLING, system=JUDGE_SYSTEM,
                          code=pilot.sha(Path(__file__)))
    pilot.freeze(output / "judge_config.json", judge_contract)
    if len(existing) == len(generations):
        return
    tokenizer = AutoTokenizer.from_pretrained(pilot.JUDGE, local_files_only=True)
    params = SamplingParams(**pilot.JUDGE_SAMPLING)
    engine = LLM(**pilot.JUDGE_ENGINE)

    def judge(task):
        prompt = tokenizer.apply_chat_template(
            [{"role": "system", "content": JUDGE_SYSTEM},
             {"role": "user", "content": json.dumps(task, ensure_ascii=False)}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        size = len(tokenizer.encode(prompt, add_special_tokens=False))
        if size + pilot.JUDGE_SAMPLING["max_tokens"] > pilot.JUDGE_ENGINE["max_model_len"]:
            raise ValueError("Judge context exceeded")
        answer = engine.generate([prompt], params, use_tqdm=False)[0].outputs[0]
        return dict(raw=answer.text, finish_reason=answer.finish_reason, input_tokens=size)

    with judge_path.open("a", encoding="utf-8") as handle:
        for index, row in enumerate(generations[len(existing):], 1 + len(existing)):
            start = perf_counter()
            if row["switched"] and not row["forced_answer_success"]:
                decision = dict(prediction=None, extracted=False, correct=False,
                                scoring_route="incomplete_forced_answer")
            else:
                decision = pilot.blind_judge(judge, row, dict(
                    gen=row["result"]["gen"], finish_reason=row["finish_reason"]))
                if decision["scoring_route"] == "judge_error_pending":
                    # Retain the failure separately from a valid abstention.
                    decision.update(prediction=None, extracted=False, correct=None)
            record = dict(question_id=row["question_id"], elapsed_seconds=perf_counter() - start, **decision)
            append_checkpoint(handle, record)
            print("Judged", index, len(generations), row["question_id"],
                  decision["scoring_route"], flush=True)


def summarize(output):
    generations = read_rows(output / "predictions.jsonl")
    judgments = read_rows(output / "judgments.jsonl")
    if [r["question_id"] for r in judgments] != [r["question_id"] for r in generations]:
        raise ValueError("Incomplete judgment coverage")
    categories = defaultdict(list)
    for generation, judgment in zip(generations, judgments, strict=True):
        categories[generation["annotation"]["category"]].append(judgment)
    switched = [r for r in generations if r["switched"]]
    by_id = {r["question_id"]: r for r in judgments}
    successful = sum(r["forced_answer_success"] and by_id[r["question_id"]]["extracted"]
                     for r in switched)
    config = json.loads((output / "run_config.json").read_text())
    previous = output / "summary.json"
    finished_at = json.loads(previous.read_text())["finished_at"] if previous.exists() else utcnow()

    def accuracy(rows):
        return 100 * sum(row["correct"] is True for row in rows) / len(rows)

    report = dict(seed=config["checkpoint_contract"]["sampling"]["seed"], count=len(judgments),
                  accuracy_pct=accuracy(judgments),
                  by_subject={subject: accuracy(rows) for subject, rows in sorted(categories.items())},
                  mean_generated_tokens=sum(r["generated_tokens"] for r in generations) / len(generations),
                  forced_count=len(switched), forced_completed=successful,
                  forced_success_pct=100 * successful / len(switched) if switched else None,
                  extraction_failures=sum(not r["extracted"] for r in judgments),
                  judge_errors=sum(r["correct"] is None for r in judgments),
                  generation_seconds=sum(r["elapsed_seconds"] for r in generations),
                  judging_seconds=sum(r["elapsed_seconds"] for r in judgments),
                  started_at=config["started_at"], finished_at=finished_at,
                  elapsed_seconds=(datetime.fromisoformat(finished_at) -
                                   datetime.fromisoformat(config["started_at"])).total_seconds())
    atomic_json(previous, report)
    return report


def verify_smoke(output):
    generations = read_rows(output / "predictions.jsonl")
    judgments = {r["question_id"]: r for r in read_rows(output / "judgments.jsonl")}
    kinds = set()
    normal = forced = 0
    for row in generations:
        print(row["question_id"], row["final_state"], row["finish_reason"],
              repr(row["forced_answer"]), "raw tail:", repr(row["result"]["gen_raw"][-250:]))
        if not row["switched"]:
            if row["force_answer_at"] == FORCE_AT and row["finish_reason"] == "stop" and row["eos_emitted"]:
                normal += 1
            continue
        if row["forced_answer_success"] and row["eos_emitted"]:
            task = task_for(row)
            if judgments[row["question_id"]]["extracted"]:
                kinds.add(task["kind"])
                forced += 1
    if not normal or kinds != {"multiple-choice", "open"}:
        raise ValueError(f"Smoke requires normal EOS and extractable forced MC/open answers: {normal}, {kinds}")
    atomic_json(output / "verified.json", dict(normal_eos=normal, forced_extracted=forced, kinds=sorted(kinds)))


def average(root):
    summaries = [json.loads((root / f"seed-{seed}/summary.json").read_text()) for seed in (3407, 42)]
    if any(r["count"] != 900 for r in summaries):
        raise ValueError("Expected two complete 900-question reports")
    scalar = ("accuracy_pct", "mean_generated_tokens", "forced_count", "forced_success_pct",
              "extraction_failures", "elapsed_seconds")
    means = {}
    for key in scalar:
        values = [r[key] for r in summaries if r[key] is not None]
        means[key] = sum(values) / len(values) if values else None
    means["by_subject"] = {key: sum(r["by_subject"][key] for r in summaries) / 2
                           for key in summaries[0]["by_subject"]}
    atomic_json(root / "two-seed-summary.json", dict(seeds=summaries, mean=means))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("generate", "grade", "summary", "verify-smoke", "average"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, choices=(3407, 42), default=3407)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.stage == "generate":
            generate(args.output, args.seed, args.adapter.resolve(), args.smoke)
        elif args.stage == "grade":
            grade(args.output)
        elif args.stage == "summary":
            summarize(args.output)
        elif args.stage == "verify-smoke":
            verify_smoke(args.output)
        else:
            average(args.output)


if __name__ == "__main__":
    main()
