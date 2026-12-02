"""Resumable full MMMU evaluation with concurrent guarded requests."""
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import datetime, timezone
from itertools import batched
from pathlib import Path
from statistics import mean, median
from time import perf_counter
import argparse
import json
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "experiments/nowait/validation"), str(HERE / "legacy")]
from run_validation import (PREPARED, pilot, messages_for, rows_from, FORCE_AT, FORCE, PARAM,
                            choice_options, inspect_output, guard_evidence)
from checkpointing import atomic_json, append_checkpoint, contract_hash
from force_answer import PREFIX
from mc_parser import decide
from rescore_mc_rules import extract_terminal
from run import JUDGE_SYSTEM, task_for, score
from streaming_guard import StreamingGuardEngine


TERMINAL_TAG = re.compile(r"(?:<answer>\s*([A-Z])\s*</answer>|\\boxed\{\s*([A-Z])\s*\})[.!]?\s*$")


def explicit_choice(text, options):
    tail = re.sub(r"(?:\s*</think>\s*)+$", "", text).rstrip()
    match = TERMINAL_TAG.search(tail)
    if match:
        key = match[1] or match[2]
        if key in options:
            return key, match[0]
    return None, None


def decision(row, evaluate, terminal_rules_only=False):
    raw = row["result"]["gen_raw"]
    candidate = (row.get("forced_answer") or "") if row.get("switched") else raw.strip()
    task = task_for(dict(annotation=row["annotation"], result={"gen": candidate}))
    gold = row["annotation"]["answer"]
    info = dict(task=task, prediction=None, correct=False, evidence=None, extracted=False)
    if row["finish_reason"] == "repetition_abort":
        return dict(info, route="repetition_abort", judge_error=None)
    if row.get("switched") and not row.get("forced_answer_success"):
        return dict(info, route="incomplete_forced_answer", judge_error=None)
    response = evaluate(task)
    judge_raw, finish = response["raw"], response["finish"]
    error = None
    try:
        if finish != "stop":
            raise ValueError("Judge generation incomplete")
        parsed = json.loads(judge_raw)
        verdict = score(parsed, task, gold)
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        error, verdict = str(exc), None
    info.update(judge=response, judge_error=error)
    if verdict is not None:
        return dict(info, correct=verdict, prediction=parsed["answer"], extracted=True,
                    route="judge", evidence=parsed["reason"])
    if task["kind"] == "open":
        return dict(info, route="open_unresolved")
    answer, route, evidence = extract_terminal(task["candidate_response"], task["options"])
    if terminal_rules_only:
        return dict(info, correct=answer == str(gold).strip().upper(), prediction=answer,
                    extracted=answer is not None, route=route, evidence=evidence)
    if answer is None and row["finish_reason"] == "stop" and not row.get("context_budget_limited", False):
        answer, evidence = explicit_choice(candidate, task["options"])
        if answer is not None:
            route = "explicit_terminal_tag"
    if answer is None:
        parsed = decide(question=task["question"], options=task["options"],
                        response=task["candidate_response"], finish_reason=row["finish_reason"],
                        context_budget_limited=row.get("context_budget_limited", False),
                        cached_raw=judge_raw, cached_finish=finish)
        answer, route, evidence = parsed["prediction"], "parser_v2:" + parsed["route"], parsed.get("evidence_quote")
    return dict(info, correct=answer == gold if answer is not None else False, prediction=answer,
                extracted=answer is not None, route=route, evidence=evidence)


def generate(out, seed, adapter, limit, nowait=False, source=None, vision_prefill_safe=False,
             max_new_tokens=pilot.GENERATION["max_tokens"], force_answer_at=FORCE_AT,
             ans_prefix=False, retry_length_from=None):
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    from run_mmmu import prepare_inputs_for_vllm

    test_manifest = source is not None
    source = source or PREPARED / "validation.jsonl"
    rows = rows_from(source)
    if test_manifest:
        provenance=pilot.read_json(source.with_name("provenance.json"))
        if (provenance["manifest_sha256"] != pilot.sha(source)
                or provenance["count"] != len(rows) or provenance["split"] != "test"):
            raise ValueError("Test manifest does not match its provenance")
    elif len(rows) != 900:
        raise ValueError("Expected 900 MMMU validation records")
    if len({row["index"] for row in rows}) != len(rows):
        raise ValueError("Duplicate question IDs")

    def prompt_for(row):
        if not test_manifest:
            return messages_for(row)
        messages = deepcopy(row["messages"])
        for message in messages:
            for part in message["content"]:
                if part["type"] == "image":
                    part["image"] = str((source.parent / part["image"]).resolve())
        return messages
    active_prefix = nowait or ans_prefix
    retry_hash = None
    if retry_length_from is not None:
        previous = pilot.read_json(retry_length_from / "generation-config.json")
        original_file = retry_length_from / "predictions.jsonl"
        original = pilot.indexed(original_file)
        if (previous["dataset"] != pilot.sha(source)
                or previous["sampling"]["max_tokens"] != max_new_tokens
                or previous["sampling"]["seed"] != seed or previous["adapter"] is not None
                or previous["engine"]["logits_processors"]
                or set(original) != {row["index"] for row in rows}):
            raise ValueError("Retry requires a completed matching Base generation")
        rows = [row for row in rows if original[row["index"]]["finish_reason"] == "length"]
        if not rows:
            raise ValueError("No length-limited responses found")
        retry_hash = pilot.sha(original_file)
    if limit:
        rows = rows[:limit]
    ids = [r["index"] for r in rows]
    settings = dict(pilot.STUDENT_ENGINE, seed=seed, max_num_seqs=32, logits_processors=[])
    sampling = dict(pilot.GENERATION, seed=seed, max_tokens=max_new_tokens)
    if active_prefix:
        settings.update(logits_processors=["force_answer:ForceAnswerMask"], gpu_memory_utilization=0.86)
        if nowait:
            tokenizer, catalog = pilot.block_tokens()
        else:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(pilot.STUDENT, local_files_only=True)
        prefix_length = len(tokenizer.encode(PREFIX, add_special_tokens=False))
        if not 0 <= force_answer_at <= max_new_tokens - prefix_length - 2:
            raise ValueError("The generation budget must fit the forced prefix, an answer token, and EOS")
    blocked = []
    if nowait:
        historical = pilot.read_json(ROOT/"experiments/nowait/records/run_config.json")
        if catalog["blocked_ids_sha256"] != historical["blocked_ids_sha256"]:
            raise ValueError("NoWait catalog changed")
        blocked = [entry["id"] for entry in catalog["blocked"]]
    blocked_set = set(blocked)
    lora = None
    if adapter:
        settings.update(enable_lora=True, max_lora_rank=16)
        lora = LoRARequest("redesigned-sft", 1, str(adapter.resolve()))
    contract = dict(dataset=pilot.sha(source), ids=ids, sampling=sampling, engine=settings,
                    base=pilot.snapshot_files(pilot.STUDENT),
                    adapter=pilot.sha(adapter/"adapter_model.safetensors") if adapter else None)
    if nowait:
        contract.update(nowait=True, force_answer_at=force_answer_at, blocked_ids_sha256=catalog["blocked_ids_sha256"],
                        repetition_guard="original policy before forced answer")
    elif ans_prefix:
        contract.update(nowait=False, force_answer_at=force_answer_at,
                        repetition_guard="original policy before forced answer")
    elif test_manifest:
        contract.update(nowait=False, force_answer_at=None, repetition_guard="original streaming policy")
    if retry_hash is not None:
        contract["retry_length_from_sha256"] = retry_hash
    pilot.freeze(out/"generation-config.json", contract)
    digest = contract_hash(contract)
    path = out/"predictions.jsonl"
    saved = pilot.indexed(path, repair=True)
    if not set(saved) <= set(ids) or any(v["contract"] != digest for v in saved.values()):
        raise ValueError("Invalid generation checkpoint")
    pending = [row for row in rows if row["index"] not in saved]
    if not pending:
        return
    processor = AutoProcessor.from_pretrained(pilot.STUDENT, local_files_only=True)
    runtime = settings
    if vision_prefill_safe:
        runtime = dict(settings, gpu_memory_utilization=0.84, max_num_batched_tokens=4096)
        pilot.freeze(out/"runtime-recovery.json", dict(
            reason="GPU memory headroom for high-resolution vision prefill", engine=runtime,
            preserved_predictions=len(saved) if not (out/"runtime-recovery.json").exists() else
            pilot.read_json(out/"runtime-recovery.json")["preserved_predictions"]))
    engine = LLM(**runtime) if active_prefix else StreamingGuardEngine(runtime)
    try:
        with path.open("a") as handle:
            for group in batched(pending, settings["max_num_seqs"]):
                started = perf_counter()
                by_id = {r["index"]:r for r in group}
                prompts = [prepare_inputs_for_vllm(prompt_for(row), processor) for row in group]

                def record(qid, response):
                    answer = response.outputs[0]
                    if answer.finish_reason not in {"stop","length","repetition_abort"}:
                        raise ValueError(f"Unfinished request {qid}")
                    if len(answer.token_ids) > max_new_tokens:
                        raise ValueError(f"Request exceeded the configured token cap: {qid}")
                    item = dict(question_id=qid, annotation=by_id[qid]["annotation"],
                                result=dict(gen=answer.text.strip(), gen_raw=answer.text),
                                generated_token_ids=list(answer.token_ids), generated_tokens=len(answer.token_ids),
                                finish_reason=answer.finish_reason, repetition_evidence=getattr(response,"repetition_evidence",None),
                                input_tokens=len(response.prompt_token_ids), seed=seed,
                                context_budget_limited=len(response.prompt_token_ids)+max_new_tokens > settings["max_model_len"],
                                batch_elapsed_seconds=perf_counter()-started, contract=digest)
                    if active_prefix:
                        detail=inspect_output(answer, tokenizer, force_answer_at, choice_options(by_id[qid]), blocked_set)
                        detail.pop("gen")
                        item.update(detail)
                        evidence=guard_evidence(item["generated_token_ids"], tokenizer, force_answer_at)
                        if evidence:
                            item.update(finish_reason="repetition_abort", repetition_evidence=evidence)
                    append_checkpoint(handle,item)
                    saved[qid]=item
                    print(f"Saved {len(saved)}/{len(rows)} {qid} {answer.finish_reason}",flush=True)

                print(f"Submitting batch of {len(prompts)} requests", flush=True)
                if active_prefix:
                    no_wait_args = {PARAM: blocked} if nowait else {}
                    params = [SamplingParams(**sampling, extra_args={
                        **no_wait_args, FORCE: {"at": force_answer_at, "choices": list(choice_options(row))}
                    }) for row in group]
                    outputs = engine.generate(prompts, sampling_params=params, lora_request=lora)
                    for qid, output in zip(by_id, outputs, strict=True):
                        record(qid, output)
                else:
                    engine.generate(prompts,[SamplingParams(**sampling) for _ in group],
                                    request_ids=list(by_id),on_result=record,lora_request=lora)
    finally:
        if not active_prefix:
            engine.close()


def grade(out, source, terminal_rules_only=False, parser_v2=False):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    rows = rows_from(source)
    config = dict(input_sha256=pilot.sha(source), engine=pilot.JUDGE_ENGINE,
                  judge=pilot.snapshot_files(pilot.JUDGE), system=JUDGE_SYSTEM, sampling=pilot.JUDGE_SAMPLING)
    if terminal_rules_only:
        config["fallback"] = "terminal_rules_v1_abstention_counts_wrong"
    elif parser_v2:
        config["fallback"] = "terminal_rules_v1_then_parser_v2"
    pilot.freeze(out/"judge-config.json",config)
    path = out/"judgments.jsonl"
    existing = pilot.indexed(path,repair=True)
    pending = [row for row in rows if row["question_id"] not in existing]
    if pending:
        tokenizer = AutoTokenizer.from_pretrained(pilot.JUDGE,local_files_only=True)
        engine = LLM(**pilot.JUDGE_ENGINE)
        params = SamplingParams(**pilot.JUDGE_SAMPLING,seed=3407)

        def ask(task):
            prompt=tokenizer.apply_chat_template(
                [{"role":"system","content":JUDGE_SYSTEM},
                 {"role":"user","content":json.dumps(task,ensure_ascii=False)}],
                tokenize=False,add_generation_prompt=True,enable_thinking=False)
            answer=engine.generate([prompt],params,use_tqdm=False)[0].outputs[0]
            return dict(raw=answer.text,finish=answer.finish_reason)

        with path.open("a") as handle:
            for row in pending:
                qid=row["question_id"]
                item=dict(question_id=qid,**decision(row,ask,terminal_rules_only))
                append_checkpoint(handle,item)
                existing[qid]=item
                print(f"Judged {len(existing)}/{len(rows)} {qid} {item['route']}",flush=True)
    grouped=defaultdict(list)
    for row in rows:
        grouped[row["annotation"]["category"]].append(existing[row["question_id"]])
    ratings=list(existing.values())
    tokens=[len(r["generated_token_ids"]) if "generated_token_ids" in r else r["generated_tokens"] for r in rows]
    hit=sum(r["correct"] for r in ratings)
    result=dict(count=len(rows),correct=hit,accuracy_pct=100*hit/len(rows),
                by_subject={k:100*sum(r["correct"] for r in v)/len(v) for k,v in grouped.items()},
                mean_tokens=mean(tokens),median_tokens=median(tokens),
                wrong=sum(r["extracted"] and not r["correct"] for r in ratings),
                unextracted=sum(not r["extracted"] for r in ratings),
                judge_errors=sum(bool(r["judge_error"]) for r in ratings),
                finish_reasons=Counter(r["finish_reason"] for r in rows))
    forced=[r for r in rows if r.get("switched")]
    if any("switched" in r for r in rows):
        result.update(ans_prefix_count=len(forced),
                      ans_prefix_success=sum(bool(r.get("forced_answer_success") and
                                                  existing[r["question_id"]]["extracted"]) for r in forced))
    atomic_json(out/"summary.json",result)
    print(result,flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("generate","grade"))
    p.add_argument("output",type=Path)
    p.add_argument("--seed",type=int,choices=(3407,42),default=3407)
    p.add_argument("--adapter",type=Path)
    p.add_argument("--source",type=Path)
    p.add_argument("--limit",type=int,default=0)
    p.add_argument("--nowait",action="store_true")
    p.add_argument("--ans-prefix", action="store_true", help="Enable Ans-Prefix independently of NoWait")
    p.add_argument("--retry-length-from", type=Path, help="Regenerate only length-limited rows from this run")
    scoring = p.add_mutually_exclusive_group()
    scoring.add_argument("--terminal-rules-only", action="store_true",
                         help="Use the historical Base fallback after the local Judge (grade only)")
    scoring.add_argument("--parser-v2", action="store_true",
                         help="Explicitly record the terminal rules and Parser v2 fallback (grade only)")
    p.add_argument("--vision-prefill-safe",action="store_true")
    p.add_argument("--max-new-tokens", type=int, default=pilot.GENERATION["max_tokens"])
    p.add_argument("--force-answer-at", type=int, default=FORCE_AT)
    a=p.parse_args()
    if a.stage == "generate":
        if a.terminal_rules_only or a.parser_v2:
            p.error("terminal-rules-only and parser-v2 apply to grading")
        if not 1 <= a.max_new_tokens <= pilot.GENERATION["max_tokens"]:
            p.error("max-new-tokens must be between 1 and the validated generation cap")
        if (a.nowait or a.ans_prefix) and not 0 <= a.force_answer_at < a.max_new_tokens:
            p.error("force-answer-at must precede the generation cap")
        if a.retry_length_from and (a.adapter or a.limit or not a.ans_prefix or a.nowait):
            p.error("retry-length-from requires an unrestricted Base Ans-Prefix run with NoWait off")
    elif a.ans_prefix or a.retry_length_from:
        p.error("ans-prefix and retry-length-from apply to generation")
    cancel_marker = a.output.parent / "seed-42.cancelled"
    if a.stage == "generate" and a.source is not None and a.seed == 42 and cancel_marker.is_file():
        raise SystemExit("Seed 42 cancelled by request. Seed 3407 results are preserved.")
    a.output.mkdir(parents=True,exist_ok=True)
    if a.stage=="generate":
        generate(a.output,a.seed,a.adapter,a.limit,a.nowait,a.source,a.vision_prefill_safe,
                 max_new_tokens=a.max_new_tokens, force_answer_at=a.force_answer_at,
                 ans_prefix=a.ans_prefix, retry_length_from=a.retry_length_from)
    else:
        grade(a.output, a.source or a.output/"predictions.jsonl", a.terminal_rules_only, a.parser_v2)


if __name__=="__main__":
    main()
