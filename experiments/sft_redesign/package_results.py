"""Export compact results from completed runs, with one decision per benchmark ID."""
import argparse
import gzip
from hashlib import file_digest, sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = {
    "mmmu-validation-3407": ("sft-3407", 900, "mmmu-validation"),
    "mmmu-validation-42": ("sft-42", 900, "mmmu-validation"),
    "mmmu-pro-test-3407": ("test/mmmu-pro/seed-3407", 1730, "mmmu-pro-test"),
    "mmmu-pro-test-42": ("test/mmmu-pro/seed-42", 1730, "mmmu-pro-test"),
    "mmmu-test-3407": ("test/mmmu/seed-3407-max-2048-prefix-1900", 10500, "mmmu-test"),
}
BASE_RUNS = {
    "base-mmmu-pro-test-3407": ("mmmu-pro", 1730, "mmmu-pro-test"),
    "base-mmmu-pro-test-42": ("mmmu-pro-seed-42", 1730, "mmmu-pro-test"),
    "base-mmmu-test-3407": ("mmmu", 10500, "mmmu-test"),
}
STUDENT = "Qwen/Qwen3-VL-4B-Instruct"
JUDGE = "Qwen/Qwen3-8B"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def indexed(path):
    with path.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    by_id = {row["question_id"]: row for row in rows}
    if len(rows) != len(by_id):
        raise ValueError(f"Duplicate question IDs in {path}")
    return by_id


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def model_ref(engine, repo):
    return dict(engine, model=repo, revision=Path(engine["model"]).name)


def export_evaluation(source, runs, definitions):
    runs.mkdir(parents=True, exist_ok=True)
    for name, (relative, expected, split) in definitions.items():
        run = source / relative
        generations = indexed(run / "predictions.jsonl")
        judgments = indexed(run / "judgments.jsonl")
        generation = read(run / "generation-config.json")
        judge = read(run / "judge-config.json")
        ids = generation.pop("ids")
        if len(ids) != expected or set(ids) != generations.keys() or generations.keys() != judgments.keys():
            raise ValueError(f"Incomplete run {name}")

        rows = []
        for qid in ids:
            pred, scored = generations[qid], judgments[qid]
            if len(pred["generated_token_ids"]) != pred["generated_tokens"]:
                raise ValueError(f"Token count mismatch for {qid}")
            rows.append(dict(question_id=qid, subject=pred["annotation"]["category"],
                             prediction=scored["prediction"], correct=scored["correct"],
                             extracted=scored["extracted"], route=scored["route"],
                             judge_error=bool(scored["judge_error"]), finish_reason=pred["finish_reason"],
                             generated_tokens=pred["generated_tokens"], input_tokens=pred["input_tokens"],
                             context_budget_limited=pred["context_budget_limited"],
                             ans_prefix=pred["switched"],
                             forced_answer=pred["forced_answer"] if pred["switched"] else None,
                             forced_answer_complete=bool(pred["forced_answer_success"]),
                             forced_eos=bool(pred["switched"] and pred["eos_emitted"])))
        encoded = "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows)
        (runs / f"{name}.jsonl.gz").write_bytes(gzip.compress(encoded.encode(), mtime=0))
        generation["engine"] = model_ref(generation["engine"], STUDENT)
        judge["engine"] = model_ref(judge["engine"], JUDGE)
        runtime_path = run / "runtime-recovery.json"
        runtime = read(runtime_path) if runtime_path.exists() else None
        if runtime:
            runtime["engine"] = model_ref(runtime["engine"], STUDENT)
        write(runs / f"{name}.json", dict(split=split, generation=generation, runtime=runtime,
                                           judge=judge, summary=read(run / "summary.json")))

def export(source, artifacts):
    runs = artifacts / "evaluation"
    export_evaluation(source, runs, RUNS)
    for name, rel in {
        "mmmu-validation": source.parent / "validation/data/provenance.json",
        "mmmu-pro-test": source / "test/mmmu-pro/data/provenance.json",
        "mmmu-test": source / "test/mmmu/data/provenance.json",
    }.items():
        write(runs / f"{name}-provenance.json", read(rel))
    write(runs / "two-seed-means.json", {
        "mmmu-validation": read(source / "two-seed-summary.json")["sft"]["accuracy_pct"],
        "mmmu-pro-test": read(source / "test/mmmu-pro/two-seed-summary.json")["mean"]["accuracy_pct"],
    })

    adapter = source / "adapter"
    trainer_state = read(adapter / "trainer_state.json")
    arguments = read(adapter / "training_args.json")
    args = ("num_train_epochs", "learning_rate", "per_device_train_batch_size",
            "gradient_accumulation_steps", "bf16", "seed", "data_seed", "gradient_checkpointing",
            "gradient_checkpointing_kwargs", "optim", "lr_scheduler_type", "warmup_ratio",
            "weight_decay", "max_grad_norm", "dataloader_num_workers", "dataloader_pin_memory",
            "save_strategy")
    with (adapter / "adapter_model.safetensors").open("rb") as handle:
        adapter_digest = file_digest(handle, "sha256").hexdigest()
    if any(read(runs / f"{name}.json")["generation"]["adapter"] != adapter_digest for name in RUNS):
        raise ValueError("Evaluations used a different adapter")
    config = read(adapter / "adapter_config.json")
    write(artifacts / "training.json", dict(
        model=STUDENT, revision="ebb281ec70b05090aa6165b016eac8ec08e71b17",
        adapter_sha256=adapter_digest, arguments={k: arguments[k] for k in args},
        lora={k: config[k] for k in ("r", "lora_alpha", "lora_dropout", "target_modules")},
        min_pixels=401408, max_pixels=2007040, attention="sdpa", labels="assistant only",
        epochs=trainer_state["epoch"], optimizer_steps=trainer_state["global_step"],
        log_history=trainer_state["log_history"]))
    write_checksums(artifacts)


def write_checksums(artifacts):
    entries = [f"{sha256(p.read_bytes()).hexdigest()}  {p.relative_to(artifacts).as_posix()}"
               for p in sorted(artifacts.rglob("*")) if p.is_file() and p.name != "SHA256SUMS"]
    (artifacts / "SHA256SUMS").write_text("\n".join(entries) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-only", action="store_true", help="Export the completed Base Test runs")
    args = parser.parse_args()
    artifacts = Path(__file__).resolve().parent / "artifacts"
    if args.base_only:
        export_evaluation(ROOT / "results/sft/base-test-2000-prefix1900-parser-v2",
                          artifacts / "evaluation", BASE_RUNS)
        write_checksums(artifacts)
    else:
        export(ROOT / "results/sft/redesign", artifacts)
