"""Recompute the published data distributions and scores without loading a model."""
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import mean, median

from package_results import BASE_RUNS, ROOT, RUNS, read

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_files():
    entries = {}
    for line in (ARTIFACTS / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        entries[name] = digest
    files = {p.relative_to(ARTIFACTS).as_posix(): p for p in ARTIFACTS.rglob("*")
             if p.is_file() and p.name != "SHA256SUMS"}
    require(files.keys() == entries.keys(), "Unexpected or missing packaged file")
    for name, path in files.items():
        require(sha256(path.read_bytes()).hexdigest() == entries[name], f"Digest differs for {name}")


def check_data():
    data = ARTIFACTS / "dataset"
    manifest = gzip.decompress((data / "train.jsonl.gz").read_bytes())
    audit, stats = read(data / "verification.json"), read(data / "stats.json")
    require(sha256(manifest).hexdigest() == audit["manifest_sha256"], "Training manifest differs")
    rows = list(map(json.loads, manifest.splitlines()))
    ids = {(r["source"], r["sample_id"]) for r in rows}
    require(len(rows) == audit["rows"] == len(ids) == 2312, "Duplicate or missing training rows")
    require(Counter(r["source"] for r in rows) == stats["sources"], "Source distribution differs")
    require(Counter(r["subject"] for r in rows) == stats["subjects"], "Subject distribution differs")
    cross = defaultdict(Counter)
    for row in rows:
        cross[row["source"]][row["subject"]] += 1
    require(cross == stats["by_source_subject"], "Source-by-subject distribution differs")
    require(all(r["split"] == "train" and r["question"].strip() and r["target"].strip()
                and r["images"] and len(r["images"]) == len(r["image_pixel_sha256"]) for r in rows),
            "Missing training fields")
    fine = [r for r in rows if r["source"] == "MMFineReason"]
    require(len(fine) == audit["mmfinereason_verified"]
            and all("</think>" not in r["target"] and "<answer>" in r["target"] for r in fine),
            "MMFineReason compression differs")


def check_evaluation():
    evaluation = ARTIFACTS / "evaluation"
    training = read(ARTIFACTS / "training.json")
    averages = defaultdict(list)
    ids_by_split = {}
    for name, (_, expected, split) in (RUNS | BASE_RUNS).items():
        base = name in BASE_RUNS
        run = read(evaluation / f"{name}.json")
        provenance = read(evaluation / f"{split}-provenance.json")
        settings, summary = run["generation"], run["summary"]
        adapter = None if base else training["adapter_sha256"]
        require(settings["dataset"] == provenance["manifest_sha256"]
                and settings["adapter"] == adapter, f"Wrong run input for {name}")
        seed = int(name.rsplit("-", 1)[1])
        budget, trigger = (2048, 1900) if split == "mmmu-test" else (8192, 7500)
        if base:
            budget, trigger = 2000, 1900
            require(run["judge"]["fallback"] == "terminal_rules_v1_then_parser_v2",
                    f"Wrong Base scoring configuration for {name}")
        require(settings["sampling"]["seed"] == settings["engine"]["seed"] == seed
                and settings["engine"]["max_num_seqs"] == 32 and settings["nowait"] is (not base)
                and settings["sampling"]["max_tokens"] == budget
                and settings["force_answer_at"] == trigger, f"Run settings differ for {name}")
        with gzip.open(evaluation / f"{name}.jsonl.gz", "rt", encoding="utf-8") as handle:
            rows = list(map(json.loads, handle))
        ids = {row["question_id"] for row in rows}
        require(len(rows) == expected == len(ids), f"Wrong question coverage for {name}")
        require(ids_by_split.setdefault(split, ids) == ids, f"Question IDs differ for {name}")
        lengths = [r["generated_tokens"] for r in rows]
        require(max(lengths) <= budget, f"Token budget exceeded for {name}")
        totals = dict(
            count=len(rows), correct=sum(r["correct"] for r in rows),
            mean_tokens=mean(lengths), median_tokens=median(lengths),
            unextracted=sum(not r["extracted"] for r in rows),
            wrong=sum(r["extracted"] and not r["correct"] for r in rows),
            judge_errors=sum(r["judge_error"] for r in rows),
            ans_prefix_count=sum(r["ans_prefix"] for r in rows),
            ans_prefix_success=sum(r["ans_prefix"] and r["forced_answer_complete"] and r["extracted"]
                                   for r in rows))
        totals["accuracy_pct"] = 100 * totals["correct"] / len(rows)
        require(all(isclose(summary[key], value) for key, value in totals.items()),
                f"Summary differs for {name}")
        require(summary["finish_reasons"] == Counter(r["finish_reason"] for r in rows),
                f"Finish reasons differ for {name}")
        subjects, hits = Counter(), Counter()
        for row in rows:
            subjects[row["subject"]] += 1
            hits[row["subject"]] += row["correct"]
        require(summary["by_subject"].keys() == subjects.keys()
                and all(isclose(summary["by_subject"][s], 100 * hits[s] / n)
                        for s, n in subjects.items()), f"Subject scores differ for {name}")
        if not base:
            averages[split].append(totals["accuracy_pct"])
        print(f"{name}: {totals['correct']}/{expected} = {totals['accuracy_pct']:.2f}%")

    for split, value in read(evaluation / "two-seed-means.json").items():
        require(len(averages[split]) == 2 and isclose(mean(averages[split]), value),
                f"Seed mean differs for {split}")


def check_baseline():
    original = ROOT / "results/validation900_rules_v1"
    summary = read(original / "summary.json")
    with (original / "judgments.jsonl").open(encoding="utf-8") as handle:
        rows = list(map(json.loads, handle))
    require(len({r["question_id"] for r in rows}) == summary["completed"] == len(rows) == 900
            and sum(r["correct"] is True for r in rows) == summary["correct"] == 563,
            "Historical Base Validation differs")
    print("historical-base-validation: 563/900 = 62.56%")


if __name__ == "__main__":
    check_files()
    check_data()
    check_evaluation()
    check_baseline()
    print("Verified published manifest, distributions, artifact hashes, and scores.")
