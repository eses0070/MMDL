"""Restore the pinned MMMU validation images and check historical annotations."""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path
import sys

from huggingface_hub import hf_hub_download
from PIL import Image
from pyarrow.parquet import ParquetFile

ROOT = Path(__file__).resolve().parents[3]
BASELINE = ROOT / "code/MMDL-official-vllm"
sys.path.insert(0, str(BASELINE))
from export_local_mmmu import SUBJECTS, annotation, sha256

REVISION = "876ce5cb130f7f7e290ce4d9984357737d4db5cf"
HISTORICAL = ROOT / "results/validation900_cot8192_guard_full/predictions.jsonl"


def main(output):
    output.mkdir(parents=True, exist_ok=True)
    images = output / "images"
    images.mkdir(exist_ok=True)

    def fetch(subject):
        file = hf_hub_download("MMMU/MMMU", f"{subject}/validation-00000-of-00001.parquet",
                               repo_type="dataset", revision=REVISION)
        rows = []
        for sample in ParquetFile(file).read().to_pylist():
            row, numbers = annotation(sample, subject)
            paths, hashes = [], []
            for index in numbers:
                reference = sample[f"image_{index}"]
                path = images / f"{row['index']}_{index}.png"
                with Image.open(BytesIO(reference["bytes"])) as original:
                    original.convert("RGB").save(path)
                paths.append(path.relative_to(output).as_posix())
                hashes.append(sha256(path))
            rows.append(dict(row, image_path=paths, image_sha256=hashes))
        assert len(rows) == 30
        return rows

    with ThreadPoolExecutor(max_workers=6) as pool:
        by_id = {r["index"]: r for rows in pool.map(fetch, sorted(SUBJECTS)) for r in rows}
    rows, prompt_differences = [], []
    for line in HISTORICAL.open():
        old = json.loads(line)
        row = by_id.pop(old["question_id"])
        prior = old["annotation"]
        for key in ("answer", "category", "question_type"):
            if prior.get(key) != row[key]:
                raise ValueError(f"Historical annotation mismatch for {row['index']}: {key}")
        differences = [key for key in ("question", *"ABCDEFGHIJKLMNOPQRSTUVWXYZ")
                       if prior.get(key) != row.get(key)]
        if differences:
            prompt_differences.append(dict(id=row["index"], fields=differences))
        rows.append(dict(row, annotation=prior, messages=old["messages"]))
    assert not by_id and len(rows) == 900
    manifest = output / "validation.jsonl"
    manifest.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    (output / "provenance.json").write_text(json.dumps({
        "dataset": "MMMU/MMMU", "revision": REVISION, "split": "validation",
        "historical_predictions_sha256": sha256(HISTORICAL), "manifest_sha256": sha256(manifest),
        "historical_prompt_field_differences": prompt_differences,
        "image_policy": "Pinned HF RGB PNG in original image_N order",
    }, indent=2))
    print(f"Restored {len(rows)} matched validation rows")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
