"""Restore the exact training manifest and content-addressed source images."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import gzip
from hashlib import sha256
from io import BytesIO
from itertools import chain
import json
from pathlib import Path
import re

from huggingface_hub import hf_hub_download
from PIL import Image

from fetch_mmvista import fetch
from prepare import ImageStore, SOURCES, parquet_rows

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "experiments/sft_redesign/artifacts/dataset"
IMAGE = re.compile(r"images/([a-f0-9]{64})\.img")


def check_image(data, digest, pixel_digest):
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Image bytes differ for {digest}")
    with Image.open(BytesIO(data)) as image:
        rgb = image.convert("RGB")
        if sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest() != pixel_digest:
            raise ValueError(f"Image pixels differ for {digest}")


def embedded_group(store, raw, source, number, rows):
    if source == "MMVistaReason":
        fetch((raw, number))
        path = raw / f"vista-{number:03d}.parquet"
        keys = lambda item: (str(item["id"]), item["question"], item["source"])
        source_key = lambda row: row["original_locator"]["source"]
    else:
        path = raw / f"fine-{number}.parquet"
        if not path.exists():
            repo, revision = SOURCES[source]
            path = hf_hub_download(repo, f"data/train-{number:05d}-of-00018.parquet",
                                   repo_type="dataset", revision=revision)
        keys = lambda item: (str(item["id"]), item["ori_question"] or item["question"], item["source"])
        source_key = lambda row: row["original_source"]

    wanted = defaultdict(set)
    for row in rows:
        wanted[row["sample_id"], row["question"], source_key(row)].add(row["images"][0])
    missing = set(chain.from_iterable(wanted.values()))
    for item in parquet_rows(path):
        matching = wanted.get(keys(item))
        if matching:
            data = store.read(source, item["image"])
            name = f"images/{sha256(data).hexdigest()}.img"
            if name in missing and name in matching:
                missing.remove(name)
                yield name, data
                if not missing:
                    break
    if missing:
        raise ValueError(f"{source} group {number} is missing {len(missing)} exact image(s)")


def restore(output, raw, image_cache, jobs, verify_only):
    manifest = gzip.decompress((PACKAGE / "train.jsonl.gz").read_bytes())
    verification = json.loads((PACKAGE / "verification.json").read_text())
    if sha256(manifest).hexdigest() != verification["manifest_sha256"]:
        raise ValueError("Training manifest failed its recorded SHA-256")
    rows = [json.loads(line) for line in manifest.splitlines()]
    if len(rows) != verification["rows"]:
        raise ValueError("Training manifest row count differs")

    images = {}
    for row in rows:
        for name, pixels in zip(row["images"], row["image_pixel_sha256"], strict=True):
            match = IMAGE.fullmatch(name)
            if not match or images.setdefault(name, (match[1], pixels)) != (match[1], pixels):
                raise ValueError(f"Inconsistent image reference {name}")
    output.mkdir(parents=True, exist_ok=True)
    (output / "images").mkdir(exist_ok=True)
    raw.mkdir(parents=True, exist_ok=True)

    def save(name, data):
        check_image(data, *images[name])
        path = output / name
        temporary = path.with_suffix(".part")
        temporary.write_bytes(data)
        temporary.replace(path)

    def reuse(name):
        path = output / name
        if path.is_file():
            check_image(path.read_bytes(), *images[name])
            return name
        if image_cache and (image_cache / name).is_file():
            save(name, (image_cache / name).read_bytes())
            return name
        return None

    with ThreadPoolExecutor(max_workers=jobs) as pool, ExitStack() as stack:
        needed = images.keys() - set(pool.map(reuse, images))
        if needed and verify_only:
            raise ValueError(f"{len(needed)} images are missing")
        groups = defaultdict(list)
        direct = {}
        for row in rows:
            if not needed.intersection(row["images"]):
                continue
            source, ref = row["source"], row["original_locator"]
            if source in ("MMVistaReason", "MMFineReason"):
                key = "row_group" if source == "MMVistaReason" else "shard"
                groups[source, ref[key]].append(row)
            else:
                refs = ref if isinstance(ref, list) else [ref]
                for name, locator in zip(row["images"], refs, strict=True):
                    if name in needed:
                        direct.setdefault(name, (source, locator))

        store = ImageStore(raw, stack)
        restored = set()

        def restore_group(item):
            (source, number), group = item
            return list(embedded_group(store, raw, source, number, group))

        for group in pool.map(restore_group, groups.items()):
            for name, data in group:
                if name in needed and name not in restored:
                    save(name, data)
                    restored.add(name)

        def restore_reference(item):
            name, (source, locator) = item
            save(name, store.read(source, locator))
            return name

        restored.update(pool.map(restore_reference, ((name, ref) for name, ref in direct.items()
                                                    if name not in restored)))
        if restored != needed:
            raise ValueError(f"{len(needed - restored)} images could not be restored")
    if not verify_only:
        temporary = output / "train.part"
        temporary.write_bytes(manifest)
        temporary.replace(output / "train.jsonl")
    elif (output / "train.jsonl").read_bytes() != manifest:
        raise ValueError("Local manifest differs from the published manifest")
    print(f"Verified {len(rows)} training rows and {len(images)} exact images")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--raw-cache", type=Path, default=ROOT / ".sft-cache/raw")
    parser.add_argument("--image-cache", type=Path, help="An existing directory containing images/")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    restore(args.output, args.raw_cache, args.image_cache, args.jobs, args.verify_only)
