"""Select and validate a topic-balanced manifest from the seven pinned sources."""
import argparse
import base64
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import random
import re
import sys
import threading
import unicodedata
from zipfile import BadZipFile, ZipFile
import zlib

import fsspec
from aiohttp import ClientError
import ijson
from PIL import Image
import pyarrow.parquet as parquet
import requests

from subjects import QUOTAS, classify
from train import IMAGE_TAG, MAX_TOKENS, SEED, load_processor, render_chat

SOURCES = {
    "MMVistaReason": ("OpenDataArena/MMVistaReason-SFT-528K", "4416f8e6d0bac110c07e8a68036c1cc156904bb1"),
    "OpenMMReasoner": ("OpenMMReasoner/OpenMMReasoner-SFT-874K", "c44cf46e41bd24351ae7e7771a44fcd2dbf75f0a"),
    "MMFineReason": ("OpenDataArena/MMFineReason-SFT-123K-Qwen3-VL-235B-Thinking", "cda6140bfba449bef9e57065a528b7424966e144"),
    "TAT-DQA": ("next-tat/TAT-DQA", "bc46208b22f0bfe47152c98fd0938d238ce868c2"),
    "BMMR": ("guanyu615/BMMR", "e07b24f9758b6421c8b92cc5cfb0de26dd722b5a"),
    "SpatialChain": ("spatialchain/SpatialChain-Benchmark", "6819896dd6090906daeef1122c35d462c4a608f4"),
    "VisReason": ("Y-Research-Group/VisReason", "e8f3e9bd0b3907290f8c4cbbfc3d87d8dedf8396"),
}
MIN_SOURCE = {
    "MMVistaReason": 220, "OpenMMReasoner": 130, "MMFineReason": 140,
    "TAT-DQA": 75, "BMMR": 0, "SpatialChain": 32, "VisReason": 25,
}
EVAL_PATH = re.compile(r"(?:^|[/_ -])(?:test|validation|dev|val|benchmark)(?:$|[/_ -])", re.I)
EVAL_ID = re.compile(r"(?:validation|test|dev)_[A-Za-z_]+_\d+", re.I)
PHASE = re.compile(r"^\s*#{1,4}\s*Phase\s+([1-4])\s*:", re.I | re.M)
ANSWER = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.S | re.I)


def signature(question):
    question = IMAGE_TAG.sub("", question)
    question = re.split(r"\b(?:context:|options:|choices:)|\n\s*\(?A\)[ .:]|"
                        r"please provide the bounding box", question, maxsplit=1,
                        flags=re.I)[0]
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", question).casefold())


def json_lines(path):
    with path.open() as handle:
        for line in handle:
            yield json.loads(line)


def vis_rows(path):
    with path.open("rb") as handle:
        yield from ijson.items(handle, "item", use_float=True)


def csv_rows(path, delimiter=","):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        yield from csv.DictReader(handle, delimiter=delimiter)


def evaluation_set(root, baseline):
    csv.field_size_limit(sys.maxsize)
    for record in json_lines(baseline):
        yield record["annotation"]["question"]
    for row in csv_rows(root / "bmmr-test.tsv", "\t"):
        yield row["question"]
    for file in ("tat-dev.json", "tat-test_gold.json"):
        for doc in json.loads((root / file).read_text()):
            for row in doc["questions"]:
                yield row["question"]
    for row in csv_rows(root / "spatial-test.csv"):
        yield row["question"]
    for row in vis_rows(root / "vis-val.json"):
        yield row["question"]


def original_target(reasoning, answer):
    if not isinstance(reasoning, str) or not reasoning.strip() or answer is None or answer == "":
        return None
    final = answer if isinstance(answer, str) else json.dumps(answer, ensure_ascii=False)
    return f"{reasoning}\n\nFinal Answer: {final}"


def fine_target(response):
    if not response:
        return None
    _, delimiter, structured = response.partition("</think>")
    if not delimiter:
        return response if ANSWER.search(response) else None
    phases = list(PHASE.finditer(structured))
    if phases and [match[1] for match in phases] == list("1234") and ANSWER.search(structured):
        return structured[phases[0].start():].lstrip("\r\n")
    if not phases and ANSWER.search(structured):
        return structured.lstrip("\r\n")
    return None


def record(source, config, sample_id, question, target, images, metadata="", fixed=None,
           answer=None, locator=None):
    if not question or not target or not images or any(not value for value in images):
        return None
    markers = list(IMAGE_TAG.finditer(question))
    if markers and (len(markers) != len(images) or
                    any(m[1] and int(m[1]) != i for i, m in enumerate(markers, 1))):
        return None
    if re.search(r"<\|(?:im_start|im_end|image_pad|video_pad|vision_start|vision_end)\|",
                 question + target) or EVAL_ID.search(str(sample_id)):
        return None
    subject, method = (fixed, "metadata") if fixed else classify(question, metadata)
    if not subject:
        return None
    repo, revision = SOURCES[source]
    return dict(source=source, repo=repo, revision=revision, config=config, split="train",
                sample_id=str(sample_id), question=question, target=target, original_answer=answer,
                original_source=metadata, original_locator=locator, subject=subject,
                subject_method=method, image_refs=images)


def parquet_rows(path, groups=None):
    file = parquet.ParquetFile(path)
    for batch in file.iter_batches(batch_size=32, row_groups=groups):
        yield from batch.to_pylist()


def candidates(root, source, rng):
    if source == "MMVistaReason":
        for path in sorted(root.glob("vista-*.parquet")):
            for row in parquet_rows(path):
                target = row["response"]
                if target and ANSWER.search(target):
                    item = record(source, "124K", row["id"], row["question"], target,
                                  [row["image"]], row["domain"], answer=row["answer"],
                                  locator={"row_group": int(path.stem.split("-")[1]), "source": row["source"]})
                    yield item
    elif source == "MMFineReason":
        for path in sorted(root.glob("fine-*.parquet")):
            for row in parquet_rows(path):
                target = fine_target(row["qwen3vl_235b_thinking_response"])
                yield record(source, "default", row["id"], row["ori_question"] or row["question"],
                             target, [row["image"]], row["source"], answer=row["answer"],
                             locator={"shard": int(path.stem.split("-")[1])})
    elif source == "OpenMMReasoner":
        for config in ("OpenVLThinker-sft-iter3", "llava_cot"):
            path = root / f"{config}.parquet"
            count = parquet.ParquetFile(path).num_row_groups
            groups = sorted(rng.sample(range(count), min(5, count)))
            for row in parquet_rows(path, groups):
                messages = [m for m in row["messages"] if m["role"] != "system"]
                if [m["role"] for m in messages] != ["user", "assistant"]:
                    continue
                question, paths = [], []
                for part in messages[0]["content"]:
                    if part["type"] == "image_url":
                        paths.append(part["image_url"]["url"])
                        question.append("<image>")
                    elif part["type"] == "text":
                        question.append(part["text"])
                if any(EVAL_PATH.search(path) for path in paths):
                    continue
                text = "".join(part["text"] for part in messages[1]["content"])
                match = ANSWER.search(text)
                if "<think>" in text and match:
                    yield record(source, config, row["id"], "".join(question), text, paths,
                                 answer=match[1], locator=paths)
    elif source == "BMMR":
        for row in json_lines(root / "bmmr.jsonl"):
            conversations = row["conversations"]
            if [m["from"] for m in conversations] != ["human", "gpt"]:
                continue
            question, target = (m["value"] for m in conversations)
            marker = re.search(r"###\s*Final answer\s*###\s*(.+)", target, re.I | re.S)
            if marker:
                yield record(source, "default", row["id"], question, target, row["image"],
                             answer=marker[1], locator=row["image"])
    elif source == "TAT-DQA":
        for doc in json.loads((root / "tat.json").read_text()):
            image = f"{doc['doc']['uid']}_{doc['doc']['page']}.png"
            for row in doc["questions"]:
                answer = row["answer"]
                target = original_target(row["derivation"], answer)
                if target and row["scale"]:
                    target += f"\nScale: {row['scale']}"
                yield record(source, "train", row["uid"], row["question"], target, [image],
                             "chart/table/doc", answer=answer, locator=image)
    elif source == "SpatialChain":
        rows = list(csv_rows(root / "spatial.csv"))
        rng.shuffle(rows)
        for row in rows[:800]:
            image = f"{row['imageId']}.jpg"
            answer = row["answer"]
            yield record(source, "default", f"{row['imageId']}:{signature(row['question'])}",
                         row["question"], original_target(row["thinking"], answer), [image],
                         "GQA balanced train", "spatial", answer, image)
    elif source == "VisReason":
        for index, row in enumerate(vis_rows(root / "vis-train.json")):
            if row["split"] != "train":
                continue
            # The release's summary carries all original reasoning rounds.
            target = row.get("summary")
            if not target or "</think>" not in target:
                continue
            if not target.split("</think>", 1)[1].strip():
                target = original_target(target, row["answer"])
            question = row["question"]
            subject, _ = classify(question)
            if subject not in {"recognition", "spatial"}:
                continue
            yield record(source, "gqa", index, question, target, [row["image"]],
                         "GQA", subject, row["answer"], row["image"])
            if index >= 4999:
                break


class ImageStore:
    def __init__(self, raw, stack):
        self.raw = raw
        self.stack = stack
        self.archives = {}
        self.remote = threading.local()
        self.lock = threading.Lock()
        self.read_lock = threading.Lock()

    def archive(self, source, path, size=None):
        local_name = {"tatdqa_docs_train.zip": "tat.zip", "trainset/imgs.zip": "bmmr.zip"}
        local = self.raw / local_name.get(path, Path(path).name)
        if local.exists():
            with self.lock:
                if path not in self.archives:
                    self.archives[path] = self.stack.enter_context(ZipFile(local))
                return self.archives[path]

        # Independent cursors allow the workers to fetch HTTP ranges in parallel.
        archives = getattr(self.remote, "archives", None)
        if archives is None:
            archives = self.remote.archives = {}
        if path not in archives:
            repo, rev = SOURCES[source]
            url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}"
            with ExitStack() as resources:
                handle = resources.enter_context(fsspec.filesystem("http").open(
                    url, size=size, cache_type="readahead", block_size=262144
                ))
                archives[path] = resources.enter_context(ZipFile(handle))
                with self.lock:
                    self.stack.enter_context(resources.pop_all())
        return archives[path]

    def read_member(self, archive, name):
        if archive in self.archives.values():
            # The shared local ZIP cursor can race during concurrent member reads.
            with self.read_lock:
                return archive.read(name)
        return archive.read(name)

    def read(self, source, ref):
        if isinstance(ref, bytes):
            return ref
        if isinstance(ref, dict) and ref.get("bytes"):
            return ref["bytes"]
        if source == "BMMR":
            archive = self.archive(source, "trainset/imgs.zip", 10529403922)
            return self.read_member(archive, f"imgs/{ref}")
        if source == "TAT-DQA":
            return self.read_member(self.archive(source, "tatdqa_docs_train.zip", 1172553879), f"train/{ref}")
        if source == "OpenMMReasoner":
            for index, size in enumerate((5375329009, 4904090681), 1):
                archive = self.archive(source, f"image_zip/images_{index:03d}.zip", size)
                if ref in archive.NameToInfo:
                    return self.read_member(archive, ref)
            raise KeyError(ref)
        if source in {"SpatialChain", "VisReason"}:
            for folder in ("VG_100K", "VG_100K_2"):
                url = f"https://cs.stanford.edu/people/rak248/{folder}/{Path(ref).name}"
                response = requests.get(url, timeout=15)
                if response.ok:
                    return response.content
            raise KeyError(ref)
        if source == "MMVistaReason" and isinstance(ref, str):
            return base64.b64decode(ref)
        raise ValueError(f"Unsupported image reference in {source}")


def collect(raw, excluded, rng, pool_limits=None, distribution=None):
    pools = defaultdict(list)
    scanned = Counter()
    for source in SOURCES:
        for row in candidates(raw, source, rng):
            if not row:
                continue
            key = signature(row["question"])
            if not key or key in excluded:
                continue
            bucket = (source, row["subject"])
            scanned[bucket] += 1
            pool = pools[bucket]
            limit = pool_limits[source] if pool_limits else 4 * QUOTAS[row["subject"]]
            row["question_key"] = key
            if len(pool) < limit:
                pool.append(row)
            else:
                index = rng.randrange(scanned[bucket])
                if index < limit:
                    pool[index] = row
        print(source, {k: scanned[source, k] for k in QUOTAS if scanned[source, k]}, flush=True)
    for pool in pools.values():
        rng.shuffle(pool)
    if distribution is not None:
        distribution.update(scanned)
    return pools


def prepare_row(row, store, processor):
    images = [store.read(row["source"], ref) for ref in row["image_refs"]]
    sizes, image_ids = [], []
    for data in images:
        with Image.open(BytesIO(data)) as image:
            image.load()
            sizes.append((image.height, image.width))
            rgb = image.convert("RGB")
            image_ids.append(sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest())
    rendered = render_chat(processor, row["question"], row["target"], [None] * len(images))
    tokenizer = processor.tokenizer
    ids = tokenizer.encode(rendered, add_special_tokens=False)
    header = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    starts = [i + len(header) for i, token in enumerate(ids) if
              token == header[0] and ids[i:i + len(header)] == header]
    if len(starts) != 1 or tokenizer.decode(
        ids[starts[0]:ids.index(end, starts[0])], clean_up_tokenization_spaces=False
    ) != row["target"]:
        raise ValueError("assistant_boundary")
    vision = processor._get_num_multimodal_tokens(image_sizes=sizes).num_image_tokens
    length = len(ids) + sum(vision) - len(images)
    if length > MAX_TOKENS:
        raise ValueError("token_budget")
    return images, image_ids, length


def select(out, pools, store, processor, rng, target):
    picked, subjects, sources, rejected = [], Counter(), Counter(), Counter()
    seen_ids, seen_inputs = set(), set()
    (out / "images").mkdir(exist_ok=True)
    order = ["SpatialChain", "VisReason", "TAT-DQA", "MMFineReason",
             "OpenMMReasoner", "MMVistaReason", "BMMR"]
    consumed = Counter()

    def check(row):
        try:
            return prepare_row(row, store, processor), None
        except (ValueError, OSError, KeyError, BadZipFile, ClientError,
                requests.RequestException, Image.DecompressionBombError, zlib.error) as error:
            if str(error) in {"token_budget", "assistant_boundary"}:
                return None, str(error)
            return None, "image_load"

    def add(source, subject, budget):
        pool = pools[source, subject]
        if not pool or budget <= 0:
            return
        batch = []
        for _ in range(min(len(pool), budget)):
            row = pool.pop()
            if (source, row["sample_id"]) not in seen_ids:
                batch.append(row)
        for row, (validated, error) in zip(batch, workers.map(check, batch), strict=True):
            if error:
                rejected[source, error] += 1
                continue
            images, image_ids, length = validated
            identity = (source, row["sample_id"])
            duplicate = (row["question_key"], tuple(image_ids))
            if identity in seen_ids or duplicate in seen_inputs:
                rejected[source, "duplicate"] += 1
                continue
            seen_ids.add(identity)
            seen_inputs.add(duplicate)
            row = {key: value for key, value in row.items() if key not in {"image_refs", "question_key"}}
            row.update(images=[], image_pixel_sha256=image_ids, tokens=length)
            for image in images:
                path = Path("images") / (sha256(image).hexdigest() + ".img")
                if not (out / path).exists():
                    (out / path).write_bytes(image)
                row["images"].append(str(path))
            picked.append(row)
            subjects[subject] += 1
            sources[source] += 1

    with ThreadPoolExecutor(max_workers=16) as workers:
        for source in order:
            while sources[source] < MIN_SOURCE[source]:
                active = [s for s in QUOTAS if subjects[s] < QUOTAS[s] and pools[source, s]]
                if not active:
                    break
                for subject in active:
                    budget = min(QUOTAS[subject] - subjects[subject],
                                 MIN_SOURCE[source] - sources[source], 12)
                    add(source, subject, budget)
            print("source allocation", source, sources[source], flush=True)

        for subject, quota in QUOTAS.items():
            while subjects[subject] < quota and len(picked) < target:
                available = [source for source in order if pools[source, subject]]
                if not available:
                    break
                source = min(available, key=lambda name: consumed[name, subject])
                add(source, subject, min(quota - subjects[subject], target - len(picked), 24))
                consumed[source, subject] += 1
            print("subject allocation", subject, subjects[subject], flush=True)

        while len(picked) < target:
            active = [(source, subject) for subject, quota in QUOTAS.items()
                      if subjects[subject] < int(quota * 1.2)
                      for source in order if pools[source, subject]]
            if not active:
                break
            source, subject = min(active, key=lambda pair: (
                subjects[pair[1]] / QUOTAS[pair[1]], consumed[pair]))
            add(source, subject, min(target - len(picked),
                                     int(QUOTAS[subject] * 1.2) - subjects[subject], 12))
            consumed[source, subject] += 1

    rng.shuffle(picked)
    stats = dict(total=len(picked), seed=SEED, by_source={s: sources[s] for s in SOURCES},
                 by_subject={s: subjects[s] for s in QUOTAS}, subject_targets=QUOTAS,
                 rejected={f"{source}/{reason}": count for (source, reason), count in rejected.items()},
                 by_subject_method=Counter(row["subject_method"] for row in picked),
                 min_tokens=min(row["tokens"] for row in picked),
                 max_tokens=max(row["tokens"] for row in picked),
                 multi_image_count=sum(len(row["images"]) > 1 for row in picked))
    return picked, stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path)
    parser.add_argument("baseline_predictions", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    processor = load_processor()
    excluded = {signature(q) for q in evaluation_set(args.raw, args.baseline_predictions)}
    print("evaluation question signatures", len(excluded), flush=True)
    pools = collect(args.raw, excluded, rng)
    with ExitStack() as stack:
        rows, stats = select(args.output, pools, ImageStore(args.raw, stack), processor, rng, 2300)
    stats["evaluation_signatures"] = len(excluded)
    stats["subject_percentages"] = {
        key: round(100 * count / stats["total"], 2) for key, count in stats["by_subject"].items()
    }
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
    manifest = args.output / "train.jsonl"
    temporary = manifest.with_suffix(".part")
    with temporary.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(manifest)
    (args.output / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
