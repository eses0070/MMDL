"""Prepare fully labeled official Test splits for the existing MMDL evaluator."""
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import string
import sys
from urllib.request import urlopen

from huggingface_hub import hf_hub_download, list_repo_files
from PIL import Image
from pyarrow.parquet import ParquetFile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"code/MMDL-official-vllm"))
from run import apply_cot, SETTINGS

CONFIG = {
    "mmmu": ("MMMU/MMMU", "876ce5cb130f7f7e290ce4d9984357737d4db5cf", None, 10500),
    "mmmu-pro": ("MMMU/MMMU_Pro", "0d7426df4ccb3d8704a992fe6850abee7c262127",
                 "standard (10 options)", 1730),
}
GOLD_URL = "https://raw.githubusercontent.com/MMMU-Benchmark/MMMU/b26bdefc7e5e007962fde8f93b2bb53c99c8d13d/mmmu/answer_dict_test.json"


def prepare(name, out):
    repo, revision, config, expected = CONFIG[name]
    out.mkdir(parents=True, exist_ok=True)
    (out/"images").mkdir(exist_ok=True)
    gold_bytes = urlopen(GOLD_URL, timeout=45).read() if name == "mmmu" else None
    gold = json.loads(gold_bytes) if gold_bytes else {}
    files = [f for f in list_repo_files(repo, repo_type="dataset",revision=revision)
             if "/test-" in f and f.endswith(".parquet") and (not config or f.startswith(config+"/"))]

    def read(file):
        path = hf_hub_download(repo, file, repo_type="dataset", revision=revision)
        for batch in ParquetFile(path).iter_batches(batch_size=16):
            for sample in batch.to_pylist():
                qid = sample["id"]
                if qid in gold:
                    qtype, answer = gold[qid]["question_type"], gold[qid]["ground_truth"]
                else:
                    qtype, answer = "multiple-choice", sample["answer"]
                subject = qid.rsplit("_",1)[0].removeprefix("test_").removeprefix("validation_")
                annotation = dict(index=qid, category=subject, split="test", question=sample["question"],
                                  answer=answer, question_type=qtype)
                options = {}
                if qtype == "multiple-choice":
                    values = sample["options"]
                    if isinstance(values,str):
                        values = ast.literal_eval(values)
                    options = dict(zip(string.ascii_uppercase[:len(values)],values,strict=True))
                    if answer not in options:
                        raise ValueError(f"Invalid answer/options for {qid}")
                    annotation.update(options)
                elif qtype != "open" or answer is None or answer == "":
                    raise ValueError(f"Missing ground truth for {qid}")
                content = []
                for i in range(1,8):
                    image = sample.get(f"image_{i}")
                    if not image:
                        continue
                    path = Path("images")/(sha256(image["bytes"]).hexdigest()+".img")
                    if not (out/path).exists():
                        with Image.open(BytesIO(image["bytes"])) as decoded:
                            decoded.verify()
                        (out/path).write_bytes(image["bytes"])
                    content.append(dict(type="image", image=str(path),
                                        min_pixels=SETTINGS["min_pixels"],max_pixels=SETTINGS["max_pixels"]))
                text = f"Question: {sample['question']}\n"
                if options:
                    text += "Options:\n" + "".join(f"{key}. {value}\n" for key,value in options.items())
                    text += "Please select the correct answer from the options above. \n"
                content.append(dict(type="text",text=text.rstrip()))
                messages=apply_cot([dict(role="user",content=content)],True)
                yield dict(index=qid,annotation=annotation,messages=messages,**options)
        print(file,flush=True)

    with ThreadPoolExecutor(max_workers=5) as pool:
        parts=list(pool.map(lambda file:list(read(file)),files))
    rows=[r for part in parts for r in part]
    ids={r["index"] for r in rows}
    if len(rows)!=expected or len(ids)!=expected or (gold and ids!=set(gold)):
        raise ValueError(f"Unexpected Test coverage {name}: rows={len(rows)}, IDs={len(ids)}")
    manifest=out/"test.jsonl"
    part=manifest.with_suffix(".part")
    part.write_text("".join(json.dumps(row,ensure_ascii=False)+"\n" for row in rows))
    part.replace(manifest)
    (out/"provenance.json").write_text(json.dumps(dict(dataset=repo, revision=revision, config=config,
        split="test",count=len(rows),manifest_sha256=sha256(manifest.read_bytes()).hexdigest(),
        gold_url=GOLD_URL if gold else None,gold_sha256=sha256(gold_bytes).hexdigest() if gold else None),indent=2))
    print(name,len(rows),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("name",choices=CONFIG)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    prepare(args.name,args.output)
