"""Select exact source counts while preferring underrepresented subjects."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
import json
import random
import sys
from statistics import mean, median
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"code/sft"))
from prepare import ImageStore, collect, evaluation_set, prepare_row, signature
from train import load_processor

COUNTS={"MMVistaReason":1327,"OpenMMReasoner":489,"MMFineReason":321,"TAT-DQA":65,
        "BMMR":65,"SpatialChain":25,"VisReason":20}


def main():
    raw=ROOT/".sft-cache/raw"
    previous=ROOT/"results/sft/data"
    out=ROOT/"results/sft/redesign/data"
    out.mkdir(parents=True,exist_ok=True)
    (out/"images").mkdir(exist_ok=True)
    rng=random.Random(3407)
    processor=load_processor()
    eval_file=ROOT/"results/validation900_cot8192_guard_full/predictions.jsonl"
    exclude={signature(q) for q in evaluation_set(raw,eval_file)}
    scanned=Counter()
    pools=collect(raw,exclude,rng,pool_limits={s:n*2 for s,n in COUNTS.items()},distribution=scanned)
    # Use the exact compressed targets from the completed MMFineReason audit.
    for key in list(pools):
        if key[0]=="MMFineReason":
            del pools[key]
    for row in map(json.loads,(previous/"train-mmfinereason-revised.jsonl").open()):
        if row["source"]=="MMFineReason" and signature(row["question"]) not in exclude:
            row.update(image_refs=[(previous/p).read_bytes() for p in row["images"]],
                       question_key=signature(row["question"]))
            pools["MMFineReason",row["subject"]].append(row)
    for v in pools.values():
        rng.shuffle(v)
    supply=Counter()
    for (source,subject),pool in pools.items():
        supply[subject]+=len(pool)
    eligible=defaultdict(Counter)
    for (source,subject),count in scanned.items():
        if source!="MMFineReason":
            eligible[source][subject]=count
    for (source,subject),pool in pools.items():
        if source=="MMFineReason":
            eligible[source][subject]=len(pool)
    (out/"candidate-distribution.json").write_text(json.dumps(eligible,indent=2))
    seen_inputs,seen_ids=set(),set()
    subjects,counts,cross=Counter(),Counter(),defaultdict(Counter)
    chosen,reject=[],Counter()
    with ExitStack() as stack, ThreadPoolExecutor(16) as executor:
        store=ImageStore(raw,stack)
        def load(row):
            try:
                return prepare_row(row,store,processor)
            except (ValueError,OSError,KeyError) as exc:
                return str(exc)
        for source in sorted(COUNTS,key=COUNTS.get):
            while counts[source]<COUNTS[source]:
                temporary=subjects.copy()
                candidates=[]
                for _ in range(min(16,COUNTS[source]-counts[source])):
                    available=[subject for (s,subject),v in pools.items() if s==source and v]
                    if not available:
                        break
                    subject=min(available,key=lambda key:(temporary[key],supply[key],key))
                    candidates.append(pools[source,subject].pop())
                    temporary[subject]+=1
                if not candidates:
                    raise RuntimeError(f"Candidate shortage for {source}: {counts[source]}/{COUNTS[source]}")
                for row,value in zip(candidates,executor.map(load,candidates),strict=True):
                    if isinstance(value,str):
                        reject[source]+=1
                        continue
                    images,hashes,length=value
                    key=(row["question_key"],tuple(hashes))
                    identity=source,row["sample_id"]
                    if key in seen_inputs or identity in seen_ids:
                        reject[source]+=1
                        continue
                    seen_ids.add(identity)
                    seen_inputs.add(key)
                    row={k:v for k,v in row.items() if k not in ("question_key","image_refs")}
                    row.update(images=[],image_pixel_sha256=hashes,tokens=length)
                    for image in images:
                        path=Path("images")/(sha256(image).hexdigest()+".img")
                        if not (out/path).exists():
                            (out/path).write_bytes(image)
                        row["images"].append(str(path))
                    chosen.append(row)
                    counts[source]+=1
                    subjects[row["subject"]]+=1
                    cross[source][row["subject"]]+=1
            print(source,counts[source],flush=True)
    assert counts==COUNTS and len(chosen)==2312
    rng.shuffle(chosen)
    temp=out/"train.part"
    temp.write_text("".join(json.dumps(row,ensure_ascii=False)+"\n" for row in chosen))
    temp.replace(out/"train.jsonl")
    visual=[]
    fine_lengths=[]
    for row in chosen:
        sizes=[]
        for p in row["images"]:
            with Image.open(out/p) as image:
                sizes.append((image.height,image.width))
        visual.extend(processor._get_num_multimodal_tokens(image_sizes=sizes).num_image_tokens)
        if row["source"]=="MMFineReason":
            cot=row["target"].rsplit("<answer>",1)[0]
            fine_lengths.append(len(processor.tokenizer.encode(cot,add_special_tokens=False)))
    stats=dict(sources=counts,subjects=subjects,by_source_subject=cross,rejected_candidates=reject,
               image_tokens=dict(min=min(visual),mean=mean(visual),median=median(visual),max=max(visual)),
               mmfinereason_mean_cot_tokens=mean(fine_lengths),
               max_tokens=max(r["tokens"] for r in chosen),multi_image=sum(len(r["images"])>1 for r in chosen))
    (out/"stats.json").write_text(json.dumps(stats,indent=2))
    print(stats,flush=True)

if __name__=="__main__":
    main()
