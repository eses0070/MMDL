"""Check historical baseline comparability and write final averages."""
from collections import Counter
from math import erfc, sqrt
from pathlib import Path
import json
import sys

def read(path):
    return list(map(json.loads,path.read_text().splitlines()))

def main(stage, root):
    def summary(name):
        return json.loads((root/name/"summary.json").read_text())

    if stage == "smoke":
        smoke = root/"smoke"
        contract=json.loads((smoke/"generation-config.json").read_text())
        p=read(smoke/"predictions.jsonl")
        j=read(smoke/"judgments.jsonl")
        expected=set(contract["ids"])
        assert len(p)==len(j)==len(expected)==8
        assert {x["question_id"] for x in p}=={x["question_id"] for x in j}==expected
        assert all(x["generated_token_ids"] and len(x["generated_token_ids"])==x["generated_tokens"] for x in p)
        manifest={x["question_id"]:x for x in p}
        assert all(x["task"]["candidate_response"]==manifest[x["question_id"]]["result"]["gen_raw"].strip() for x in j)
        assert any(x["extracted"] for x in j)
        (smoke/"verified.json").write_text(json.dumps(dict(generated=len(p),judged=len(j),ids_aligned=True),indent=2))
    elif stage == "gate":
        directory=Path(__file__).resolve().parents[2]
        old=directory/"results/validation900_rules_v1/judgments.jsonl"
        base={x["question_id"]:x["correct"] is True for x in read(old)}
        assert len(base)==900 and sum(base.values())==563
        report={}
        for seed in (3407,42):
            rows=read(root/f"base-{seed}/judgments.jsonl")
            assert {x["question_id"] for x in rows}==set(base)
            pairs=Counter((base[x["question_id"]],x["correct"]) for x in rows)
            wins,losses=pairs[False,True],pairs[True,False]
            p=erfc(max(0,losses-wins-1)/sqrt(2*(wins+losses))) if wins+losses else 1.0
            report[str(seed)]={"accuracy_pct":summary(f"base-{seed}")["accuracy_pct"],
                               "paired_wins":wins,"paired_losses":losses,"one_sided_p":p/2 if losses>wins else 1}
        blocked=any(r["one_sided_p"] < .05 for r in report.values())
        (root/"baseline-gate.json").write_text(json.dumps(dict(blocked=blocked,seeds=report),indent=2))
        if blocked:
            raise SystemExit("Significant baseline decline needs investigation before SFT")
    elif stage == "test-summary":
        seeds = {str(seed): summary(f"seed-{seed}") for seed in (3407, 42)}
        metrics = ("accuracy_pct", "mean_tokens", "median_tokens", "unextracted",
                   "ans_prefix_count", "ans_prefix_success")
        average = {key: sum(run[key] for run in seeds.values()) / len(seeds) for key in metrics}
        average["by_subject"] = {
            key: sum(run["by_subject"][key] for run in seeds.values()) / len(seeds)
            for key in seeds["3407"]["by_subject"]
        }
        temporary = root / "two-seed-summary.part"
        temporary.write_text(json.dumps(dict(seeds=seeds, mean=average), indent=2) + "\n")
        temporary.replace(root / "two-seed-summary.json")
    else:
        result={}
        for model in (("sft",) if stage == "sft-summary" else ("base","sft")):
            scores={str(seed):summary(f"{model}-{seed}") for seed in (3407,42)}
            result[model]=dict(seeds=scores,accuracy_pct=sum(s["accuracy_pct"] for s in scores.values())/2)
        (root/"two-seed-summary.json").write_text(json.dumps(result,indent=2))

if __name__=="__main__":
    main(sys.argv[1], Path(sys.argv[2]))
