#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source experiments/sft_redesign/environment.sh
out=results/sft/redesign
mkdir -p "$out"
exec 9>"$out/run.lock"
flock -n 9

experiment=experiments/sft_redesign
if [[ -f "$out/data/train.jsonl" ]]; then
    "$train_python" code/sft/restore_dataset.py "$out/data" --verify-only
else
    "$train_python" code/sft/restore_dataset.py "$out/data"
fi
if [[ ! -s "$out/adapter/adapter_model.safetensors" || ! -s "$out/adapter/trainer_state.json" ]]; then
    "$train_python" -u code/sft/train.py "$out/data/train.jsonl" "$out/training-smoke" \
        --smoke > "$out/training-smoke.log" 2>&1
    resume=()
    if compgen -G "$out/adapter/checkpoint-*/trainer_state.json" >/dev/null; then resume+=(--resume); fi
    "$train_python" -u code/sft/train.py "$out/data/train.jsonl" "$out/adapter" \
        "${resume[@]}" >> "$out/train.log" 2>&1
fi
validation=results/sft/validation/data
if [[ ! -s "$validation/validation.jsonl" || ! -s "$validation/provenance.json" ]]; then
    "$train_python" experiments/nowait/validation/fetch_mmmu.py "$validation"
fi
for seed in 3407 42; do
    run="$out/sft-$seed"
    "$eval_python" -u "$experiment/evaluate.py" generate "$run" --seed "$seed" \
        --adapter "$out/adapter" --nowait >> "$run.log" 2>&1
    "$eval_python" -u "$experiment/evaluate.py" grade "$run" >> "$run.log" 2>&1
done
"$eval_python" "$experiment/report.py" sft-summary "$out"
