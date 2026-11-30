#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source experiments/sft_redesign/environment.sh
out=results/sft/redesign/test
adapter=results/sft/redesign/adapter
here=experiments/sft_redesign
test -s "$adapter/adapter_model.safetensors"
mkdir -p "$out"
exec 9>results/sft/redesign/run.lock
flock -n 9

benchmark="${1:-all}"
if [[ $# -gt 1 || "$benchmark" != all && "$benchmark" != mmmu-pro && "$benchmark" != mmmu ]]; then
    echo "Usage: $0 [all|mmmu-pro|mmmu]" >&2
    exit 2
fi

run_benchmark() {
    local name=$1 dir="$out/$1" run seed
    local seeds=(3407 42) settings=(--max-new-tokens 8192 --force-answer-at 7500)
    if [[ $name == mmmu ]]; then
        seeds=(3407)
        settings=(--vision-prefill-safe --max-new-tokens 2048 --force-answer-at 1900)
    fi
    if [[ ! -s "$dir/data/test.jsonl" || ! -s "$dir/data/provenance.json" ]]; then
        "$train_python" "$here/fetch_test.py" "$name" "$dir/data"
    fi
    for seed in "${seeds[@]}"; do
        run="$dir/seed-$seed"
        if [[ $name == mmmu ]]; then run="$run-max-2048-prefix-1900"; fi
        "$eval_python" -u "$here/evaluate.py" generate "$run" --source "$dir/data/test.jsonl" \
            --adapter "$adapter" --seed "$seed" --nowait "${settings[@]}" >> "$run.log" 2>&1
        "$eval_python" -u "$here/evaluate.py" grade "$run" >> "$run.log" 2>&1
    done
    if [[ $name == mmmu-pro ]]; then
        "$eval_python" "$here/report.py" test-summary "$dir"
    fi
}

case "$benchmark" in
    all) run_benchmark mmmu-pro; run_benchmark mmmu ;;
    *) run_benchmark "$benchmark" ;;
esac
