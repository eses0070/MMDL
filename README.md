# MMDL — Qwen3-VL-4B-Instruct

Reproduction of LoRA supervised fine-tuning (SFT) and evaluation on MMMU and MMMU-Pro. Includes the exact 2,312 training examples, image restoration code, evaluation pipeline, and per-question results.

## 1. Results

| Benchmark | Base (seed 3407) | Base (seed 42) | LoRA SFT (seed 3407) | LoRA SFT (seed 42) |
| --- | ---: | ---: | ---: | ---: |
| MMMU Validation | 62.56% | — | 62.44% | 61.78% |
| MMMU Test | 59.78% | — | 57.70% | — |
| MMMU-Pro Standard Test (10 options) | 47.92% | [49.02%](experiments/sft_redesign/artifacts/evaluation/base-mmmu-pro-test-42.json) | 49.08% | 50.58% |

The Base MMMU-Pro Test mean over seeds 3407 and 42 is **48.47%**.

These are local-protocol results. Base and SFT Test runs differ in decoding settings (see section 5); the comparison is not an isolated LoRA ablation. Historical Base Validation used a separate mixed scoring protocol.

- [Baseline report](assignment/reports/mmmu_baseline.md)
- [Final SFT and Test report](assignment/reports/mmmu_sft_test.md)
- [Per-question results and run configurations](experiments/sft_redesign/artifacts/evaluation)

## 2. Environment and setup

Recorded hardware: single NVIDIA RTX 4090 (24 GiB). Use Linux, Python 3.12, a compatible CUDA driver, BF16 support, a C/C++ compiler and Python development headers. Internet access and sufficient disk space are required for pinned model snapshots and source datasets.

Run from a fresh checkout:

```bash
git clone https://github.com/eses0070/MMDL.git
cd MMDL

python3.12 -m venv .sft-venv
.sft-venv/bin/python -m pip install -r code/sft/requirements.txt
python3.12 -m venv .venv-vllm
.venv-vllm/bin/python -m pip install -r experiments/sft_redesign/requirements-eval.txt

source experiments/sft_redesign/environment.sh
"$train_python" experiments/sft_redesign/bootstrap.py
python3.12 experiments/sft_redesign/verify_artifacts.py
```

The two virtual environments intentionally use different pinned PyTorch versions. The last command verifies the **published** dataset and result artifacts without GPU inference; it does not retrain or verify newly generated answers.

## 3. Reproduce SFT training and evaluation

```bash
# Restore the exact dataset, run training smoke test, train LoRA,
# and evaluate MMMU Validation (seeds 3407 and 42).
bash experiments/sft_redesign/run.sh

# Evaluate the trained adapter on both Test benchmarks.
bash experiments/sft_redesign/run_test.sh all
```

For a single Test benchmark, replace `all` with `mmmu` or `mmmu-pro`. Run sequentially on one GPU. Re-running the scripts resumes compatible saved runs. Output and logs: `results/sft/redesign/`; trained adapter: `results/sft/redesign/adapter/`.

## 4. Reproduce Base Test evaluation (no training)

After section 2, run this block in Bash from the repository root. No adapter is loaded.

```bash
(
    set -euo pipefail
    source experiments/sft_redesign/environment.sh
    for spec in mmmu-pro:3407 mmmu-pro:42 mmmu:3407; do
        IFS=: read -r benchmark seed <<< "$spec"
        data="results/sft/redesign/test/$benchmark/data"
        run="results/sft/base-test-2000-prefix1900-parser-v2/$benchmark"
        if [[ "$seed" == 42 ]]; then run="$run-seed-42"; fi
        if [[ ! -s "$data/test.jsonl" || ! -s "$data/provenance.json" ]]; then
            "$train_python" experiments/sft_redesign/fetch_test.py "$benchmark" "$data"
        fi
        "$eval_python" experiments/sft_redesign/evaluate.py generate "$run" \
            --source "$data/test.jsonl" --seed "$seed" --max-new-tokens 2000 \
            --vision-prefill-safe --ans-prefix --force-answer-at 1900
        "$eval_python" experiments/sft_redesign/evaluate.py grade "$run" --parser-v2
    done
)
```

Each run writes `predictions.jsonl`, `judgments.jsonl`, `summary.json` and configuration files. Compare these new summaries to the published results in section 1. The [historical Base Validation report](assignment/reports/mmmu_baseline.md) documents the separate 62.56% protocol and its replay.

## 5. Recorded settings

| Setting | Base Test (both) | SFT MMMU Test | SFT MMMU-Pro Test / MMMU Val |
| --- | --- | --- | --- |
| Adapter | None | LoRA | LoRA |
| Seed | 3407 for both, 42 for MMMU-Pro | 3407 | 3407, 42 |
| Max new tokens | 2000 | 2048 | 8192 |
| Ans-Prefix trigger | 1900 | 1900 | 7500 |
| NoWait | Off | On | On |
| Max concurrent sequences | 32 | 32 | 32 |

Training: BF16, rank 16, alpha 32, dropout 0.05, language attention Q/K/V/O only, frozen vision encoder and merger, learning rate 2e-5, 2 epochs, effective batch 8, seed 3407. [Exact training settings](experiments/sft_redesign/artifacts/training.json).

The evaluation uses Qwen3-8B Judge and local terminal/Parser v2 rules, not the official leaderboard scoring. MMMU-Pro images use numeric slot order rather than benchmark reference order. Different hardware/library builds and sampled decoding can change regenerated scores. The original adapter weights are not bundled; training recreates an adapter from the published manifest, not necessarily a bit-identical checkpoint.

## 6. Repository layout

| Path | Contents |
| --- | --- |
| [assignment/reports/](assignment/reports/) | Baseline and final SFT reports |
| [code/sft/](code/sft/) | Dataset restoration and training |
| [code/MMDL-official-vllm/](code/MMDL-official-vllm/) | Base runner, upstream evaluation, judge and scoring |
| [experiments/sft_redesign/](experiments/sft_redesign/) | Reproduction scripts and published artifacts |
| [experiments/nowait/](experiments/nowait/) | Shared decoding implementation |
| [results/](results/) | Historical Base Validation evidence required for reproduction |

See the [detailed reproduction guide](experiments/sft_redesign/README.md) for further information, including dataset provenance and the original run configurations.
