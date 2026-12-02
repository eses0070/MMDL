# MMDL

Reproduce the Qwen3-VL-4B-Instruct LoRA training run and its MMMU evaluations using the [reproduction guide](experiments/sft_redesign/README.md). The repository includes the exact 2,312 training records, image restoration code, training settings, and per-question evaluation results.

## Reproduce

Follow the [reproduction guide](experiments/sft_redesign/README.md) for environment setup, model and dataset restoration, LoRA training, and both Base and SFT evaluations. Run `python3.12 experiments/sft_redesign/verify_artifacts.py` to verify the published artifacts without a GPU.

| Path | Contents |
| --- | --- |
| `assignment/reports/` | [Baseline report](assignment/reports/mmmu_baseline.md) and [Best Model report](assignment/reports/mmmu_best_model.md) |
| `code/sft/` | Training and exact dataset restoration |
| `code/MMDL-official-vllm/` | Base inference, upstream evaluator, judging, guard and scoring |
| `experiments/sft_redesign/` | Reproduction scripts, final evaluation and packaged artifacts |
| `experiments/nowait/` | Shared decoding helpers and pinned token-mask configuration |
| `results/` | Historical final Base validation evidence required for replay and validation inputs |

Earlier exploratory experiments are preserved at [pre-submission snapshot](https://github.com/eses0070/MMDL/tree/archive/pre-submission-20261202), not part of the final run protocol.

## Test results

| Benchmark | Qwen3-VL-4B-Instruct Base | Qwen3-VL-4B-Instruct LoRA SFT |
| --- | ---: | ---: |
| MMMU Test | [59.78% (6,277/10,500)](experiments/sft_redesign/artifacts/evaluation/base-mmmu-test-3407.json) | [57.70% (6,059/10,500)](experiments/sft_redesign/artifacts/evaluation/mmmu-test-3407.json) |
| MMMU-Pro Standard Test (10 options) | [47.92% (829/1,730)](experiments/sft_redesign/artifacts/evaluation/base-mmmu-pro-test-3407.json) | **49.83% mean**, [49.08% (Seed 3407)](experiments/sft_redesign/artifacts/evaluation/mmmu-pro-test-3407.json) and [50.58% (Seed 42)](experiments/sft_redesign/artifacts/evaluation/mmmu-pro-test-42.json) |

The Base runs use Seed 3407, a 2,000-token cap and Ans-Prefix at 1,900 with NoWait off. The LoRA runs use NoWait, with cap/trigger 2,048/1,900 for MMMU and 8,192/7,500 for MMMU-Pro. These are local grading results from distinct decoding settings. Per-question records and full settings are in the [evaluation artifacts](experiments/sft_redesign/artifacts/evaluation).

## Validation references

Historical Base MMMU Validation scored **62.56% (563/900)**. LoRA MMMU Validation scored **62.11%** on average over Seeds 3407 and 42. [Historical Base summary](results/validation900_rules_v1/summary.json) · [LoRA seed means](experiments/sft_redesign/artifacts/evaluation/two-seed-means.json)
