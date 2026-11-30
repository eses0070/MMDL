# MMDL

Reproduce the Qwen3-VL-4B-Instruct LoRA training run and its MMMU evaluations using the [reproduction guide](experiments/sft_redesign/README.md). The repository includes the exact 2,312 training records, image restoration code, training settings, and per-question evaluation results.

| Run | Seed | Accuracy |
| --- | ---: | ---: |
| Historical Qwen3-VL-4B-Instruct base, MMMU Validation | 3407 | 563/900 (62.56%) |
| LoRA, MMMU Validation | 3407 / 42 | 62.44% / 61.78% (mean 62.11%) |
| LoRA, MMMU-Pro Standard Test (10 options) | 3407 / 42 | 49.08% / 50.58% (mean 49.83%) |
| LoRA, MMMU Test | 3407 | 6,059/10,500 (57.70%) |

These scores use the repository's local grading pipeline. See the [historical baseline summary](results/validation900_rules_v1/summary.json) and the [LoRA evaluation artifacts](experiments/sft_redesign/artifacts/evaluation).
