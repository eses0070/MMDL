# Qwen3-VL-4B-Instruct LoRA reproduction

## Setup and execution

Use Linux, Python 3.12 and a single BF16-capable CUDA GPU. The recorded run used an RTX 4090 (24 GiB). vLLM requires a CUDA-compatible driver and a C/C++ compiler with Python development headers. The two environments use different pinned PyTorch versions.

From the repository root:

```bash
python3.12 -m venv .sft-venv
.sft-venv/bin/python -m pip install -r code/sft/requirements.txt
python3.12 -m venv .venv-vllm
.venv-vllm/bin/python -m pip install -r experiments/sft_redesign/requirements-eval.txt

source experiments/sft_redesign/environment.sh
"$train_python" experiments/sft_redesign/bootstrap.py
python3.12 experiments/sft_redesign/verify_artifacts.py

nohup bash -c 'bash experiments/sft_redesign/run.sh && bash experiments/sft_redesign/run_test.sh' \
  > mmdl-reproduction.log 2>&1 &
tail -f mmdl-reproduction.log
```

`run.sh` restores the published dataset, runs a one-step smoke test, trains a fresh adapter and evaluates MMMU Validation. `run_test.sh [all|mmmu-pro|mmmu]` loads that adapter and evaluates the Test splits sequentially. Run outputs, detailed logs, checkpoints and the locally trained adapter are under `results/sft/redesign/`. Rerun the same script to resume saved generation and judging. The published scores are tied to the recorded adapter SHA-256 in [training.json](artifacts/training.json). Hardware, library builds, and batching may affect scores in a new training run.

## Training dataset

[train.jsonl.gz](artifacts/dataset/train.jsonl.gz) expands to the exact ordered SFT manifest, with questions, assistant targets, source revision, source sample ID and ordered image hashes. Train inputs are the manifest and the original images restored on demand from the upstream locations, using SHA-256 verification for both file bytes and decoded RGB pixels. Dataset shards, images, caches, and model weights remain local. Upstream image availability is required for a fresh download. Given a local image cache with an `images/` directory, pass its parent as `--image-cache` to `code/sft/restore_dataset.py`.

| Source | Rows |
| --- | ---: |
| MMVistaReason | 1,327 |
| OpenMMReasoner | 489 |
| MMFineReason | 321 |
| TAT-DQA | 65 |
| BMMR | 65 |
| SpatialChain | 25 |
| VisReason | 20 |
| **Total** | **2,312** |

The published manifest is the exact training input; the earlier selection script and exploratory materials are preserved in the [pre-submission archive](https://github.com/eses0070/MMDL/tree/archive/pre-submission-20261202). Reproduction restores the manifest rather than rerunning exploratory selection or CoT rewriting.

The selection used fixed source totals and prioritized underrepresented subjects with available candidates. A normalized-question check against the released MMMU Validation, MMMU Test, and MMMU-Pro Standard Test manifests found zero exact overlaps. [Dataset statistics](artifacts/dataset/stats.json) list totals for each subject and the source-by-subject breakdown. [Candidate counts](artifacts/dataset/candidate-distribution.json) cover the candidate scan used for this selection. The 321 MMFineReason rows reuse the audited compressed targets. Mean original and compressed CoT lengths were 3,659.70 and 824.41 tokens under the same audit counting rule. See the [dataset verification](artifacts/dataset/verification.json).

Training used the pinned Qwen3-VL-4B-Instruct revision, BF16 SDPA, frozen vision encoder and merger, and rank-16 LoRA (alpha 32, dropout 0.05) on language attention Q/K/V/O. It ran two epochs for 578 optimizer steps with batch size 2, accumulation 4, AdamW, learning rate 2e-5, cosine scheduling, warmup ratio 0.03 and seed 3407. Images used 401,408–2,007,040 pixels. The Qwen chat template and processor preserve image order, and loss is applied to assistant tokens. The longest recorded preflight sequence was 16,784 tokens.

## Evaluation

| Benchmark | Seed | Correct / total | Accuracy | Mean generated tokens | Unextracted | Ans-Prefix success / triggered |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical Base MMMU Validation | 3407 | 563 / 900 | 62.56% | | | |
| LoRA MMMU Validation | 3407 | 562 / 900 | 62.44% | 1,330.78 | 18 | 58 / 58 |
| LoRA MMMU Validation | 42 | 556 / 900 | 61.78% | 1,270.44 | 13 | 57 / 57 |
| Base MMMU-Pro Standard Test | 3407 | 829 / 1,730 | 47.92% | 1,026.21 | 17 | 562 / 562 |
| Base MMMU-Pro Standard Test | 42 | 848 / 1,730 | 49.02% | 1,006.95 | 15 | 520 / 520 |
| Base MMMU Test | 3407 | 6,277 / 10,500 | 59.78% | 997.81 | 164 | 3,250 / 3,261 |
| LoRA MMMU-Pro Standard Test | 3407 | 849 / 1,730 | 49.08% | 1,445.70 | 21 | 132 / 132 |
| LoRA MMMU-Pro Standard Test | 42 | 875 / 1,730 | 50.58% | 1,484.60 | 17 | 129 / 129 |
| LoRA MMMU Test | 3407 | 6,059 / 10,500 | 57.70% | 811.32 | 173 | 2,233 / 2,262 |

The LoRA Validation mean is **62.11%**. The MMMU-Pro Test means are **48.47%** for Base and **49.83%** for LoRA. MMMU Test has one completed seed at the reported budget. [Evaluation artifacts](artifacts/evaluation) record per-item predictions, extraction routes, token counts and outcomes. Run JSON files give per-subject scores, median token counts, model and dataset revisions, and decoding settings. Raw intermediate generation and Judge logs are written by the evaluation scripts during execution.

The LoRA runs use vLLM batches of 32, the pinned Qwen evaluation prompt, 1,003,520–4,014,080 image pixels, temperature 0.7, top-p 0.8, top-k 20, repetition penalty 1.0 and presence penalty 1.5. NoWait, Ans-Prefix and the repetition guard operate per request. Validation and MMMU-Pro use an 8,192-token cap and a 7,500-token trigger. MMMU Test uses 2,048 and 1,900, plus a 4,096-token prefill batch budget. Grading uses Qwen3-8B Judge with terminal rules and Parser v2 fallbacks. The historical Base Validation used its original judge/rules pipeline. Treat these results as local-protocol scores when comparing with official benchmark leaderboards.

Historical Base artifacts include the [original predictions and settings](../../results/validation900_cot8192_guard_full), [original Judge pass](../../results/validation900_cot8192_guard_full_judge), and [62.56% rule-rescored baseline](../../results/validation900_rules_v1). The [baseline replay notes](../../code/MMDL-official-vllm/RULES_RESCORE.md) document the rule-rescore workflow.

### Reproduce the Base Test runs

After the setup above, run the following from the repository root. Both Test splits use the original Base snapshot, batch 32, a cap of 2,000 tokens and Ans-Prefix at token 1,900. MMMU uses seed 3407 and MMMU-Pro uses seeds 3407 and 42. NoWait is off. The Qwen3-8B Judge, terminal rules and Parser v2 use the same local grading pipeline as the LoRA Test runs.

```bash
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

python3.12 experiments/sft_redesign/package_results.py --base-only
python3.12 experiments/sft_redesign/verify_artifacts.py
```

The Test inputs use the released MMMU Test and MMMU-Pro Standard Test splits. MMMU-Pro images are attached in numeric image-slot order for both models, which differs from the reference-order arrangement in the benchmark's example code. The Base and LoRA runs also use different decoding settings, so their accuracy differences cover the full run settings. [MMMU-Pro input documentation](https://github.com/MMMU-Benchmark/MMMU/blob/main/mmmu-pro/README.md#-important-note-in-standard-10-options-setting)
