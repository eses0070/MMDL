# Base evaluation

The [reproduction guide](../../experiments/sft_redesign/README.md) contains the commands to recreate Base MMMU and MMMU-Pro Test results using the pinned original Qwen3-VL-4B-Instruct snapshot (no adapter), seed 3407, 2,000 output tokens and Ans-Prefix at 1,900, with NoWait disabled.

The historical final Base Validation reference is 563/900 (62.56%) under local mixed scoring, not official MMMU scoring. Its original predictions, judge outputs, retry records and rule-rescored judgments remain in [results](../../results) because the final validation input restoration and verification depend on them. The rule-rescore replay is documented in [RULES_RESCORE.md](RULES_RESCORE.md).

This directory contains the shared runner, checkpointing, repetition guard, local judge and terminal scoring. The vendored Qwen MMMU evaluator is pinned to commit `96588727e44c78b25ba03ea03b8e12f7e64fd0da`; its license and source hashes are preserved. Use the environments specified by the main reproduction guide.

Earlier exploratory protocols and their results are retained in the [archive](https://github.com/eses0070/MMDL/tree/archive/pre-submission-20261202), not used as the final reported baseline.
