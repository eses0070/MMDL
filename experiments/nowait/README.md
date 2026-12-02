# Shared decoding implementation

The final evaluation uses the NoWait token mask, Ans-Prefix state machine, repetition guard, and the pinned token-mask catalog. These helpers are imported by [evaluate.py](../sft_redesign/evaluate.py). The recorded token catalog hash in `records/run_config.json` is required for generation and must remain unchanged.

Run final evaluations using the [reproduction guide](../sft_redesign/README.md), not the archived exploratory pilot scripts. The earlier standalone pilot and follow-up experiments are preserved in the [archive](https://github.com/eses0070/MMDL/tree/archive/pre-submission-20261202).
