"""fidelity: how much an optimization changes a model's output, against the original weights.

The protocol (METHODOLOGY §8) has three evidence layers, all measured through
the serving path and all against a per-model **reference pack** built once from
the original weights:

1. distribution — teacher-forced KL / top-token agreement / PPL ratio on a frozen
   held-out prompt set and Wikitext-2 (``evals_fidelity`` ``logprobs`` arm,
   ``metrics``);
2. behavior — 32-token greedy trajectory agreement (``trajectory`` arm) and task
   flips (``tasks``);
3. task recovery — the quality-gate scorers (gsm8k, humaneval-plus, ifeval, mmlu,
   ruler, ...) paired item by item (``tasks``).

Each layer is read against a noise floor measured the same way (the reference
against itself). ``python3.11 -m benchlib.fidelity`` builds packs and renders the
report.
"""
