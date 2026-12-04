# Vendored: IFEval reference implementation

- Upstream: https://github.com/google-research/google-research/tree/e6890f85757dd84e27ca6df2dd30651dafad28e0/instruction_following_eval
- Commit: `e6890f85757dd84e27ca6df2dd30651dafad28e0` (2026-07-22, latest commit touching the directory when vendored on 2026-11-13)
- Paper: Zhou et al., "Instruction-Following Evaluation for Large Language Models", arXiv:2311.07911
- License: Apache-2.0 (`LICENSE`, the google-research repository's license file at the same commit)

## Files copied

| File | Upstream blob sha | Local modifications |
|---|---|---|
| `instructions.py` | `0007359bd37c7b9c1d9557f8937cb6586d2788a7` | `from absl import logging` -> stdlib `import logging` plus `logger = logging.getLogger(__name__)`; the three `logging.error(...)` calls -> `logger.error(...)` (lm-eval does the same); package import path |
| `instructions_registry.py` | `6b42adcc4c8cc827810ab3efa8a06f02bb48c397` | package import path |
| `instructions_util.py` | `d50702400738df4378fe286c0090a416f9a172fa` | none |
| `evaluation_lib.py` | `c87422822f9e1565ca7574ac0b3cee5389c9f44e` | package import path |
| `__init__.py` | (new) | docstring only |

Package import path: `from instruction_following_eval import X` -> `from benchlib.vendor.ifeval import X`.

Not copied: `evaluation_main.py` (absl `app`/`flags` CLI; its loop over prompts is
`benchlib/workloads/evals_ifeval.py`), the tests, `run.sh`, `requirements.txt`, and
`data/` (pinned by sha256 in `benchlib/corpus/eval_pins/ifeval.json` instead).

The absl dependency is gone. The remaining dependencies are `nltk` (3.10.4),
`langdetect` (1.0.9) and `immutabledict` (4.3.1), plus NLTK's `punkt_tab/english`
model. With nltk >= 3.9, `instructions_util`'s
`nltk.data.load("nltk:tokenizers/punkt/english.pickle")` loads the pickle-free
`punkt_tab/english` model instead of the pickle.

## Behavior set by the scorer, not by these files

`benchlib/workloads/evals_ifeval.py` (see its docstring):

- seeds langdetect (`DetectorFactory.seed = 0`);
- points `nltk.data.path` at `<runtime>/nltk_data`, extracted from a pinned `punkt_tab.zip`;
- replaces the module-level `random` of `instructions` and `instructions_util`
  with `random.Random(<dataset key>)` around each strict and loose pass (upstream draws
  from the unseeded global `random`; in the dataset only keys 1122 and 1129 draw).

## Comparison with lm-evaluation-harness

`lm_eval/tasks/ifeval` at `fe13f316285edad122818e39aa059152132267fd` vendors the same
code. After normalising docstrings and style, the only behavioral difference in
`instructions.py` is `RephraseChecker.strip_changes` (non-greedy regex in lm-eval),
which no IFEval instruction uses. `instructions_util.py` differs only by lm-eval's
punkt_tab download helper; `instructions_registry.py` is identical. lm-eval's
`utils.py` drops falsy kwargs before `build_description`; the upstream dataset has
none.
