# EvalPlus evaluator port (HumanEval+)

- Upstream: https://github.com/evalplus/evalplus
- Commit: `26d6d00bb1fd0fa37f39c99d5290da67891d1c5e` (2025-10-02, `v0.3.1-44`)
- License: Apache-2.0 (`LICENSE`, copied verbatim); `evalplus/eval/` also
  carries OpenAI's MIT notice (HumanEval), reproduced at the top of `runner.py`.
- Dataset (not vendored; pinned in `benchlib/corpus/eval_pins/humanevalplus.json`):
  `HumanEvalPlus.jsonl.gz` from https://github.com/evalplus/humanevalplus_release
  release `v0.1.10` (the `HUMANEVAL_PLUS_VERSION` at that commit).

## Files copied into `runner.py`

| Upstream | Copied |
|---|---|
| `evalplus/eval/__init__.py` | `is_floats`, `unsafe_execute` |
| `evalplus/eval/utils.py` | `swallow_io`, `time_limit`, `create_tempdir`, `chdir`, `TimeoutException`, `WriteOnlyStringIO`, `redirect_stdin`, `reliability_guard` |
| `evalplus/eval/_special_oracle.py` | `_poly` (HumanEval/32 oracle) |
| `evalplus/gen/util/__init__.py` | `trusted_exec` (record_time=True) |

`untrusted_check` (time-limit rule, whole-split timeout, status mapping) and
`check_correctness` / `get_groundtruth` (`evalplus/evaluate.py`) are ported in
`benchlib/workloads/evals_humanevalplus.py`; defaults from `evalplus/config.py`
(`DEFAULT_MIN_TIME_LIMIT = 4.0`, `DEFAULT_GT_TIME_LIMIT_FACTOR = 4.0`).

## Local modifications

1. `unsafe_execute` reports through stdout lines (`D <i> <0|1>`, `STAT
   pass|fail`, prefixed with a per-run random marker) instead of
   multiprocessing shared memory; the MBPP special oracles are dropped
   (HumanEval only).
2. `np.allclose` is replaced by a pure-Python `allclose` with numpy 2.x
   `isclose` semantics (broadcasting, finite-`y` tolerance test or `x == y`,
   NaN never close, non-numeric/ragged inputs raise); `is_floats` drops its
   `np.ndarray` branch (canonical outputs never contain arrays).
3. `reliability_guard`: a rejected `RLIMIT_AS`/`RLIMIT_DATA` (macOS) is
   skipped instead of raising; `__builtins__["help"] = None` is written as
   `builtins.help = None` because the file runs as `__main__`.
4. `trusted_exec` returns typed-JSON outputs (tuples, sets, dicts, complex,
   bytes and ints over 3,000 bits tagged) instead of Python objects pickled by
   the caller; sets and dicts are written in a canonical order.
5. `main()` adds a CPU-time rlimit backstop and a 1 MiB file-size rlimit, and
   reads its inputs from `payload.json`.
