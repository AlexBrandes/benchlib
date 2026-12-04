"""``humanevalplus`` quality-gate scorer: HumanEval+ (EvalPlus, Liu et al. 2023).

Dataset: EvalPlus's official release ``HumanEvalPlus.jsonl.gz`` v0.1.10 (the
version ``evalplus.data.humaneval.HUMANEVAL_PLUS_VERSION`` pins at EvalPlus
26d6d00bb1fd), 164 tasks, pinned by sha256 in
``benchlib/corpus/eval_pins/humanevalplus.json``.

Generation is the ``humaneval`` scorer's (``quality_evals._humaneval_body``),
fed the HumanEval+ prompts: same two modes, bodies, stops and token limits.

* ``completion`` - raw prompt on ``/v1/completions``, 512 tokens, Codex stops
  (four sent to the engine, the fifth applied to the reply); the solution is
  prompt + completion.
* ``chat`` - EvalPlus's instruct prompt as one user message, 1,024 tokens,
  thinking off; the solution is the first fenced block, with the prompt's
  import lines prepended and the prompt itself when the block does not define
  the entry point.

The solution is built exactly as ``quality_evals.humaneval_program`` builds
its program, minus the appended ``test``/``check()`` lines.

Scoring copies EvalPlus's evaluator (``evalplus/evaluate.py``
``get_groundtruth``/``check_correctness``, ``evalplus/eval/__init__.py``
``untrusted_check``/``unsafe_execute``/``is_floats``, at 26d6d00bb1fd, ported
in ``benchlib/vendor/humanevalplus/runner.py``):

* Expected outputs come from running ``prompt + canonical_solution`` on every
  ``base_input`` and ``plus_input`` (``trusted_exec``: deep-copied inputs,
  per-input wall time). They are cached under
  ``<runtime>/corpus/evals/humanevalplus-groundtruth-gt1-<dataset sha256>.json.gz``.
* A solution is checked twice, on the base inputs and on the plus inputs, each
  in a fresh process. Per input: time limit
  ``max(min_time_limit=4.0, gt_time_limit_factor=4.0 * ground-truth time)``;
  output compared with ``==``; for float outputs (or a task ``atol``) a
  mismatch is retried as same type, same length and
  ``np.allclose(out, exp, rtol=1e-07, atol)`` with ``atol`` forced to 1e-6
  for floats; ``find_zero`` (HumanEval/32) uses the special oracle
  ``abs(poly(xs, out)) <= atol``. ``fast_check`` is on (EvalPlus's default,
  ``--test-details`` off): the first failing input stops the split. Whole-split
  limit ``min(60, sum(time limits)) + 2`` s; a child that dies without a
  verdict is ``timeout``.
* A cell passes (``ok``) when base AND plus pass, EvalPlus's HumanEval+ metric;
  ``base_ok`` alone is its "humaneval (base tests)" metric. Results report
  pass@1 for both (greedy, one sample per task, so pass@1 = fraction passed).

Deviations from EvalPlus (also in the receipt's ``protocol.deviations``):

1. Generation is benchlib's ``humaneval`` protocol, not ``evalplus.codegen``:
   completion mode uses the Codex stop list and 512 tokens (EvalPlus: its EOS
   list plus ``\\ndef ``/``\\nclass ``/``\\nimport ``/``\\nfrom ``/``\\nassert ``,
   768 tokens); chat mode sends no assistant prefill (EvalPlus pre-fills
   "Below is a Python script with a self-contained function ..." and an
   opening fence), allows 1,024 tokens, and extracts the first fenced block
   instead of running ``evalplus.sanitize``.
2. Execution runs under ``sandbox-exec`` (no network, writes only in the
   process's temp dir; the profile of ``quality_evals.execute_program``) as
   one subprocess per (task, split) instead of a forked multiprocessing child;
   the whole-split wall limit gets 1 s extra for interpreter start-up. A CPU
   rlimit (wall limit + 5 s) and a 1 MiB file-size rlimit are backstops.
   EvalPlus's 4 GiB RLIMIT_AS/RLIMIT_DATA cap is attempted but macOS rejects
   it, so no memory cap applies (EvalPlus's macOS workaround,
   ``EVALPLUS_MAX_MEMORY_BYTES=-1``, does the same).
3. ``np.allclose`` is a pure-Python port (benchlib's Python has no numpy):
   numeric scalars and rectangular nested lists/tuples with broadcasting,
   ``|x-y| <= atol + rtol*|y|`` with finite ``y`` or ``x == y``, NaN never
   close; anything numpy cannot subtract fails. Generated code cannot import
   numpy either (true of the ``humaneval`` scorer too).
4. Ground truth runs in the sandbox (EvalPlus runs it in-process as trusted
   code) and is cached as typed JSON instead of pickle; reference times are
   measured on the scoring host, as in EvalPlus.
5. The per-split verdict travels as stdout lines, not shared memory.

``rescore``: offline HumanEval+ verdicts for a stored ``humaneval`` run
(``python3.11 -m benchlib.evals.humanevalplus rescore <run_dir>
[--out file.json]``). Each reply in the run's ``outputs.jsonl.gz`` (or, for
cells missing there, the store's first ``OUTPUT_KEEP_CHARS`` characters) is
scored under HumanEval+ with the same solution construction. Mapping:
``humaneval.<mode>.<NNN>`` -> ``HumanEval/<NNN>``; HumanEval+ keeps every
task id, entry point and ``test``, and changes one prompt: HumanEval/115
(``max_fill``) has ``import math`` moved from inside the function to the top
(EvalPlus's ``get_human_eval`` applies the same fix). The stored reply for
115 was generated from the original prompt; it is scored with the HumanEval+
prompt (EvalPlus's rule: solution = HumanEval+ prompt + completion), which
only moves the import. Base verdicts can still differ from the recorded
``humaneval`` verdicts because base tests are differential (expected outputs
from EvalPlus's corrected canonical solutions, with contracts and float
tolerances) rather than HumanEval's hand-written ``check`` asserts, and the
time limits differ (4 s per input vs 3 s per program).

``selfcheck``: every task's ``prompt + canonical_solution`` through the same
checker (all must pass base and plus).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import re
import secrets
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from benchlib.corpus import evals as E
from benchlib.evals import runner as Q
from benchlib.core.store import default_db_path

__all__ = ["MODES", "run_scorer", "load_problems", "solution_code",
           "groundtruth", "untrusted_check", "check_solution", "rescore",
           "selfcheck"]

MODES = Q.MODES
SCORER = "humaneval-plus"
DATASET_KEY = "humanevalplus"
EVALPLUS_REPO = "https://github.com/evalplus/evalplus"
EVALPLUS_COMMIT = "26d6d00bb1fd0fa37f39c99d5290da67891d1c5e"
EVALPLUS_DATASET_VERSION = "v0.1.10"

# evalplus/config.py, evalplus/eval/__init__.py, evaluate.py defaults
DEFAULT_MIN_TIME_LIMIT = 4.0
DEFAULT_GT_TIME_LIMIT_FACTOR = 4.0
TIMEOUT_PER_TASK = 60          # EVALPLUS_TIMEOUT_PER_TASK default
FAST_CHECK = True              # evaluate(test_details=False)
MAX_MEMORY_BYTES = 4 * 1024 ** 3
RTOL = 1e-07

STARTUP_ALLOWANCE_S = 1.0
CPU_BACKSTOP_S = 5
GT_WALL_S = 900.0
GT_FORMAT = "gt1"
RUNNER = Path(__file__).resolve().parents[1] / "vendor" / "humanevalplus" / "runner.py"

PASS, FAIL, TIMEOUT = "pass", "fail", "timeout"

DEVIATIONS = [
    "generation is benchlib's humaneval protocol (Codex stops + 512 tokens for "
    "completion; EvalPlus instruct prompt without assistant prefill, 1024 "
    "tokens, first fenced block instead of evalplus.sanitize for chat), not "
    "evalplus.codegen (EOS list, 768 tokens)",
    "each (task, split) runs in its own sandbox-exec subprocess (no network, "
    "temp-dir writes) instead of a forked child; +1 s wall allowance for "
    "interpreter start-up; CPU and 1 MiB file-size rlimits as backstops",
    "no memory cap: macOS rejects RLIMIT_AS/RLIMIT_DATA (EvalPlus's macOS "
    "workaround EVALPLUS_MAX_MEMORY_BYTES=-1 is equivalent)",
    "np.allclose is a pure-Python port (no numpy in benchlib's Python); "
    "generated code cannot import numpy",
    "ground truth runs sandboxed and is cached as typed JSON, not pickle",
]


# ---------------------------------------------------------------------------
# dataset and solutions
# ---------------------------------------------------------------------------

def load_problems(runtime_dir=None) -> list:
    """HumanEval+ tasks in release order (HumanEval/0 ... HumanEval/163)."""
    return E.load_jsonl(DATASET_KEY, runtime_dir)


def cell_id(task_id: str, mode: str) -> str:
    return f"{SCORER}.{mode}.{int(task_id.split('/')[-1]):03d}"


def solution_code(problem: dict, output: str, mode: str) -> str:
    """The code ``humaneval_program`` builds for this reply, without the
    ``test`` and ``check(entry_point)`` lines it appends."""
    program = Q.humaneval_program(problem, output, mode)
    suffix = "\n" + problem["test"] + "\n" + f"check({problem['entry_point']})" + "\n"
    if not program.endswith(suffix):
        raise AssertionError("humaneval_program changed its suffix")
    return program[:-len(suffix)]


# ---------------------------------------------------------------------------
# sandboxed runner
# ---------------------------------------------------------------------------

def _sandbox_run(mode: str, payload: dict, wall_s: float, *,
                 python: str | None = None) -> tuple[list, bool]:
    """Run the vendored runner under sandbox-exec. Returns (result lines,
    killed): the marker-prefixed lines it printed, and whether the wall
    clock limit killed it."""
    sandbox = shutil.which("sandbox-exec")
    if sandbox is None:
        raise RuntimeError("humaneval-plus executes code only under "
                           "sandbox-exec (macOS); none on this machine")
    marker = "@@HEP-" + secrets.token_hex(8) + "@@"
    payload = {**payload, "marker": marker,
               "cpu_limit_s": int(math.ceil(wall_s)) + CPU_BACKSTOP_S}
    with tempfile.TemporaryDirectory(prefix="benchlib-hep-") as tmp:
        work = str(Path(tmp).resolve())
        Path(work, "runner.py").write_text(RUNNER.read_text(encoding="utf-8"),
                                           encoding="utf-8")
        Path(work, "payload.json").write_text(json.dumps(payload), encoding="utf-8")
        Path(work, "profile.sb").write_text(Q._sandbox_profile(work))
        env = {"PATH": "/usr/bin:/bin", "HOME": work, "TMPDIR": work,
               "PYTHONDONTWRITEBYTECODE": "1", "LANG": "C.UTF-8"}
        proc = subprocess.Popen(
            [sandbox, "-f", "profile.sb", python or sys.executable, "-I", "-B",
             "runner.py", mode, "payload.json"],
            cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, errors="replace", start_new_session=True)
        killed = False
        try:
            out, _err = proc.communicate(timeout=wall_s)
        except subprocess.TimeoutExpired:
            killed = True
            os.killpg(proc.pid, signal.SIGKILL)
            out, _err = proc.communicate()
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
    lines = [line[len(marker):] for line in (out or "").splitlines()
             if line.startswith(marker)]
    return lines, killed


def untrusted_check(code: str, inputs: list, entry_point: str, expected: list,
                    atol, ref_time: list, *, fast_check: bool = FAST_CHECK,
                    min_time_limit: float = DEFAULT_MIN_TIME_LIMIT,
                    gt_time_limit_factor: float = DEFAULT_GT_TIME_LIMIT_FACTOR,
                    python: str | None = None) -> tuple[str, list]:
    """EvalPlus ``untrusted_check``: (status, per-input details) for one
    split. ``expected`` is the typed-JSON encoding from the ground truth."""
    time_limits = [max(min_time_limit, gt_time_limit_factor * t) for t in ref_time]
    timeout = min(TIMEOUT_PER_TASK, sum(time_limits)) + 1
    if not fast_check:
        timeout += 1  # extra time for data collection
    lines, _killed = _sandbox_run("check", {
        "dataset": "humaneval", "entry_point": entry_point, "code": code,
        "inputs": inputs, "expected": expected, "time_limits": time_limits,
        "atol": atol, "fast_check": fast_check,
        "maximum_memory_bytes": MAX_MEMORY_BYTES},
        timeout + 1 + STARTUP_ALLOWANCE_S, python=python)
    details, stat = [], None
    for line in lines:
        if line.startswith("D "):
            _, i, v = line.split()
            if int(i) == len(details):
                details.append(v == "1")
        elif line.startswith("STAT "):
            stat = line[5:].strip()
    if stat not in (PASS, FAIL):
        stat = TIMEOUT
    if stat == PASS and (len(details) != len(inputs) or not all(details)):
        stat = FAIL
    return stat, details


def _split_verdict(stat: str, details: list, n_inputs: int) -> dict:
    """Status plus the failing input's index: the first input that failed,
    else (a timeout) the input running when the split was stopped; None when
    the code itself did not load or the split passed."""
    fail = None
    if stat != PASS:
        fail = next((i for i, d in enumerate(details) if not d), None)
        if fail is None and details and len(details) < n_inputs:
            fail = len(details)
        if fail is None and not details and stat == TIMEOUT:
            fail = 0
    return {"status": stat, "fail_index": fail, "progress": len(details),
            "inputs": n_inputs}


def check_solution(problem: dict, solution: str, gt: dict, *,
                   python: str | None = None) -> dict:
    """EvalPlus ``check_correctness`` (base and plus) for one solution."""
    out = {}
    for split in ("base", "plus"):
        inputs = problem[f"{split}_input"]
        stat, details = untrusted_check(
            solution, inputs, problem["entry_point"], gt[split],
            problem["atol"], gt[f"{split}_time"], python=python)
        out[split] = _split_verdict(stat, details, len(inputs))
    return out


def _scored(task_id: str, verdict: dict | None, reason: str | None = None) -> dict:
    if verdict is None:
        return {"ok": False, "task_id": task_id, "base_ok": False,
                "plus_ok": False, "base_status": None, "plus_status": None,
                "base_fail_index": None, "plus_fail_index": None,
                "result": reason}
    b, p = verdict["base"], verdict["plus"]
    base_ok, plus_ok = b["status"] == PASS, p["status"] == PASS

    def word(v):
        return v["status"] + ("" if v["fail_index"] is None
                              else f"@{v['fail_index']}")
    return {"ok": base_ok and plus_ok, "task_id": task_id,
            "base_ok": base_ok, "plus_ok": plus_ok,
            "base_status": b["status"], "plus_status": p["status"],
            "base_fail_index": b["fail_index"], "plus_fail_index": p["fail_index"],
            "base_progress": b["progress"], "plus_progress": p["progress"],
            "result": f"base:{word(b)} plus:{word(p)}"}


# ---------------------------------------------------------------------------
# ground truth
# ---------------------------------------------------------------------------

def _gt_path(runtime_dir=None) -> Path:
    sha = E.FILES[DATASET_KEY]["sha256"]
    return E.eval_dir(runtime_dir) / f"humanevalplus-groundtruth-{GT_FORMAT}-{sha}.json.gz"


def _expected_sha256(tasks: dict) -> str:
    """Hash of the expected outputs only (times excluded)."""
    canon = {t: {"base": v["base"], "plus": v["plus"]} for t, v in tasks.items()}
    return hashlib.sha256(json.dumps(canon, sort_keys=True).encode()).hexdigest()


def compute_groundtruth(problems: list, *, python: str | None = None,
                        log=None) -> dict:
    """EvalPlus ``get_groundtruth``: run each canonical solution on its base
    and plus inputs (sequentially, one sandboxed process per task)."""
    tasks = {}
    for p in problems:
        t0 = time.time()
        lines, killed = _sandbox_run("groundtruth", {
            "code": p["prompt"] + p["canonical_solution"],
            "entry_point": p["entry_point"],
            "base_input": p["base_input"], "plus_input": p["plus_input"]},
            GT_WALL_S, python=python)
        gt = next((json.loads(line[3:]) for line in lines
                   if line.startswith("GT ")), None)
        if gt is None:
            raise E.EvalDataError(f"{p['task_id']}: ground truth failed"
                                  + (" (wall limit)" if killed else ""))
        tasks[p["task_id"]] = gt
        if log:
            log(f"[humaneval-plus] ground truth {p['task_id']} "
                f"{time.time() - t0:.1f}s")
    return tasks


def groundtruth(problems: list | None = None, runtime_dir=None, *,
                python: str | None = None) -> dict:
    """The cached expected outputs (computed once per dataset hash)."""
    path = _gt_path(runtime_dir)
    if path.exists():
        with gzip.open(path, "rt", encoding="utf-8") as f:
            data = json.load(f)
        if (data.get("format") != GT_FORMAT
                or data.get("dataset_sha256") != E.FILES[DATASET_KEY]["sha256"]
                or _expected_sha256(data["tasks"]) != data.get("expected_sha256")):
            raise E.EvalDataError(f"{path}: ground-truth cache does not match "
                                  "its header; delete it to recompute")
        return data
    problems = problems if problems is not None else load_problems(runtime_dir)
    full = load_problems(runtime_dir) if len(problems) != E.FILES[DATASET_KEY]["rows"] \
        else problems
    t0 = time.time()
    tasks = compute_groundtruth(full, python=python,
                                log=lambda m: print(m, file=sys.stderr, flush=True))
    data = {"format": GT_FORMAT,
            "dataset_sha256": E.FILES[DATASET_KEY]["sha256"],
            "python": sys.version.split()[0],
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "compute_s": round(time.time() - t0, 1),
            "expected_sha256": _expected_sha256(tasks), "tasks": tasks}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.part")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump(data, f)
    tmp.rename(path)
    return data


def _gt_receipt(data: dict) -> dict:
    tasks = data["tasks"]
    over = sum(1 for v in tasks.values() for s in ("base", "plus")
               for t in v[f"{s}_time"]
               if DEFAULT_GT_TIME_LIMIT_FACTOR * t > DEFAULT_MIN_TIME_LIMIT)
    return {"file": _gt_path().name, "format": GT_FORMAT,
            "expected_sha256": data["expected_sha256"],
            "inputs_with_limit_over_min": over}


# ---------------------------------------------------------------------------
# scorer run
# ---------------------------------------------------------------------------

def _mode_results(rows: list) -> dict:
    out = Q._summary(rows)
    total = out["total"]
    base = sum(1 for r in rows if r.get("base_ok"))
    plus = sum(1 for r in rows if r["ok"])

    def acc(n):
        return round(n / total, 4) if total else None
    out["base"] = {"passed": base, "total": total, "pass@1": acc(base)}
    out["plus"] = {"passed": plus, "total": total, "pass@1": acc(plus)}
    out["pass@1"] = {"base": acc(base), "plus": acc(plus)}
    return out


def _protocol(policy, limit, gt) -> dict:
    return {
        "source": f"EvalPlus {EVALPLUS_REPO} @ {EVALPLUS_COMMIT} "
                  "(evaluate.py check_correctness, eval/__init__.py "
                  "untrusted_check); HumanEval+ "
                  f"{EVALPLUS_DATASET_VERSION}; generation as benchlib humaneval",
        "metric": "ok = base and plus tests pass (HumanEval+); base_ok = base "
                  "tests only (HumanEval); greedy pass@1",
        "stop": Q.HUMANEVAL_STOP,
        "server_stop": Q.HUMANEVAL_STOP[:Q.SERVER_STOP_MAX],
        "max_tokens": {**Q.HUMANEVAL_MAX_TOKENS,
                       "chat": Q._chat_token_limit(Q.HUMANEVAL_MAX_TOKENS["chat"], policy)},
        "temperature": {"completion": 0.0, "chat": Q._chat_temperature(policy)},
        "thinking_policy": policy,
        "instruction": Q.HUMANEVAL_INSTRUCTION,
        "evaluator": {"min_time_limit": DEFAULT_MIN_TIME_LIMIT,
                      "gt_time_limit_factor": DEFAULT_GT_TIME_LIMIT_FACTOR,
                      "timeout_per_task": TIMEOUT_PER_TASK,
                      "fast_check": FAST_CHECK, "rtol": RTOL,
                      "float_atol": 1e-6,
                      "special_oracle": "HumanEval/32 find_zero: "
                                        "abs(poly(xs, out)) <= atol"},
        "sandbox": "sandbox-exec: no network, writes only in a temp dir",
        "groundtruth": _gt_receipt(gt),
        "limit": limit,
        "deviations": DEVIATIONS,
        "dataset": E.dataset_receipt(DATASET_KEY)}


def run_scorer(run, target, model, modes, workers, cells, samples, *,
               policy=None, prior=None, journal=None, options=None):
    """HumanEval+ cells ``humaneval-plus.<mode>.<NNN>`` (see the docstring)."""
    prior = prior or {}
    options = options or {}
    if options.get("contexts"):
        raise ValueError("--contexts does not apply to humaneval-plus")
    limit = options.get("limit")
    problems = load_problems()
    if limit is not None:
        problems = problems[:int(limit)]
    gt = groundtruth(problems)
    results = {}
    for mode in modes:
        def ask(p):
            cid = cell_id(p["task_id"], mode)
            if cid in prior:
                return prior[cid][0]
            return Q._send(journal, cid, target,
                           *Q._humaneval_body(model, p, mode), policy)
        if journal:
            journal.total += sum(cell_id(p["task_id"], mode) not in prior
                                 for p in problems)
        outs = Q._fan_out(ask, problems, workers)

        def judge(pair):
            problem, res = pair
            cid = cell_id(problem["task_id"], mode)
            if cid in prior and prior[cid][1] is not None:
                return prior[cid][1]
            if res["error"]:
                return _scored(problem["task_id"], None, "not run: request failed")
            code = solution_code(problem, res["text"], mode)
            return _scored(problem["task_id"],
                           check_solution(problem, code, gt["tasks"][problem["task_id"]]))
        verdicts = Q._fan_out(judge, list(zip(problems, outs)), Q.EXEC_WORKERS)
        rows = []
        for problem, res, scored in zip(problems, outs, verdicts):
            cid = cell_id(problem["task_id"], mode)
            cells.append(Q._cell(run.run_id, cid, mode,
                                 [res["error"]] if res["error"] else [],
                                 {"item": problem["task_id"], "scorer": scored,
                                  **Q._reused(res)}))
            samples.append(Q._sample(cid, res, scored))
            rows.append({**scored, "error": res["error"],
                         "finish_reason": res["finish_reason"]})
        results[mode] = _mode_results(rows)
    return results, _protocol(policy, limit, gt)


# ---------------------------------------------------------------------------
# offline: rescore a stored humaneval run, self-check the canonical solutions
# ---------------------------------------------------------------------------

_HE_CELL = re.compile(r"^humaneval\.(completion|chat)\.(\d{3})$")


def _stored_samples(run_id: str, db_path) -> dict:
    """cell_id -> (ok, output_text) from the record store, read-only."""
    path = Path(db_path or default_db_path())
    if not path.exists():
        return {}
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        rows = conn.execute("SELECT cell_id, correctness_json FROM samples "
                            "WHERE run_id = ? AND sample_idx = 0", (run_id,)).fetchall()
    finally:
        conn.close()
    out = {}
    for cid, cj in rows:
        c = json.loads(cj) if cj else {}
        out[cid] = (c.get("ok"), c.get("output_text"))
    return out


def rescore(run_dir, *, db_path=None, runtime_dir=None, workers=None) -> dict:
    """HumanEval+ verdicts for every reply of a stored ``humaneval`` run."""
    run_dir = Path(run_dir)
    receipt_path = run_dir / "receipt.json"
    receipt = json.loads(receipt_path.read_text()) if receipt_path.exists() else {}
    if receipt and receipt.get("scorer") != "humaneval":
        raise ValueError(f"{run_dir}: scorer {receipt.get('scorer')!r}, "
                         "not humaneval")
    run_id = receipt.get("run_id") or run_dir.name
    replies = {}
    outputs = run_dir / Q.OUTPUTS_FILE
    if outputs.exists():
        with gzip.open(outputs, "rt", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                replies[rec["cell_id"]] = (rec.get("content") or "", "outputs")
    stored = _stored_samples(run_id, db_path)
    for cid, (_ok, text) in stored.items():
        if cid not in replies and _HE_CELL.match(cid) and text is not None:
            source = ("store-truncated" if len(text) >= Q.OUTPUT_KEEP_CHARS
                      else "store")
            replies[cid] = (text, source)
    problems = {p["task_id"]: p for p in load_problems(runtime_dir)}
    gt = groundtruth(list(problems.values()), runtime_dir)
    items = []
    for cid in sorted(replies):
        m = _HE_CELL.match(cid)
        if m:
            items.append((cid, m.group(1), f"HumanEval/{int(m.group(2))}"))

    def judge(item):
        cid, mode, task = item
        text, _source = replies[cid]
        code = solution_code(problems[task], text, mode)
        return _scored(task, check_solution(problems[task], code, gt["tasks"][task]))
    verdicts = Q._fan_out(judge, items, workers or Q.EXEC_WORKERS)
    tasks, modes = {}, {}
    for (cid, mode, task), scored in zip(items, verdicts):
        recorded = stored.get(cid, (None, None))[0]
        tasks[cid] = {**scored, "mode": mode, "reply_source": replies[cid][1],
                      "recorded_humaneval_ok": recorded,
                      "prompt_changed": task == "HumanEval/115"}
        modes.setdefault(mode, []).append(tasks[cid])
    summary = {}
    for mode, rows in sorted(modes.items()):
        rec = (receipt.get("results") or {}).get(mode) or {}
        known = [r for r in rows if r["recorded_humaneval_ok"] is not None]
        summary[mode] = {
            "total": len(rows),
            "base_passed": sum(r["base_ok"] for r in rows),
            "plus_passed": sum(r["ok"] for r in rows),
            "pass@1": {"base": round(sum(r["base_ok"] for r in rows) / len(rows), 4),
                       "plus": round(sum(r["ok"] for r in rows) / len(rows), 4)},
            "recorded_humaneval_passed": rec.get("passed"),
            "recorded_humaneval_total": rec.get("total"),
            "base_pass_recorded_fail": sorted(r["task_id"] for r in known
                                              if r["base_ok"] and not r["recorded_humaneval_ok"]),
            "base_fail_recorded_pass": sorted(r["task_id"] for r in known
                                              if not r["base_ok"] and r["recorded_humaneval_ok"]),
            "plus_only_failures": sorted(r["task_id"] for r in rows
                                         if r["base_ok"] and not r["plus_ok"]),
            "missing_replies": 164 - len(rows)}
    return {"run_id": run_id, "run_dir": str(run_dir), "scorer": SCORER,
            "mapping": "humaneval.<mode>.<NNN> -> HumanEval/<NNN>; HumanEval/115 "
                       "prompt differs (import math moved to module level); "
                       "solutions use the HumanEval+ prompt",
            "dataset": E.dataset_receipt(DATASET_KEY),
            "groundtruth": _gt_receipt(gt),
            "deviations": DEVIATIONS[1:],
            "modes": summary, "tasks": tasks}


def selfcheck(runtime_dir=None, workers=None) -> dict:
    """Every canonical solution through the checker (EvalPlus's solution for
    a reference sample: prompt + canonical_solution)."""
    problems = load_problems(runtime_dir)
    gt = groundtruth(problems, runtime_dir)

    def judge(p):
        return _scored(p["task_id"], check_solution(
            p, p["prompt"] + p["canonical_solution"], gt["tasks"][p["task_id"]]))
    rows = Q._fan_out(judge, problems, workers or Q.EXEC_WORKERS)
    return {"total": len(rows), "base_passed": sum(r["base_ok"] for r in rows),
            "plus_passed": sum(r["ok"] for r in rows),
            "failures": {r["task_id"]: r["result"] for r in rows if not r["ok"]},
            "groundtruth": _gt_receipt(gt)}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="benchlib.evals.humanevalplus")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rescore", help="HumanEval+ verdicts for a stored "
                                       "humaneval run (offline)")
    r.add_argument("run_dir")
    r.add_argument("--out", help="write the full JSON report here")
    r.add_argument("--db", help="record store (default: BENCHLIB_DB or the "
                                "runtime store)")
    r.add_argument("--workers", type=int, default=None)
    s = sub.add_parser("selfcheck", help="check every canonical solution")
    s.add_argument("--workers", type=int, default=None)
    sub.add_parser("groundtruth", help="compute or verify the cached "
                                       "expected outputs")
    args = p.parse_args(argv)
    if args.cmd == "rescore":
        report = rescore(args.run_dir, db_path=args.db, workers=args.workers)
        if args.out:
            Path(args.out).write_text(json.dumps(report, indent=1))
        for mode, m in report["modes"].items():
            print(f"{report['run_id']} {mode}: base {m['base_passed']}/{m['total']} "
                  f"plus {m['plus_passed']}/{m['total']} (recorded humaneval "
                  f"{m['recorded_humaneval_passed']}/{m['recorded_humaneval_total']}; "
                  f"base-only flips +{len(m['base_pass_recorded_fail'])} "
                  f"-{len(m['base_fail_recorded_pass'])})")
        return 0
    if args.cmd == "selfcheck":
        report = selfcheck(workers=args.workers)
        print(json.dumps(report, indent=1))
        return 0 if report["plus_passed"] == report["total"] else 1
    data = groundtruth()
    print(json.dumps(_gt_receipt(data)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
