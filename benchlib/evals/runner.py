"""quality-gate scorers over public eval sets, sent straight to the engine.

Four scorers, each a ``quality-gate`` run (``--scorer``) whose arms are
request modes. Requests go to the engine's own endpoint
(``target.raw_post``: the placement under our lease, or a lab container),
never through the gateway proxy.

``gsm8k`` (all 1,319 test questions) copies vLLM's
``tests/evals/gsm8k/gsm8k_eval.py``; the Morrowmake CMP 170HX recipe's engine
fork (18305948ac) carries the same script. Prompt: the first five train items
as ``Question: …\\nAnswer: …`` shots, then the test question; the score is
the last integer in the reply (commas dropped) against the label's.

* ``completion`` — the script's defaults: ``/v1/completions``, 256 tokens,
  temperature 0, seed 42, stop ``Question`` / ``Assistant:`` /
  ``<|separator|>``. We also name the served model (the script omits it).
* ``chat`` — the script's ``--use-chat-completions`` mode as its README runs
  it: the same prompt as one user message, 1,024 tokens,
  ``chat_template_kwargs {"enable_thinking": false}``, no stop strings. The
  README leaves temperature to the server, which samples; we send 0.

``humaneval`` (all 164 problems), pass@1 greedy, scored like OpenAI's
``human_eval.execution.check_correctness``: the program is the code, the
problem's ``test`` and ``check(<entry_point>)``, with a 3 s limit.

* ``completion`` — the Codex paper's method: the raw prompt on
  ``/v1/completions``, 512 tokens, stop ``\\nclass`` / ``\\ndef`` / ``\\n#`` /
  ``\\nif`` / ``\\nprint`` (the engine takes four; the fifth is applied to
  the reply); the code is prompt + completion.
* ``chat`` — EvalPlus's instruct prompt as one user message, 1,024 tokens,
  thinking off; the code is the first fenced block of the reply. The
  prompt's import lines are prepended, and the prompt itself when the reply
  does not define the entry point.

``gpqa`` (GPQA Diamond, 198 questions) copies OpenAI simple-evals'
``gpqa_eval.py`` (652c89d): its CSV, its zero-shot prompt
(``QUERY_TEMPLATE_MULTICHOICE``: answer as a final ``Answer: $LETTER`` line,
think step by step), its choice order (``random.Random(0)`` draws one
permutation per question per repeat, in order, so repeat 1 is the same with
any repeat count) and its scoring (the first match of
``ANSWER_PATTERN_MULTICHOICE`` in the reply against the correct letter). The
score is the mean over questions × repeats; ``--repeats`` sets the repeat
count (default 1; simple-evals' CLI runs 10), and the receipt carries each
repeat's accuracy. One mode, ``chat``: thinking off, greedy, 8,192 tokens
unless a thinking policy says otherwise (simple-evals' own default sampler
sends temperature 0.5 and 1,024 tokens; we neither sample nor truncate by
default). The dataset asks that its questions not be republished: receipts
reference items by record id, and only replies are stored.

An explicit ``--thinking-policy`` overrides the chat budget and thinking
switch only; completion protocols stay unchanged. ``--thinking-budget``
replaces the policy's budget, and ``--sampling`` (a JSON object such as
``{"temperature": 1.0, "top_p": 0.95}``) replaces the chat requests' greedy
sampling; both are stored in the policy, so receipts carry them. A chat
request's time limit grows with its token limit (``CHAT_MIN_TOKENS_PER_S``). The policy is bound in
pre-registration and receipts. Its observed reasoning mode must agree. A
reply cut off by its token limit, or with no extractable answer, is scored like
any other reply (a wrong answer, as in simple-evals and lm-eval); results count
them as ``truncated`` and ``no_answer`` so a budget that is too small shows.
The CMP target renews its lease while the run lasts.

Generated code runs on the machine running benchlib, one process per problem
under ``sandbox-exec`` (macOS): no network, file writes only inside its own
temporary directory, CPU and file-size limits, and a wall-clock kill.

``context-window`` checks the served window with token-id prompts on
``/v1/completions``: ``max_model_len - 1`` prompt tokens plus 1 output token
must be accepted, ``max_model_len`` prompt tokens must be refused with HTTP
400.

A cell is one item (or one window probe). It is invalid only when its
request failed: a wrong answer is a valid cell that did not pass, counted in
the receipt's ``results``. Answers are recorded per sample (first
``OUTPUT_KEEP_CHARS``); full replies, reasoning included, go to
``OUTPUTS_FILE`` in the run directory. Prompts are referenced by dataset hash
and item id.

``--fill-from RUN_ID`` completes a run whose requests failed (a lost lease, an
engine restart): a new run with the same scorer, thinking policy, repeats,
model and engine launch settings reuses the source's valid cells, sends only
the failed ones again, and is valid when every cell is. Cells the legacy rule
invalidated for a cut-off reply are scored again from their stored answer, not
resampled (resampling a failure until it passes would bias the score up). The
receipt's ``fill`` lists the reused, re-scored and rerun cells.
"""
from __future__ import annotations

import ast
import gzip
import hashlib
import json
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from benchlib.core import protocol as protocol_mod
from benchlib.core import provenance
from benchlib.core.model import Cell, Sample
from benchlib.core.protocol import CellPlan
from benchlib import plugins
from benchlib.corpus import evals as E
from benchlib.workloads.runner import (
    begin_run,
    finish_run,
    make_run,
    opt,
)
import importlib

__all__ = ["EVAL_SCORERS", "MODES", "gsm8k_prompts", "gsm8k_answer",
           "humaneval_program", "extract_code", "execute_program",
           "gpqa_items", "gpqa_answer", "run"]

#: Scorers that live in their own module (the fidelity task layer). Each
#: module exposes ``MODES`` (its arms) and
#: ``run_scorer(run, target, model, modes, workers, cells, samples, *,
#: policy=None, prior=None, journal=None, options=None) -> (results, protocol)``
#: with the same cell/sample conventions as ``_run_gsm8k``; ``options`` carries
#: scorer-specific CLI values (``limit``, ``contexts``).
PLUGIN_SCORERS = {
    "ifeval": "benchlib.evals.ifeval",
    "humaneval-plus": "benchlib.evals.humanevalplus",
    "mmlu": "benchlib.evals.mmlu",
    "ruler": "benchlib.evals.ruler",
    "fidelity": "benchlib.evals.fidelity",
}
EVAL_SCORERS = ("gsm8k", "humaneval", "gpqa", "context-window",
                *PLUGIN_SCORERS)


def plugin(scorer: str):
    """The module of a plugin scorer (imported on first use)."""
    return importlib.import_module(PLUGIN_SCORERS[scorer])
MODES = ("completion", "chat")
DEFAULT_CONCURRENCY = 8
REQUEST_TIMEOUT_S = 600.0
#: context-window probe: client timeout floor in prompt tokens per second
WINDOW_MIN_PREFILL_TPS = 200.0
#: Slowest decode rate a long thinking-mode reply is allowed before its
#: request times out (one stream of several, sampled, on a slow host).
CHAT_MIN_TOKENS_PER_S = 8.0
OUTPUT_KEEP_CHARS = 8000
#: Full replies (reasoning and answer) go to this gzip JSONL file in the run
#: directory, one line per request; the store keeps OUTPUT_KEEP_CHARS.
OUTPUTS_FILE = "outputs.jsonl.gz"
#: Every reply is also appended here (plain JSONL) the moment it finishes, so
#: a run that dies keeps its answers; --fill-from resumes from this file when
#: the source run has no receipt. Removed once the run is recorded.
ANSWERS_FILE = "answers.partial.jsonl"

# vLLM tests/evals/gsm8k/gsm8k_eval.py
GSM8K_INVALID = -9999999
GSM8K_SHOTS = 5
GSM8K_SEED = 42
GSM8K_STOP = ["Question", "Assistant:", "<|separator|>"]
GSM8K_MAX_TOKENS = {"completion": 256, "chat": 1024}

# Codex paper (Chen et al. 2021) / openai human-eval; EvalPlus instruct prompt.
# vLLM's OpenAI API takes at most 4 stop strings: the engine gets the first
# four and the reply is cut at the earliest of all five (greedy, so the text
# is the same as with all five server-side).
HUMANEVAL_STOP = ["\nclass", "\ndef", "\n#", "\nif", "\nprint"]
SERVER_STOP_MAX = 4
HUMANEVAL_MAX_TOKENS = {"completion": 512, "chat": 1024}
HUMANEVAL_TIMEOUT_S = 3.0
HUMANEVAL_INSTRUCTION = ("Please provide a self-contained Python script that "
                         "solves the following problem in a markdown code "
                         "block:")
EXEC_WALL_S = 20.0
EXEC_WORKERS = 8

CONTEXT_WINDOW_TEXT = (
    "The river rose slowly through the night, and by morning the lower "
    "fields were under a hand's depth of brown water. ")


# ---------------------------------------------------------------------------
# GSM8K
# ---------------------------------------------------------------------------

def gsm8k_answer(text: str) -> int:
    """get_answer_value: the last integer in the text, commas dropped."""
    numbers = re.findall(r"\d+", text.replace(",", ""))
    if not numbers:
        return GSM8K_INVALID
    try:
        return ast.literal_eval(numbers[-1])
    except SyntaxError:
        return GSM8K_INVALID


def gsm8k_prompts(train: list, test: list) -> list:
    """(prompt, label) per test question, exactly as _build_gsm8k_prompts."""
    shots = "".join(f"Question: {train[i]['question']}\n"
                    f"Answer: {train[i]['answer']}\n\n"
                    for i in range(GSM8K_SHOTS))
    out = []
    for row in test:
        label = gsm8k_answer(row["answer"])
        if label == GSM8K_INVALID:
            raise E.EvalDataError("GSM8K test label without an integer")
        out.append((shots + f"Question: {row['question']}\nAnswer:", label))
    return out


def _gsm8k_body(model, prompt: str, mode: str) -> tuple[str, dict]:
    if mode == "completion":
        return "/v1/completions", {
            "prompt": prompt, "max_tokens": GSM8K_MAX_TOKENS[mode],
            "model": model,
            "stop": GSM8K_STOP, "temperature": 0.0, "seed": GSM8K_SEED}
    return "/v1/chat/completions", {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": GSM8K_MAX_TOKENS[mode], "model": model,
        "temperature": 0.0, "seed": GSM8K_SEED,
        "chat_template_kwargs": {"enable_thinking": False}}


# ---------------------------------------------------------------------------
# HumanEval
# ---------------------------------------------------------------------------

_FENCE = re.compile(r"```[ \t]*(?:python|py|Python)?[ \t]*\n(.*?)```", re.S)


def extract_code(text: str) -> str:
    """The first fenced code block, else the whole reply."""
    m = _FENCE.search(text or "")
    return m.group(1) if m else (text or "")


def _prompt_imports(prompt: str) -> str:
    return "\n".join(line for line in prompt.splitlines()
                     if line.startswith(("import ", "from ")))


def truncate_at_stops(text: str, stops=HUMANEVAL_STOP) -> str:
    """The text before the earliest stop string."""
    cut = min((i for i in (text.find(s) for s in stops) if i >= 0),
              default=len(text))
    return text[:cut]


def humaneval_program(problem: dict, output: str, mode: str) -> str:
    """check_correctness's program: code + test + check(entry_point)."""
    if mode == "completion":
        code = problem["prompt"] + truncate_at_stops(output)
    else:
        code = extract_code(output)
        if not re.search(rf"^\s*def\s+{re.escape(problem['entry_point'])}\s*\(",
                         code, re.M):
            code = problem["prompt"] + code
        code = _prompt_imports(problem["prompt"]) + "\n" + code
    return (code + "\n" + problem["test"] + "\n"
            + f"check({problem['entry_point']})" + "\n")


def _humaneval_body(model, problem: dict, mode: str) -> tuple[str, dict]:
    if mode == "completion":
        return "/v1/completions", {
            "prompt": problem["prompt"], "model": model,
            "max_tokens": HUMANEVAL_MAX_TOKENS[mode],
            "stop": HUMANEVAL_STOP[:SERVER_STOP_MAX], "temperature": 0.0}
    content = f"{HUMANEVAL_INSTRUCTION}\n```\n{problem['prompt'].strip()}\n```\n"
    return "/v1/chat/completions", {
        "messages": [{"role": "user", "content": content}],
        "max_tokens": HUMANEVAL_MAX_TOKENS[mode], "model": model,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False}}


# The child: human-eval's time_limit + swallow_io around exec, CPU and file
# size limits set before the program runs.
_RUNNER = r'''
import contextlib, io, resource, signal, sys
resource.setrlimit(resource.RLIMIT_CPU, (10, 10))
resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 20, 1 << 20))
program = open(sys.argv[1], encoding="utf-8").read()
timeout = float(sys.argv[2])
class TimeoutException(Exception):
    pass
def handler(signum, frame):
    raise TimeoutException("timed out")
signal.signal(signal.SIGALRM, handler)
signal.setitimer(signal.ITIMER_REAL, timeout)
try:
    with contextlib.redirect_stdout(io.StringIO()), \
            contextlib.redirect_stderr(io.StringIO()):
        exec(compile(program, "candidate.py", "exec"), {})
    result = "passed"
except TimeoutException:
    result = "timed out"
except BaseException as exc:
    result = f"failed: {type(exc).__name__}: {str(exc)[:200]}"
finally:
    signal.setitimer(signal.ITIMER_REAL, 0)
sys.__stdout__.write("\n@@RESULT@@" + result + "\n")
sys.__stdout__.flush()
'''


def _sandbox_profile(workdir: str) -> str:
    return ("(version 1)\n(allow default)\n(deny network*)\n"
            "(deny file-write*)\n"
            f'(allow file-write* (subpath "{workdir}") (literal "/dev/null"))\n')


def execute_program(program: str, timeout: float = HUMANEVAL_TIMEOUT_S, *,
                    python: str | None = None) -> str:
    """Run one candidate in the sandbox: ``passed`` / ``failed: …`` /
    ``timed out``. Fails closed when no sandbox is available."""
    sandbox = shutil.which("sandbox-exec")
    if sandbox is None:
        raise RuntimeError("humaneval executes model code only under "
                           "sandbox-exec (macOS); none on this machine")
    with tempfile.TemporaryDirectory(prefix="benchlib-he-") as tmp:
        work = str(Path(tmp).resolve())
        Path(work, "candidate.py").write_text(program, encoding="utf-8")
        Path(work, "runner.py").write_text(_RUNNER, encoding="utf-8")
        Path(work, "profile.sb").write_text(_sandbox_profile(work))
        env = {"PATH": "/usr/bin:/bin", "HOME": work, "TMPDIR": work,
               "PYTHONDONTWRITEBYTECODE": "1", "LANG": "C.UTF-8"}
        proc = subprocess.Popen(
            [sandbox, "-f", "profile.sb", python or sys.executable, "-I", "-B",
             "runner.py", "candidate.py", str(timeout)],
            cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, start_new_session=True)
        try:
            out, _err = proc.communicate(timeout=EXEC_WALL_S)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.communicate()
            return "timed out"
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
    marker = out.rfind("@@RESULT@@")
    if marker < 0:
        return f"failed: process exited {proc.returncode} without a result"
    return out[marker + len("@@RESULT@@"):].strip()


# ---------------------------------------------------------------------------
# GPQA (OpenAI simple-evals gpqa_eval.py / common.py, 652c89d)

GPQA_MODES = ("chat",)
GPQA_SEED = 0
GPQA_MAX_TOKENS = {"chat": 8192}
GPQA_TEMPLATE = """
Answer the following multiple choice question. The last line of your response should be of the following format: 'Answer: $LETTER' (without quotes) where LETTER is one of ABCD. Think step by step before answering.

{Question}

A) {A}
B) {B}
C) {C}
D) {D}
""".strip()
GPQA_ANSWER_PATTERN = r"(?i)Answer[ \t]*:[ \t]*\$?([A-D])\$?"
_GPQA_CHOICES = ("Correct Answer", "Incorrect Answer 1", "Incorrect Answer 2",
                 "Incorrect Answer 3")


def gpqa_items(rows: list, repeats: int = 1) -> list:
    """(repeat, index, record id, prompt, correct letter) in simple-evals'
    order: ``rows * repeats``, one ``Random(0).sample(range(4), 4)`` each."""
    rng = random.Random(GPQA_SEED)
    items = []
    for n, row in enumerate(rows * repeats):
        perm = rng.sample(range(4), 4)
        choices = [row[_GPQA_CHOICES[i]] for i in perm]
        letter = "ABCD"[choices.index(row["Correct Answer"])]
        prompt = GPQA_TEMPLATE.format(A=choices[0], B=choices[1], C=choices[2],
                                      D=choices[3], Question=row["Question"])
        items.append((n // len(rows), n % len(rows), row.get("Record ID"),
                      prompt, letter))
    return items


def gpqa_answer(text: str):
    """The letter simple-evals extracts (first match), or None."""
    match = re.search(GPQA_ANSWER_PATTERN, text or "")
    return match.group(1) if match else None


def _gpqa_body(model, prompt: str) -> tuple[str, dict]:
    return "/v1/chat/completions", {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": GPQA_MAX_TOKENS["chat"], "model": model,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False}}


# ---------------------------------------------------------------------------
# requests and records
# ---------------------------------------------------------------------------

def _chat_token_limit(default, policy):
    if not policy:
        return default
    reserve = int(policy.get("answer_reserve_tokens") or 0)
    budget = int(policy.get("thinking_budget") or 0) if policy["thinking"] else 0
    return max(default, reserve + budget)


def _chat_temperature(policy) -> float:
    return float(((policy or {}).get("sampling") or {}).get("temperature", 0.0))


def _post(target, path: str, body: dict, policy=None, timeout_s: float | None = None) -> dict:
    chat_policy = policy if path == "/v1/chat/completions" else None
    if chat_policy:
        body = {**body, **(chat_policy.get("sampling") or {}),
                "max_tokens": _chat_token_limit(body["max_tokens"], chat_policy),
                "chat_template_kwargs": {**body.get("chat_template_kwargs", {}),
                                        "enable_thinking": bool(chat_policy["thinking"])}}
    t0 = time.perf_counter()
    try:
        timeout = (max(REQUEST_TIMEOUT_S, getattr(target, "timeout_s", 0) or 0,
                       body["max_tokens"] / CHAT_MIN_TOKENS_PER_S)
                   if chat_policy else max(REQUEST_TIMEOUT_S, timeout_s or 0))
        status, out = target.raw_post(path, body, timeout=timeout)
    except Exception as exc:  # noqa: BLE001 — recorded per item
        status, out = None, f"{type(exc).__name__}: {exc}"
    total_ms = (time.perf_counter() - t0) * 1000.0
    res = {"status": status, "total_ms": total_ms, "text": "",
           "finish_reason": None, "completion_tokens": None,
           "prompt_tokens": None, "error": None, "reasoning_chars": 0,
           "reasoning": "", "thinking_policy": chat_policy}
    if status != 200 or not isinstance(out, dict):
        res["error"] = f"HTTP {status}: {str(out)[:300]}"
        return res
    choice = (out.get("choices") or [{}])[0]
    if "text" in choice:
        res["text"] = choice.get("text") or ""
    else:
        message = choice.get("message") or {}
        res["text"] = message.get("content") or ""
        res["reasoning"] = (message.get("reasoning_content")
                            or message.get("reasoning") or "")
        res["reasoning_chars"] = len(res["reasoning"])
    res["finish_reason"] = choice.get("finish_reason")
    usage = out.get("usage") or {}
    res["completion_tokens"] = usage.get("completion_tokens")
    res["prompt_tokens"] = usage.get("prompt_tokens")
    if (chat_policy and not chat_policy.get("reasoning_always")
            and bool(res["reasoning_chars"]) != bool(chat_policy["thinking"])):
        res["error"] = "requested thinking mode not observed in response channels"
    return res


def _cell(run_id, cid, arm, problems, payload) -> Cell:
    plan = CellPlan(cell_id=cid, arm=arm, cache_state="unknown",
                    context_bucket=None, concurrency=1, rep_index=0)
    return Cell(run_id=run_id, cell_id=cid, arm=arm, cache_state="unknown",
                context_bucket=None, concurrency=1, rep_index=0,
                verdict="invalid" if problems else "valid",
                invalid_reason="; ".join(problems) or None,
                cell_json={"plan": plan.__dict__, **payload})


def _sample(cid, res, scored: dict) -> Sample:
    text = res.get("text") or ""
    sample = Sample(cell_id=cid, sample_idx=0,
                  status=str(res.get("status")), timing_source="client-mono",
                  total_ms=res.get("total_ms"),
                  prompt_tokens=res.get("prompt_tokens"),
                  completion_tokens=res.get("completion_tokens"),
                  output_sha256=provenance.sha256_text(text),
                  correctness_json={**scored,
                                    "finish_reason": res.get("finish_reason"),
                                    "output_text": text[:OUTPUT_KEEP_CHARS],
                                    "error": res.get("error")},
                  engagement_json={"phase": "eval",
                                   "thinking_policy": res.get("thinking_policy"),
                                   "reasoning_chars": res.get("reasoning_chars"),
                                   **({"reused_from": res["reused_from"]}
                                      if res.get("reused_from") else {})})
    # Full reply (reasoning + answer) for the run's outputs file only; the
    # store keeps OUTPUT_KEEP_CHARS of the answer. Not a dataclass field.
    sample._full_output = None if res.get("reused_from") and not res.get("resumed") else {
        "cell_id": cid, "finish_reason": res.get("finish_reason"),
        "completion_tokens": res.get("completion_tokens"),
        "reasoning": res.get("reasoning") or "", "content": text}
    return sample


class _Journal:
    """Appends each finished reply to ANSWERS_FILE and prints a progress line."""

    def __init__(self, run_dir, label: str):
        self.path = Path(run_dir) / ANSWERS_FILE if run_dir else None
        self.label, self.total, self.done = label, 0, 0
        self.lock = threading.Lock()

    def _write(self, cid, res):
        if self.path:
            with open(self.path, "a", encoding="utf-8") as fp:
                fp.write(json.dumps({"cell_id": cid, **res}, ensure_ascii=False) + "\n")

    def seed(self, prior):
        """Carry resumed answers over, so this run can be resumed in turn."""
        for cid, (res, _scored) in prior.items():
            if res.get("resumed"):
                self._write(cid, res)

    def add(self, cid, res):
        with self.lock:
            self.done += 1
            self._write(cid, res)
            print(f"[{self.label}] {self.done}/{self.total} {cid} "
                  f"finish={res.get('finish_reason')} tokens={res.get('completion_tokens')}"
                  + (f" error={str(res['error'])[:80]}" if res.get("error") else ""),
                  file=sys.stderr, flush=True)


def _send(journal, cid, target, path, body, policy):
    res = _post(target, path, body, policy=policy)
    if journal:
        journal.add(cid, res)
    return res


def _fan_out(fn, items, workers):
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        return list(ex.map(fn, items))


def _reused(res) -> dict:
    return {"reused_from": res["reused_from"]} if res.get("reused_from") else {}


def _summary(rows: list) -> dict:
    total = len(rows)
    passed = sum(1 for r in rows if r["ok"])
    errors = sum(1 for r in rows if r["error"])
    out = {"passed": passed, "total": total, "errors": errors,
           "truncated": sum(1 for r in rows if r["finish_reason"] == "length"),
           "accuracy": round(passed / total, 4) if total else None}
    if any("invalid" in r for r in rows):
        out["no_answer"] = sum(1 for r in rows if r.get("invalid"))
    return out


# ---------------------------------------------------------------------------
# scorer runs
# ---------------------------------------------------------------------------

def _run_gsm8k(run, target, model, modes, workers, cells, samples, policy=None,
               prior=None, journal=None):
    prior = prior or {}
    items = gsm8k_prompts(E.load_jsonl("gsm8k-train"),
                          E.load_jsonl("gsm8k-test"))
    results = {}
    for mode in modes:
        def one(i):
            cid = f"gsm8k.{mode}.{i:04d}"
            prompt, label = items[i]
            if cid in prior:
                res, scored = prior[cid]
                if scored is not None:
                    return i, res, scored
            else:
                res = _send(journal, cid, target, *_gsm8k_body(model, prompt, mode),
                            policy)
            pred = gsm8k_answer(res["text"]) if not res["error"] else GSM8K_INVALID
            return i, res, {"ok": pred == label, "pred": pred, "label": label,
                            "invalid": pred == GSM8K_INVALID}
        if journal:
            journal.total += sum(f"gsm8k.{mode}.{i:04d}" not in prior
                                 for i in range(len(items)))
        rows = []
        for i, res, scored in _fan_out(one, range(len(items)), workers):
            cid = f"gsm8k.{mode}.{i:04d}"
            cells.append(_cell(run.run_id, cid, mode,
                               [res["error"]] if res["error"] else [],
                               {"item": i, "scorer": scored, **_reused(res)}))
            samples.append(_sample(cid, res, scored))
            rows.append({**scored, "error": res["error"],
                         "finish_reason": res["finish_reason"]})
        results[mode] = _summary(rows)
    return results, {
        "source": "vllm tests/evals/gsm8k/gsm8k_eval.py",
        "shots": GSM8K_SHOTS, "seed": GSM8K_SEED, "stop": GSM8K_STOP,
        "max_tokens": {**GSM8K_MAX_TOKENS,
                       "chat": _chat_token_limit(GSM8K_MAX_TOKENS["chat"], policy)},
        "temperature": {"completion": 0.0, "chat": _chat_temperature(policy)},
        "thinking_policy": policy,
        "chat_template_kwargs": {"enable_thinking": bool(policy and policy["thinking"])},
        "dataset": E.dataset_receipt("gsm8k-train", "gsm8k-test")}


def _humaneval_cid(task: str, mode: str) -> str:
    return f"humaneval.{mode}.{task.split('/')[-1]:0>3}"


def _run_humaneval(run, target, model, modes, workers, cells, samples, policy=None,
                   prior=None, journal=None):
    prior = prior or {}
    problems = E.load_jsonl("humaneval")
    results = {}
    for mode in modes:
        def ask(p):
            cid = _humaneval_cid(p["task_id"], mode)
            if cid in prior:
                return prior[cid][0]
            return _send(journal, cid, target, *_humaneval_body(model, p, mode), policy)
        if journal:
            journal.total += sum(_humaneval_cid(p["task_id"], mode) not in prior
                                 for p in problems)
        outs = _fan_out(ask, problems, workers)

        def judge(pair):
            problem, res = pair
            cid = _humaneval_cid(problem["task_id"], mode)
            if cid in prior and prior[cid][1] is not None:
                return prior[cid][1]["result"]
            if res["error"]:
                return "not run: request failed"
            return execute_program(humaneval_program(problem, res["text"], mode))
        verdicts = _fan_out(judge, list(zip(problems, outs)), EXEC_WORKERS)
        rows = []
        for problem, res, result in zip(problems, outs, verdicts):
            task = problem["task_id"]
            cid = _humaneval_cid(task, mode)
            scored = {"ok": result == "passed", "task_id": task,
                      "result": result}
            cells.append(_cell(run.run_id, cid, mode,
                               [res["error"]] if res["error"] else [],
                               {"item": task, "scorer": scored, **_reused(res)}))
            samples.append(_sample(cid, res, scored))
            rows.append({**scored, "error": res["error"],
                         "finish_reason": res["finish_reason"]})
        results[mode] = _summary(rows)
    return results, {
        "source": "openai human-eval check_correctness; Codex-paper stops "
                  "(completion), EvalPlus instruct prompt (chat)",
        "stop": HUMANEVAL_STOP,
        "server_stop": HUMANEVAL_STOP[:SERVER_STOP_MAX],
        "max_tokens": {**HUMANEVAL_MAX_TOKENS,
                       "chat": _chat_token_limit(HUMANEVAL_MAX_TOKENS["chat"], policy)},
        "thinking_policy": policy,
        "timeout_s": HUMANEVAL_TIMEOUT_S,
        "temperature": {"completion": 0.0, "chat": _chat_temperature(policy)},
        "instruction": HUMANEVAL_INSTRUCTION,
        "sandbox": "sandbox-exec: no network, writes only in a temp dir",
        "dataset": E.dataset_receipt("humaneval")}


def _run_gpqa(run, target, model, workers, cells, samples, policy=None,
              repeats=1, prior=None, journal=None):
    prior = prior or {}
    rows = E.load_csv("gpqa-diamond")
    items = gpqa_items(rows, repeats)

    def one(item):
        rep_i, idx, record, prompt, letter = item
        cid = f"gpqa.chat.r{rep_i}.{idx:03d}"
        if cid in prior:
            res, scored = prior[cid]
            if scored is not None:
                return res, scored
        else:
            res = _send(journal, cid, target, *_gpqa_body(model, prompt), policy)
        pred = gpqa_answer(res["text"]) if not res["error"] else None
        return res, {"ok": pred == letter, "pred": pred, "label": letter,
                     "invalid": pred is None, "record_id": record,
                     "repeat": rep_i, "domain": rows[idx].get("High-level domain")}
    if journal:
        journal.total += sum(f"gpqa.chat.r{it[0]}.{it[1]:03d}" not in prior
                             for it in items)
    rows_out = []
    for (rep_i, idx, _record, _prompt, _letter), (res, scored) in zip(
            items, _fan_out(one, items, workers)):
        cid = f"gpqa.chat.r{rep_i}.{idx:03d}"
        cells.append(_cell(run.run_id, cid, "chat",
                           [res["error"]] if res["error"] else [],
                           {"item": scored["record_id"], "scorer": scored,
                            **_reused(res)}))
        samples.append(_sample(cid, res, scored))
        rows_out.append({**scored, "error": res["error"],
                         "finish_reason": res["finish_reason"]})
    summary = _summary(rows_out)
    summary["repeats"] = repeats
    summary["per_repeat_accuracy"] = [
        round(sum(r["ok"] for r in rows_out if r["repeat"] == k)
              / len(rows), 4) for k in range(repeats)]
    domains = sorted({r["domain"] for r in rows_out if r["domain"]})
    summary["per_domain"] = {
        d: {"passed": sum(r["ok"] for r in rows_out if r["domain"] == d),
            "total": sum(1 for r in rows_out if r["domain"] == d)}
        for d in domains}
    return {"chat": summary}, {
        "source": "openai simple-evals gpqa_eval.py (652c89d), diamond",
        "template": GPQA_TEMPLATE, "answer_pattern": GPQA_ANSWER_PATTERN,
        "permutation": f"random.Random({GPQA_SEED}).sample(range(4), 4) per "
                       "question per repeat, rows * repeats order",
        "repeats": repeats,
        "max_tokens": {"chat": _chat_token_limit(GPQA_MAX_TOKENS["chat"], policy)},
        "temperature": {"chat": _chat_temperature(policy)},
        "thinking_policy": policy,
        "dataset": E.dataset_receipt("gpqa-diamond")}


def _run_context_window(run, target, model, cells, samples):
    status, tok = target.raw_post("/tokenize", {"model": model,
                                                "prompt": CONTEXT_WINDOW_TEXT})
    if status != 200 or not isinstance(tok, dict) or not tok.get("max_model_len"):
        raise RuntimeError(f"/tokenize failed: HTTP {status} {str(tok)[:200]}")
    window = int(tok["max_model_len"])
    unit = [int(t) for t in tok["tokens"]]
    ids = (unit * (window // len(unit) + 1))[:window]
    probes = [("fits", window - 1, 200), ("over", window, 400)]
    rows = []
    for name, n, expect in probes:
        # the "fits" probe prefills the whole window: a fixed client timeout
        # fails long windows on slower engines (1M tokens at ~500 tok/s is
        # ~35 min), so it scales with the prompt (floor WINDOW_MIN_PREFILL_TPS)
        res = _post(target, "/v1/completions", {
            "model": model, "prompt": ids[:n], "max_tokens": 1,
            "temperature": 0.0}, timeout_s=n / WINDOW_MIN_PREFILL_TPS)
        ok = res["status"] == expect and (expect != 200
                                          or (res["completion_tokens"] or 0) >= 1)
        scored = {"ok": ok, "prompt_tokens": n, "expected_status": expect,
                  "status": res["status"]}
        cid = f"context-window.{name}"
        cells.append(_cell(run.run_id, cid, "measure",
                           [] if ok else [f"{n} prompt tokens: HTTP "
                                          f"{res['status']}, expected {expect}"],
                           {"scorer": scored}))
        res = dict(res, error=None if ok else res["error"])
        samples.append(_sample(cid, res, scored))
        rows.append({**scored, "error": None if ok else "unexpected status",
                     "finish_reason": res["finish_reason"]})
    return {"measure": _summary(rows)}, {"max_model_len": window,
                                         "probes": [{"prompt_tokens": n,
                                                     "max_tokens": 1,
                                                     "timeout_s": max(REQUEST_TIMEOUT_S, n / WINDOW_MIN_PREFILL_TPS),
                                                     "expected_status": e}
                                                    for _, n, e in probes]}


def _prior_entry(source: str, sample: dict, rescore: bool):
    """(res, scored) of a stored cell; scored None means score its answer
    again under the current rule (legacy truncation cells)."""
    scored = dict(sample.get("correctness_json") or {})
    engagement = sample.get("engagement_json") or {}
    status = str(sample.get("status"))
    res = {"status": int(status) if status.isdigit() else None,
           "total_ms": sample.get("total_ms"),
           "text": scored.pop("output_text", "") or "",
           "finish_reason": scored.pop("finish_reason", None),
           "completion_tokens": sample.get("completion_tokens"),
           "prompt_tokens": sample.get("prompt_tokens"), "error": None,
           "reasoning_chars": engagement.get("reasoning_chars") or 0,
           "reasoning": "", "thinking_policy": engagement.get("thinking_policy"),
           "reused_from": source}
    scored.pop("error", None)
    return res, (None if rescore else scored)


def _resume_plan(source: str, out_dir, policy):
    """Plan for a source run that died before its receipt: reuse every reply
    it saved to ANSWERS_FILE without an error, scored again from its text."""
    d = Path(out_dir or ".") / source
    path = d / ANSWERS_FILE
    if not out_dir or not path.exists():
        raise ValueError(f"--fill-from: no recorded run {source!r} with a receipt "
                         f"and no saved answers at {path}")
    manifest = json.loads((d / "manifest.json").read_text())
    ran = [n for n in manifest.get("notes") or [] if n.startswith("eval-thinking-policy:")]
    ours = ["eval-thinking-policy:" + json.dumps(policy, sort_keys=True)] if policy else []
    if ran != ours:
        raise ValueError(f"--fill-from: {source} ran thinking policy {ran}, not {ours}")
    prior = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue  # a line cut off when the run died
        cid = rec.pop("cell_id")
        if rec.get("status") == 200 and not rec.get("error"):
            prior[cid] = ({**rec, "reused_from": source, "resumed": True}, None)
    return prior, None, manifest.get("model") or {}, {
        "source_run": source, "source_verdict": "no receipt (resumed from saved answers)",
        "reused_cells": 0, "rescored_cells": sorted(prior), "rerun_cells": None}


def _fill_plan(store, source: str, scorer: str, modes, policy, repeats, out_dir=None):
    """Cells of ``source`` a fill run reuses, and the ones it reruns.

    Valid cells are reused as recorded. Cells invalidated only by the legacy
    truncation rule are reused and scored again from their stored answer.
    Every other invalid cell (failed request, contention) is rerun."""
    rows = store.query("SELECT run_id, verdict, receipt_path, model_json "
                       "FROM runs WHERE run_id = ?", (source,))
    if not rows or not rows[0].get("receipt_path"):
        return _resume_plan(source, out_dir, policy)
    receipt = json.loads(Path(rows[0]["receipt_path"]).read_text())
    protocol = receipt.get("protocol") or {}
    if receipt.get("scorer") != scorer:
        raise ValueError(f"--fill-from: {source} ran scorer "
                         f"{receipt.get('scorer')!r}, not {scorer!r}")
    if sorted(receipt.get("results") or {}) != sorted(modes):
        raise ValueError(f"--fill-from: {source} ran modes "
                         f"{sorted(receipt.get('results') or {})}, not {sorted(modes)}")
    if protocol.get("thinking_policy") != policy:
        raise ValueError(f"--fill-from: {source} ran thinking policy "
                         f"{protocol.get('thinking_policy')}, not {policy}")
    if scorer == "gpqa" and protocol.get("repeats", 1) != repeats:
        raise ValueError(f"--fill-from: {source} ran {protocol.get('repeats')} "
                         f"repeats, not {repeats}")
    samples = {smp["cell_id"]: smp for smp in store.query_samples(source)}
    # Invalid reasons whose stored reply is scored again rather than resampled
    # (resampling only the failures would bias the score upward); plugins
    # register them (``FILL_RESCORE_REASONS``).
    rescore_reasons = {r for table in plugins.hooks("FILL_RESCORE_REASONS") for r in table}
    prior, rerun, rescored = {}, [], []
    for cell in store.query_cells(source):
        cid, reason = cell["cell_id"], cell.get("invalid_reason") or ""
        smp = samples.get(cid)
        rescore = reason in rescore_reasons
        if smp is not None and (cell["verdict"] == "valid" or rescore):
            prior[cid] = _prior_entry(source, smp, rescore=rescore)
            if rescore:
                rescored.append(cid)
        else:
            rerun.append(cid)
    model = (json.loads(rows[0]["model_json"]) if isinstance(rows[0]["model_json"], str)
             else rows[0]["model_json"]) or {}
    return prior, receipt, model, {
        "source_run": source, "source_verdict": rows[0]["verdict"],
        "reused_cells": len(prior) - len(rescored),
        "rescored_cells": sorted(rescored), "rerun_cells": sorted(rerun)}


def _write_outputs(run, samples) -> dict | None:
    """Full replies of this run's requests to ``OUTPUTS_FILE`` (gzip JSONL)."""
    records = [s._full_output for s in samples
               if getattr(s, "_full_output", None)]
    if not run.dir_path or not records:
        return None
    path = Path(run.dir_path) / OUTPUTS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as fp:
        for rec in records:
            fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return {"file": OUTPUTS_FILE, "records": len(records),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _contention(target, workload):
    """Host contention receipt (fail closed, like correctness)."""
    fn = getattr(target, "contention_receipt", None)
    receipt = fn() if callable(fn) else None
    ok, reason = protocol_mod.gate_contention(receipt, workload)
    return ok, reason, (receipt.to_dict() if hasattr(receipt, "to_dict")
                        else receipt)


def run(workload, target, store, args) -> Any:
    """One eval scorer as a quality-gate run (see the module docstring)."""
    scorer = str(opt(args, "scorer"))
    if scorer not in EVAL_SCORERS:
        raise ValueError(f"eval scorers are {EVAL_SCORERS}, not {scorer!r}")
    model = opt(args, "model") or getattr(target, "model", None)
    scorer_modes = (plugin(scorer).MODES if scorer in PLUGIN_SCORERS else
                    GPQA_MODES if scorer == "gpqa" else MODES)
    modes = ([str(a) for a in (opt(args, "arms", "arm") or scorer_modes)]
             if scorer != "context-window" else ["measure"])
    unknown = [m for m in modes
               if scorer != "context-window" and m not in scorer_modes]
    if unknown:
        raise ValueError(f"{scorer} modes are {scorer_modes}, not {unknown}")
    repeats = opt(args, "repeats")
    if repeats is not None and scorer != "gpqa":
        raise ValueError("--repeats applies to the gpqa scorer only")
    repeats = 1 if repeats is None else int(repeats)
    if repeats < 1:
        raise ValueError("--repeats must be at least 1")
    conc = opt(args, "concurrency")
    workers = int(conc[0] if isinstance(conc, (list, tuple)) else
                  (str(conc).split(",")[0] if conc else DEFAULT_CONCURRENCY))
    if store is None and not opt(args, "dry_run"):
        raise ValueError("quality_evals.run: store required outside dry-run")
    policy = opt(args, "thinking_policy") if scorer != "context-window" else None
    if policy is None and scorer != "context-window":
        # A model class without a no-thinking mode (Inkling: effort "none" still
        # writes a reasoning trace) carries its own policy; every other model
        # keeps the scorers' bare protocol unless --thinking-policy is given.
        # gate imports this module, so the policy table is read lazily.
        from benchlib.evals.gate import thinking_policy_for
        implied = thinking_policy_for(opt(args, "model") or getattr(target, "model", None))
        if implied and implied.get("evals_default"):
            policy = implied
    fill_from = opt(args, "fill_from")
    prior, fill, fill_receipt, fill_model = {}, None, None, None
    if fill_from:
        if scorer == "context-window":
            raise ValueError("--fill-from applies to the eval scorers, not context-window")
        if store is None:
            raise ValueError("--fill-from needs the record store")
        prior, fill_receipt, fill_model, fill = _fill_plan(
            store, str(fill_from), scorer, modes, policy, repeats,
            out_dir=opt(args, "out_dir"))
    run_obj = make_run(workload, target, args, arms=modes,
                       cache_states=["unknown"], context_buckets=[],
                       concurrency=workers,
                       temperature=(_chat_temperature(policy)
                                    if "chat" in modes else 0.0),
                       seed=GSM8K_SEED if scorer == "gsm8k" else 0,
                       corpus_id=E.EVALS_ID, fixtures_used=[],
                       output_target=None, purpose=opt(args, "purpose",
                                                       default="quality"))
    if policy and "chat" in modes:
        run_obj.notes.append("eval-thinking-policy:" + json.dumps(policy, sort_keys=True))
    if fill:
        run_obj.notes.append(f"filled-from:{fill['source_run']}")
        ours = run_obj.model.to_json() if run_obj.model else {}
        for key in ("requested_id", "resolved_id"):
            if ours.get(key) != fill_model.get(key):
                raise ValueError(f"--fill-from: model {key} {ours.get(key)!r} "
                                 f"differs from the source run's "
                                 f"{fill_model.get(key)!r}")
        if fill_receipt is not None and run_obj.settings != fill_receipt.get("settings"):
            raise ValueError("--fill-from: the engine launch settings differ from "
                             "the source run's; a fill must run the same engine")
    if opt(args, "dry_run"):
        print(json.dumps({"dry_run": True, "workload": workload.id,
                          "class_version": workload.version,
                          "run_id": run_obj.run_id, "scorer": scorer,
                          "modes": modes, "concurrency": workers,
                          "thinking_policy": policy,
                          "fill": fill}, indent=2))
        return run_obj
    if not callable(getattr(target, "raw_post", None)):
        raise ValueError(f"the {scorer} scorer sends to the engine directly: "
                         "the target needs raw_post (e.g. --target openai)")
    begin_run(workload, run_obj, args, arms=modes, plans=[], reps=1,
              seed=run_obj.workload.seed)
    cells, samples = [], []
    journal = _Journal(run_obj.dir_path, scorer)
    journal.seed(prior)
    ok_start, reason_start, contention_start = _contention(target, workload)
    t0 = time.monotonic()
    if scorer == "gsm8k":
        results, protocol = _run_gsm8k(run_obj, target, model, modes, workers,
                                       cells, samples, policy=policy, prior=prior,
                                       journal=journal)
    elif scorer == "humaneval":
        results, protocol = _run_humaneval(run_obj, target, model, modes,
                                           workers, cells, samples, policy=policy,
                                           prior=prior, journal=journal)
    elif scorer == "gpqa":
        results, protocol = _run_gpqa(run_obj, target, model, workers, cells,
                                      samples, policy=policy, repeats=repeats,
                                      prior=prior, journal=journal)
    elif scorer in PLUGIN_SCORERS:
        results, protocol = plugin(scorer).run_scorer(
            run_obj, target, model, modes, workers, cells, samples,
            policy=policy, prior=prior, journal=journal,
            options={"limit": opt(args, "limit"),
                     "contexts": opt(args, "contexts")})
    else:
        results, protocol = _run_context_window(run_obj, target, model,
                                                cells, samples)
    elapsed = round(time.monotonic() - t0, 1)
    ok_end, reason_end, contention_end = _contention(target, workload)
    if not (ok_start and ok_end):
        reason = reason_start if not ok_start else reason_end
        for c in cells:
            if c.verdict == "valid":
                c.verdict = "invalid"
                c.invalid_reason = f"contention: {reason}"
    if (fill_receipt is not None
            and json.loads(json.dumps(protocol)) != fill_receipt.get("protocol")):
        for c in cells:
            if c.verdict == "valid":
                c.verdict = "invalid"
                c.invalid_reason = "fill: protocol differs from the source run's"
    outputs = _write_outputs(run_obj, samples)
    for mode, r in results.items():
        print(f"[{scorer}] {mode}: {r['passed']}/{r['total']}"
              + (f", {r['errors']} request errors" if r["errors"] else ""),
              file=sys.stderr, flush=True)
    recorded = finish_run(store, run_obj, cells, samples, receipt_extras={
        "quality_gate": workload.version, "workload": workload.id,
        "scorer": scorer, "endpoint": "engine-direct",
        "concurrency": workers, "protocol": protocol, "results": results,
        "elapsed_s": elapsed,
        "contention": {"start": contention_start, "end": contention_end},
        "lease_renewals": getattr(target, "lease_renewals", None),
        "outputs": outputs, "fill": fill,
        "pass_rate": {"passed": sum(r["passed"] for r in results.values()),
                      "total": sum(r["total"] for r in results.values())}})
    if journal.path:
        journal.path.unlink(missing_ok=True)  # the run is recorded; outputs file has it all
    return recorded
