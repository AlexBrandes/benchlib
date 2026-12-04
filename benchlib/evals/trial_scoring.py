"""benchlib.evals.trial_scoring — the quality trial's deterministic scorers.

The scorers are frozen: a trial's result depends only on the model's replies.
No LLM judge anywhere in this path.

Kinds (one scorer each, keyed to the suite's content hash):

* **numeric** — the final ``ANSWER: <number>`` line only, full numeric match;
  exactly one such line required; no fallback to numbers elsewhere in the text.
* **python_tests** — the answer is assembled with the task's stored
  ``source_prefix``, truncated at the language stop strings, appended with the
  task's test block and executed as one subprocess under ``sandbox-exec``
  (``benchlib.evals.runner.execute_program``: no network, writes
  only in its own temp dir, CPU/file-size rlimits, wall-clock kill). Execution
  failures are recorded distinctly from wrong answers: ``tests_pass`` /
  ``assertion_failed`` (the candidate's value was wrong) / ``execution_failed``
  (candidate code raised, or the harness could not run it) / ``timed_out``.
* **json_object** — the answer must be exactly one JSON object: no fences,
  duplicate keys rejected, NaN/Infinity rejected, exact key set and values.
* **controlled_summary** — a fixed controlled-summary grammar with role
  binding (subject/open/close/location/staff), negation rejected, word bound.

Termination provenance (ported from the study's ``provenance``): a served
choice maps to ``(finish_reason, finish_source)``; missing or unrecognizable
evidence stays unattributable and fails closed. Natural completions (``eos``)
are the only ones that earn scoring credit; every artificial stop
(``stop_string``, ``length``, …) scores zero and is marked invalid — a
truncated answer is a zero, never a dropped pair.
"""
from __future__ import annotations

import hashlib
import json
import re

from benchlib.core import provenance
from pathlib import Path
from benchlib.evals import runner as qe

__all__ = ["KINDS", "INVALID_REASONS", "canonical_hash", "verify_suite",
           "schedule_sha256", "termination_provenance", "classify",
           "score_numeric", "score_python_tests", "score_json_object",
           "score_controlled_summary", "score_task", "gold_answer",
           "module_sha256"]

#: The trial's four content kinds (frozen names; never renamed in a v1 suite).
KINDS = ("numeric", "python_tests", "json_object", "controlled_summary")

NATURAL_SOURCES = ("eos", "natural", "stop_token")
ARTIFICIAL_SOURCES = ("stop_string", "length", "cancellation", "cap", "max_tokens")

#: Scoring reasons that mark a row *invalid* (never a model miss): the
#: answer cannot be credited at all. Wrong-but-runnable answers are valid
#: failures, so ``assertion_failed`` is NOT in this set.
INVALID_REASONS = ("empty", "no_termination_evidence",
                   "missing_termination_source",
                   "terminated_by_length", "terminated_by_stop_string",
                   "terminated_by_cancellation", "terminated_by_cap",
                   "terminated_by_max_tokens",
                   "final_answer_count_not_one", "answer_not_final_line",
                   "final_answer_not_numeric", "invalid_json",
                   "no_final_answer_line",
                   "grammar_mismatch", "negation_present",
                   "record_missing", "sandbox_unavailable")


def canonical_hash(suite: dict) -> str:
    """Content hash of a suite doc, excluding its own ``content_sha256``."""
    payload = {k: v for k, v in suite.items() if k != "content_sha256"}
    return provenance.sha256_text(provenance.canonical_json(payload))


def verify_suite(suite: dict) -> None:
    """Fail closed unless the suite's recorded content hash matches its bytes."""
    if not suite.get("suite_id"):
        raise ValueError("suite: missing suite_id")
    recorded = suite.get("content_sha256")
    if not recorded:
        raise ValueError("suite: missing content_sha256 (unfrozen suite)")
    if recorded != canonical_hash(suite):
        raise ValueError("suite content hash mismatch: the suite was modified")
    if not isinstance(suite.get("seed"), int):
        raise ValueError("suite: missing integer seed (pair seeds derive from it)")
    for task in suite.get("tasks") or []:
        if task.get("kind") not in KINDS:
            raise ValueError(f"suite task {task.get('id')!r}: unknown kind "
                              f"{task.get('kind')!r}")


def schedule_sha256(tasks) -> str:
    """Content hash of the frozen schedule: (id, kind, prompt hash) in order."""
    rows = [{"id": t["id"], "kind": t["kind"],
             "prompt_sha256": provenance.sha256_text(t["prompt"])}
            for t in tasks]
    return provenance.sha256_text(provenance.canonical_json(rows))


def module_sha256() -> str:
    """This scorer module's own bytes, bound into receipts like the study's
    ``scorer`` field."""
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# termination provenance
# ---------------------------------------------------------------------------

def termination_provenance(choice: dict, stop_param_sent: bool = False):
    """Map a served choice to ``(finish_reason, finish_source)``.

    ``stop_reason_present`` distinguishes EOS (null/empty) from a matched
    stop string for a ``stop`` finish. Missing or unrecognizable evidence
    stays ``None`` (unattributable) and fails closed downstream.
    """
    finish_reason = choice.get("finish_reason")
    if "stop_reason" not in choice:
        return finish_reason, None
    stop_reason = choice.get("stop_reason")
    if finish_reason == "stop":
        if isinstance(stop_reason, str) and stop_reason.strip():
            return finish_reason, "stop_string"
        if isinstance(stop_reason, int):
            # a token id ended the sequence; none were configured
            return finish_reason, "eos" if not stop_param_sent else None
        if stop_reason is None or stop_reason == "":
            return finish_reason, "eos" if not stop_param_sent else None
        return finish_reason, None
    if finish_reason == "length":
        return finish_reason, "length"
    return finish_reason, None


def classify(answer, finish_reason, finish_source=None):
    """Return ``(complete, reason)``. A natural completion is the only
    completion that earns scoring credit; every artificial stop zeroes."""
    if answer is None or not str(answer).strip():
        return False, "empty"
    if finish_reason is None:
        return False, "no_termination_evidence"
    if finish_source is None:
        return False, "missing_termination_source"
    if finish_source in ARTIFICIAL_SOURCES:
        return False, f"terminated_by_{finish_source}"
    if finish_source not in NATURAL_SOURCES:
        return False, f"unknown_termination_source_{finish_source}"
    if finish_reason != "stop":
        return False, f"terminated_by_{finish_reason}"
    return True, "complete"


# ---------------------------------------------------------------------------
# final-channel extraction (registered protocol v2)
# ---------------------------------------------------------------------------
# The served parser is `vllm/parser/glm47_moe.py` in the frozen artifact:
# THINK_START "think", THINK_END "think-close", and GLM turn boundaries. The prompt renders the assistant turn with an
# open think channel, so a completion can carry reasoning followed by a close delimiter and the answer. The final
# channel is the text after the LAST close delimiter. No delimiter is unattributable, never guessed; fences are not
# stripped by the general path; truncated responses are never rescued.
EXTRACTION_VERSION = "final-channel-v1"
_THINK_END = "<" + "/think" + ">"
_TURN_BOUNDARIES = ("<|system|>", "<|user|>", "<|assistant|>", "<|observation|>")
_MALFORMED_CLOSE = re.compile(r"<\s*/\s*think[^>]*>", re.I)


def final_channel(text):
    """Return ``(status, final_content)`` under the registered extraction rules."""
    if text is None:
        return "empty", ""
    body = str(text)
    for boundary in _TURN_BOUNDARIES:
        if boundary in body:
            body = body.rsplit(boundary, 1)[-1]
    residue = body.replace(_THINK_END, "")
    if _MALFORMED_CLOSE.search(residue):
        return "malformed_delimiter", ""
    if _THINK_END not in body:
        if body.strip():
            return "no_close_delimiter", ""
        return "empty", ""
    _, final = body.rsplit(_THINK_END, 1)
    if not final.strip():
        return "empty_final_channel", ""
    return "ok", final


_FENCE = re.compile(r"^```(?:python|py)?\s*\n(?P<body>.*?)\n```\s*$", re.S)


def fenced_python(text):
    """Exactly one fenced Python block and nothing else, under the v2 code contract."""
    match = _FENCE.match((text or "").strip())
    if match is None:
        if "```" in (text or ""):
            return None, "ambiguous_or_malformed_fence"
        return None, "no_fenced_block"
    return match.group("body"), "fenced_body"


# ---------------------------------------------------------------------------
# per-kind scorers — each returns (passed, reason)
# ---------------------------------------------------------------------------

_ANSWER_RE = re.compile(r"^ANSWER:\s*(-?\d+(?:\.\d+)?)\s*$", re.M)


def score_numeric(task: dict, answer: str) -> tuple[bool, str]:
    """The final ``ANSWER: <number>`` line only; full match against the gold."""
    lines = [line for line in (answer or "").strip().splitlines() if line.strip()]
    if not lines:
        return False, "empty"
    matches = _ANSWER_RE.findall(answer)
    if len(matches) != 1:
        return False, "final_answer_count_not_one"
    last_line = lines[-1].strip()
    if not _ANSWER_RE.fullmatch(last_line):
        return False, "answer_not_final_line"
    text = matches[0].replace(",", "")
    if not re.fullmatch(r"-?\d+(?:\.\d+)?", text):
        return False, "final_answer_not_numeric"
    value = float(text)
    gold = float(str(task["check"]["gold"]).replace(",", ""))
    ok = abs(value - gold) < 1e-9
    return ok, "numeric_match" if ok else "wrong_number"


def _python_program(task: dict, answer: str) -> str:
    """Assemble the executable program: stored source_prefix (the model-facing
    instruction never enters the source) + candidate body + test block."""

    text = answer or ""
    if "```" in text:  # a fenced reply is still code; take the block
        text = qe.extract_code(text)
    body = qe.truncate_at_stops(text, qe.HUMANEVAL_STOP)
    check = task["check"]
    prefix = task.get("source_prefix") or ""
    return f"{prefix}\n{body}\n\n{check['test']}\ncheck({check['entry']})\n"


def score_python_tests(task: dict, answer: str) -> tuple[bool, str]:
    """Run the assembled program in the sandbox; distinctions stay distinct."""

    check = task["check"]
    if not (check.get("test") or "").strip():
        return False, "execution_failed:fixture has no tests"
    try:
        result = qe.execute_program(_python_program(task, answer),
                                    float(check.get("timeout_s", 3.0)))
    except RuntimeError as exc:  # no sandbox on this host: fail closed, distinct
        return False, f"sandbox_unavailable:{str(exc)[:120]}"
    if result == "passed":
        return True, "tests_pass"
    if result == "timed out":
        return False, "timed_out"
    if isinstance(result, str) and result.startswith("failed:"):
        detail = result[len("failed:"):].strip()
        head = detail.split(":", 1)[0].strip() if ":" in detail else detail
        if "AssertionError" in head:
            return False, f"assertion_failed:{detail[:120]}"
        return False, f"execution_failed:{detail[:120]}"
    return False, f"execution_failed:{str(result)[:120]}"


def _no_duplicate_keys(pairs):
    seen = {}
    for key, value in pairs:
        if key in seen:
            raise ValueError(f"duplicate_key:{key}")
        seen[key] = value
    return seen


def _reject_constant(value):
    raise ValueError(f"nonstandard_constant:{value}")


def score_json_object(task: dict, answer: str) -> tuple[bool, str]:
    """Exactly one JSON object: duplicate keys and NaN/Infinity rejected,
    exact key set and values."""
    text = (answer or "").strip()
    try:
        value = json.loads(text, object_pairs_hook=_no_duplicate_keys,
                           parse_constant=_reject_constant)
    except (json.JSONDecodeError, ValueError) as exc:
        return False, f"invalid_json:{str(exc)[:60]}"
    if not isinstance(value, dict):
        return False, "not_object"
    gold = task["check"]["gold"]
    if set(value) != set(gold):
        return False, "key_mismatch"
    for key, expected in gold.items():
        actual = value[key]
        if type(actual) is not type(expected):
            return False, f"type_mismatch:{key}"
        if actual != expected:
            return False, f"value_mismatch:{key}"
    return True, "json_match"


_SUMMARY_RE = re.compile(
    r"^\s*(?P<subject>[A-Za-z ]+?)\s+opens\s+at\s+(?P<open>\d{1,2}:\d{2})\s*,\s*"
    r"closes\s+at\s+(?P<close>\d{1,2}:\d{2})\s*,\s*is\s+located\s+on\s+(?P<location>[A-Za-z ]+?)\s*,\s*"
    r"and\s+employs\s+(?P<staff>\d{1,3})\s+people\s*\.?\s*$", re.I)

_NEGATIONS = ("not ", "n't", "never", "no ", "none", "without", "fails to", "cannot")


def score_controlled_summary(task: dict, answer: str) -> tuple[bool, str]:
    """Controlled-summary grammar: negation rejected, roles bound, word bound."""
    text = (answer or "")
    lowered = text.lower()
    if any(marker in lowered for marker in _NEGATIONS):
        return False, "negation_present"
    if len(text.split()) > task["check"]["max_words"]:
        return False, "too_long"
    match = _SUMMARY_RE.match(text.strip())
    if not match:
        return False, "grammar_mismatch"
    facts = task["check"]["facts"]
    bound = {"subject": match.group("subject").strip().lower(),
             "open": match.group("open"), "close": match.group("close"),
             "location": match.group("location").strip().lower(),
             "staff": match.group("staff")}
    for role, expected in facts.items():
        if bound[role] != str(expected).lower():
            return False, f"role_mismatch:{role}"
    return True, "facts_bound"


_SCORERS = {"numeric": score_numeric, "python_tests": score_python_tests,
            "json_object": score_json_object,
            "controlled_summary": score_controlled_summary}


def score_task(task: dict, answer, finish_reason, finish_source=None, *,
               extraction: bool = False) -> dict:
    """Score one pair row. The denominator is never touched by scoring: an
    incomplete or malformed answer is a recorded zero (invalid), never a
    dropped row."""
    complete, reason = classify(answer, finish_reason, finish_source)
    if not complete:
        return {"task_id": task["id"], "kind": task["kind"], "success": False,
                "complete": False, "parse_ok": False, "invalid": True,
                "reason": reason}
    final = answer
    if extraction:
        status, final = final_channel(answer)
        if status != "ok":
            return {"task_id": task["id"], "kind": task["kind"], "success": False,
                    "complete": False, "parse_ok": False, "invalid": True,
                    "reason": f"extraction_{status}", "extraction": EXTRACTION_VERSION}
    point_task = task
    point = final if extraction else answer
    if extraction and task["kind"] == "python_tests":
        body, why_fence = fenced_python(final)
        if body is None:
            return {"task_id": task["id"], "kind": task["kind"], "success": False,
                    "complete": True, "parse_ok": False, "invalid": True,
                    "reason": why_fence, "extraction": EXTRACTION_VERSION}
        # the v2 code contract asks for ONE complete fenced function, so the
        # block is the whole solution and the fixture prefix is not re-added
        point_task = dict(task)
        point_task["source_prefix"] = ""
        point = body
    passed, why = _SCORERS[task["kind"]](point_task, point)
    invalid = (why in INVALID_REASONS
               or any(why.startswith(p) for p in
                      ("invalid_json", "sandbox_unavailable")))
    return {"task_id": task["id"], "kind": task["kind"], "success": bool(passed),
            "complete": True, "parse_ok": not invalid,
            "invalid": bool(invalid), "reason": why}


def gold_answer(task: dict) -> str:
    """A correct-by-construction answer for one task, where the kind defines
    one (used by schema validation and the stub, never to score a model)."""
    kind, check = task["kind"], task["check"]
    if kind == "numeric":
        return f"ANSWER: {check['gold']}"
    if kind == "json_object":
        return json.dumps(check["gold"])
    if kind == "controlled_summary":
        f = check["facts"]
        return (f"{f['subject'][0].upper()}{f['subject'][1:]} opens at "
                f"{f['open']}, closes at {f['close']}, is located on "
                f"{f['location']}, and employs {f['staff']} people.")
    if kind == "python_tests":
        if "canonical_body" in check:
            return check["canonical_body"]
        return 'raise NotImplementedError("deliberately wrong for schema validation")'
    raise ValueError(f"unknown kind {kind!r}")
