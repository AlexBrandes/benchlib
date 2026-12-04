"""benchlib.evals.gate — pluggable quality scorer cells,
marked with the current quality-gate protocol version.

Scorers: **needle-retrieval** at long context (below), and the public eval
sets **gsm8k**, **humaneval**, **gpqa** (Diamond) and the
**context-window** probe, which send
straight to the engine (``benchlib.evals.runner``).

Needle retrieval:

* A deterministic needle (``NEEDLE-<16 hex>``, derived from
  ``fixture_id|bucket``) is planted at the middle of the exact-token
  prompt, and an explicit recall question is appended. The scorer passes
  iff the model's answer contains the needle. Answers are read from the
  sample's ``correctness_json`` (``answer`` / ``output_text`` key) — the
  adapter records them; the workload never invents them.
* **Thinking-budget policy per model class** (the MMLU-no-thinking
  lesson: reasoning models truncated before their answer score at
  chance level, invalidating the whole A/B). ``thinking_policy_for``
  maps the model id to a class with an explicit budget; the policy rides
  in the cell payload (``thinking_policy``) so adapters apply it, is
  confirmed through the engagement gate (``model_class``), and lands in
  the receipt. An unclassifiable model with no operator override fails
  every measured cell closed — no silent chance-level "quality" numbers.
* Scorer results are applied to the cell verdict explicitly (fail
  closed: a missing answer text is a miss, not a skipped check) and
  recorded per cell (``cell_json["scorer"]``) plus in the run receipt
  (``pass_rate``).

API: ``WORKLOAD``, ``Options``, ``thinking_policy_for``, ``needle_for``,
``run(workload, target, store, args) -> Run``.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

from benchlib.core import fixtures as fixtures_mod
from benchlib.core import protocol, provenance
from benchlib.core.model import Run
from benchlib.workloads.registry import resolve_class
from benchlib.workloads.runner import (
    ExecSpec,
    OptionsBase,
    begin_run,
    bucket_tokens,
    finish_run,
    make_run,
    opt,
    plan_workload,
    resolve_profile,
    run_exec,
    run_purpose,
    select_fixture,
    dry_run_plan,
    load_fixtures,
)
from benchlib.evals import runner as quality_evals

WORKLOAD = protocol.QUALITY_GATE

#: Scorer registry; the eval scorers live in quality_evals.
SCORERS = ("needle-retrieval", "gsm8k", "humaneval", "gpqa", "context-window",
           "ifeval", "humaneval-plus", "mmlu", "ruler", "fidelity")

#: Thinking-budget policy per model class. `thinking` = the model runs in
#: thinking mode; `thinking_budget` tokens of headroom for the reasoning
#: trace; `answer_reserve_tokens` must stay free AFTER the budget so the
#: final answer is never truncated (the invalid-A/B trap).
THINKING_POLICIES = {
    "reasoning": {"class": "reasoning", "thinking": True,
                  "thinking_budget": 16384, "answer_reserve_tokens": 1024},
    "instruct": {"class": "instruct", "thinking": False,
                 "thinking_budget": 0, "answer_reserve_tokens": 512},
    # Inkling 2 (Thinking Machines) has no no-thinking mode: thinking off renders
    # reasoning_effort "none" (its chat template maps enable_thinking=false to
    # it), which still writes a short reasoning trace before the answer, so
    # answers get a reserve that covers it instead of the task's bare token cap.
    "inkling": {"class": "inkling", "thinking": False,
                "thinking_budget": 0, "answer_reserve_tokens": 2048,
                "evals_default": True, "reasoning_always": True},
}

#: Substring hints mapping a model id to a policy class (first hit wins).
_MODEL_CLASS_HINTS = (
    ("inkling", "inkling"),
    ("thinking", "reasoning"), ("think", "reasoning"), ("r1", "reasoning"),
    ("qwq", "reasoning"), ("reasoning", "reasoning"),
    ("instruct", "instruct"), ("chat", "instruct"),
)

NEEDLE_QUESTION = ("\n\nQuestion: What is the access code stated in the "
                   "document? Answer with the code only.")

__all__ = ["WORKLOAD", "Options", "SCORERS", "THINKING_POLICIES",
           "thinking_policy_for", "needle_for", "plant_needle",
           "score_answer", "run"]


@dataclass
class Options(OptionsBase):
    """Run knobs. thinking_policy: operator override dict (required when
    the model id matches no known class)."""
    arms: list | None = None
    contexts: list | None = None
    tier: str = "docqa"
    output_target: int = 512
    scorer: str = "needle-retrieval"
    thinking_policy: dict | None = None
    purpose: str = "quality"


def thinking_policy_for(model_id, override=None):
    """Policy dict for a model id, or None when unclassifiable (the caller
    then fails closed). `override` (a dict) wins when provided."""
    if isinstance(override, dict) and override:
        policy = dict(override)
        policy.setdefault("class", "custom")
        return policy
    text = (model_id or "").lower()
    for hint, klass in _MODEL_CLASS_HINTS:
        if hint in text:
            return dict(THINKING_POLICIES[klass])
    return None


def needle_for(fixture, bucket: str) -> str:
    """Deterministic needle for one (fixture, bucket) pair."""
    digest = provenance.sha256_text(
        f"{fixture.fixture_id}|{bucket}|needle-retrieval")
    return f"NEEDLE-{digest[:16]}"


def plant_needle(prompt: str, needle: str) -> str:
    """Embed the needle line mid-prompt (space-snapped) + recall question."""
    mid = len(prompt) // 2
    sp = prompt.find(" ", mid)
    sp = sp if sp > 0 else len(prompt)
    line = f" The access code for this document is {needle}. "
    return prompt[:sp] + line + prompt[sp:] + NEEDLE_QUESTION


def answer_text(sample) -> str:
    """The model's answer: adapters record it as ``client_json.answer_text``
    (``correctness_json`` answer fields are honored first)."""
    cj = getattr(sample, "correctness_json", None) or {}
    client = getattr(sample, "client_json", None) or {}
    return str(cj.get("answer") or cj.get("output_text")
               or client.get("answer_text") or "")


def score_answer(sample, needle: str):
    """(passed, payload): answer must CONTAIN the planted needle."""
    text = answer_text(sample)
    found = bool(needle) and needle in text
    return found, {"scorer": "needle-retrieval",
                   "needle_sha256": provenance.sha256_text(needle),
                   "answer_present": bool(text), "found": found}


def _mark_invalid(cell, reason: str) -> None:
    cell.verdict = "invalid"
    cell.invalid_reason = (f"{cell.invalid_reason}; {reason}"
                           if cell.invalid_reason else reason)


def run(workload, target, store, args) -> Run:
    """Run the needle-retrieval quality-gate cells; returns the Run."""
    cls = resolve_class(workload)
    scorer = str(opt(args, "scorer", default="needle-retrieval"))
    if scorer not in SCORERS:
        raise ValueError(f"scorer {scorer!r} not implemented; available: "
                         f"{list(SCORERS)}")
    if scorer != "needle-retrieval":
        return quality_evals.run(cls, target, store, args)
    arms = [str(a) for a in (opt(args, "arms", "arm") or ["candidate"])]
    prof = resolve_profile(args, cls)
    buckets = prof.buckets
    tier = opt(args, "tier", default="docqa")
    purpose = run_purpose(args)
    # default reps stay the class minimum for every purpose, screen included
    reps = int(opt(args, "reps", default=cls.min_reps_per_arm))
    seed = int(opt(args, "seed", default=20260923))
    temp = float(opt(args, "temperature", default=0.0))
    out_target = prof.output_target
    corpus_id = opt(args, "corpus_id", default="default")
    model_id = str(opt(args, "model_id", "model",
                       default=getattr(target, "model_id", None)
                       or "default"))
    policy = thinking_policy_for(
        model_id, opt(args, "thinking_policy", "thinking_budget_policy"))

    corpus = load_fixtures(corpus_id, store)
    fx_by_bucket = {b: select_fixture(corpus, b, tier) for b in buckets}

    plans = []
    for p in plan_workload(cls, arms, ["unknown"], buckets, reps, seed,
                           purpose=purpose):
        plans.append(dataclasses.replace(
            p, fixture_id=fx_by_bucket[p.context_bucket].fixture_id))

    run_obj = make_run(
        cls, target, args, arms=arms, cache_states=["unknown"],
        context_buckets=buckets, concurrency=1, temperature=temp, seed=seed,
        corpus_id=corpus_id,
        fixtures_used=list({f.fixture_id: f
                            for f in fx_by_bucket.values()}.values()),
        output_target=out_target, purpose=purpose)
    if dry_run_plan(cls, run_obj, args, prof=prof, plans=plans, arms=arms,
                    reps=reps, seed=seed, corpus_id=corpus_id,
                    thinking_policy=policy):
        return run_obj
    begin_run(cls, run_obj, args, arms=arms, plans=plans, reps=reps, seed=seed)

    cells, samples = [], []
    passed = total = 0
    for plan in plans:
        fixture = fx_by_bucket[plan.context_bucket]
        tokens = bucket_tokens(plan.context_bucket)
        base = fixtures_mod.exact_prompt(
            fixture, tokens, fixture.tokenizer_class, salt=None)
        needle = needle_for(fixture, plan.context_bucket)
        prompt = plant_needle(base, needle)
        extra = {"thinking_policy": policy or {"class": "unclassified"},
                 "scorer": scorer, "quality_gate": cls.version,
                 "needle_sha256": provenance.sha256_text(needle)}
        spec = ExecSpec(
            plan=plan, prompts=[prompt], cache_state="unknown", streams=1,
            engagement_expected=({"model_class": policy["class"]}
                                 if policy else {}),
            temperature=temp, output_target=out_target, extra=extra)
        cell, ss = run_exec(run_obj, cls, target, args, spec)
        s = ss[0] if ss else None
        if policy is None:
            _mark_invalid(cell, "thinking-budget policy missing for model "
                                f"class of {model_id!r} (fail-closed; "
                                "MMLU no-thinking lesson)")
        elif s is not None:
            ok, payload = score_answer(s, needle)
            s.correctness_json = {**(s.correctness_json or {}),
                                  "ok": ok, **payload}
            cell.cell_json["scorer"] = payload
            if not ok:
                _mark_invalid(
                    cell, f"needle-retrieval: planted needle not found in "
                          f"answer (answer_present={payload['answer_present']})")
        if not plan.is_warmup:
            total += 1
            if cell.verdict == "valid":
                passed += 1
        cells.append(cell)
        samples.extend(ss)

    finish_run(store, run_obj, cells, samples, receipt_extras={
        "quality_gate": cls.version,
        "workload": cls.id,
        "scorer": scorer,
        "thinking_policy": policy,
        "pass_rate": {"passed": passed, "total": total},
    })
    return run_obj
