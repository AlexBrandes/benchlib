"""benchlib.workloads.compaction — ~47k re-prefill on a stale prefix.

Shape (design doc §5; observed 2.4% traffic share at ~47000 prompt
tokens): a context compaction re-sends a large prompt whose leading
section is still in the prefix cache while the tail (or the middle) is
stale — the request re-prefills only the uncached remainder. Modeled as
a *partial* cache-state cell:

1. seed one cache-establishing request carrying a deterministic PREFIX
   (first ``prefix_fraction`` of the measured prompt, snapped to a space,
   so the measured prompt literally starts with the seeded bytes);
2. send the full prompt — the engine should report
   ``0 < cached_tokens < prompt_tokens`` (protocol partial invariant,
   fail-closed);
3. the cell records ``re_prefill_tokens = prompt_tokens - cached_tokens``
   plus the seed receipt; the class's primary metric is
   ``cached_prefill_tps`` (whole prompt over TTFT).

No cache clear between seed and measure (clearing would destroy the very
partial state under test); eviction of the seed shows up as a partial-
gate violation and is recorded, never hidden.

API: ``WORKLOAD``, ``Options``, ``run(workload, target, store, args) -> Run``.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

from benchlib.core import fixtures as fixtures_mod
from benchlib.core import protocol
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

WORKLOAD = protocol.COMPACTION

__all__ = ["WORKLOAD", "Options", "run"]


@dataclass
class Options(OptionsBase):
    """Run knobs. prefix_fraction: share of the measured prompt that is
    still cached (seeded) — the compaction rewrites the rest."""
    arms: list | None = None
    contexts: list | None = None
    tier: str = "docqa"
    output_target: int = 512
    prefix_fraction: float | None = None


def _prefix_of(prompt: str, fraction: float) -> str:
    """Deterministic space-snapped prefix (never mid-word)."""
    cut = max(1, int(len(prompt) * fraction))
    sp = prompt.rfind(" ", 0, cut)
    return prompt[:sp] if sp > 0 else prompt[:cut]


def run(workload, target, store, args) -> Run:
    """Run the compaction re-prefill cells; returns the finalized Run."""
    cls = resolve_class(workload)
    arms = [str(a) for a in (opt(args, "arms", "arm") or ["base"])]
    prof = resolve_profile(args, cls)
    buckets = prof.buckets
    tier = opt(args, "tier", default="docqa")
    purpose = run_purpose(args)
    # default reps stay the class minimum for every purpose, screen included
    reps = int(opt(args, "reps", default=cls.min_reps_per_arm))
    seed = int(opt(args, "seed", default=20260923))
    temp = float(opt(args, "temperature", default=0.0))
    out_target = prof.output_target
    fraction = float(opt(args, "prefix_fraction", default=0.75))
    if not 0.0 < fraction < 1.0:
        raise ValueError("prefix_fraction must be in (0, 1)")
    corpus_id = opt(args, "corpus_id", default="default")

    corpus = load_fixtures(corpus_id, store)
    fx_by_bucket = {b: select_fixture(corpus, b, tier) for b in buckets}

    plans = []
    for p in plan_workload(cls, arms, ["partial"], buckets, reps, seed,
                           purpose=purpose):
        plans.append(dataclasses.replace(
            p, fixture_id=fx_by_bucket[p.context_bucket].fixture_id))

    run_obj = make_run(
        cls, target, args, arms=arms, cache_states=["partial"],
        context_buckets=buckets, concurrency=1, temperature=temp, seed=seed,
        corpus_id=corpus_id,
        fixtures_used=list({f.fixture_id: f
                            for f in fx_by_bucket.values()}.values()),
        output_target=out_target, purpose=purpose)
    if dry_run_plan(cls, run_obj, args, prof=prof, plans=plans, arms=arms,
                    reps=reps, seed=seed, corpus_id=corpus_id,
                    prefix_fraction=fraction):
        return run_obj
    begin_run(cls, run_obj, args, arms=arms, plans=plans, reps=reps, seed=seed)

    cells, samples = [], []
    for plan in plans:
        fixture = fx_by_bucket[plan.context_bucket]
        tokens = bucket_tokens(plan.context_bucket)
        salt = f"{run_obj.run_id}:{plan.cell_id}"
        prompt = fixtures_mod.exact_prompt(
            fixture, tokens, fixture.tokenizer_class, salt=salt)
        prefix = _prefix_of(prompt, fraction)
        seed_cell = {
            "run_id": run_obj.run_id, "cell_id": plan.cell_id,
            "arm": plan.arm, "cache_state": "partial",
            "context_bucket": plan.context_bucket, "bucket_tokens": tokens,
            "output_target": out_target, "concurrency": 1,
            "rep_index": plan.rep_index, "is_warmup": plan.is_warmup,
            "order_seed": plan.order_seed, "fixture_id": plan.fixture_id,
            "prompt": prefix, "temperature": temp, "seed": plan.order_seed,
            "salt": salt, "kind": "seed",
        }
        spec = ExecSpec(
            plan=plan, prompts=[prompt], cache_state="partial", streams=1,
            salts=[salt],
            slack=int(getattr(target, "cache_state_slack", 0) or 0),
            temperature=temp, output_target=out_target,
            extra={"phase": "re-prefill",
                   "prefix_fraction": fraction,
                   "prefix_tokens_est": fixtures_mod.estimate_tokens(
                       prefix, fixture.tokenizer_class)})
        cell, ss = run_exec(run_obj, cls, target, args, spec,
                            seed_cell=seed_cell)
        s = ss[0]
        if s.prompt_tokens is not None and s.cached_tokens is not None:
            cell.cell_json["re_prefill_tokens"] = (
                int(s.prompt_tokens) - int(s.cached_tokens))
        cells.append(cell)
        samples.extend(ss)

    finish_run(store, run_obj, cells, samples, receipt_extras={
        "workload": cls.id,
        "re_prefill_tokens_target": cls.slos.get("re_prefill_tokens_target"),
        "prefix_fraction": fraction,
        "context_buckets": buckets,
    })
    return run_obj
