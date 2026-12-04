"""benchlib.workloads.concurrency — concurrency×context grid with
staged escalation (class version 3; ds4 session-concurrency shape).

Grid: every (concurrency C, context bucket, arm, rep) is one cell; the C
streams of a cell are dispatched together (``run_exec`` thread pool) with
per-stream nonce salts so the cold cache-boundary gate (``cached == 0``)
stays meaningful under concurrency. Cache state is cold for every cell;
the cache is cleared before each dispatched cell (audited receipt).

Staged escalation (methodology §3 stop rules, enforced mechanically now):
the full grid is declared up front (manifest-bound plans), but dispatch is
staged per bucket — each new lane dispatches as a PROBE (1 rep per arm, no
warmup cells at all: the probe rep primes the engine at that lane), and the
lane's remaining reps dispatch only when the lane becomes the greatest
passing level. Probing a bucket's ladder stops at the first declared stop:
saturation (aggregate gain below ``saturation_agg_gain_pct_max`` AND tail
worsening at or above ``saturation_tail_worse_pct_min``) or the lane being
unable to run at all (memory-priced/unpriced skip ⇒
``memory-priced-grid-exhausted``). Every planned-but-never-dispatched cell
is recorded not-run with an escalation receipt (never silently dropped, never
averaged). The receipt reports each bucket's stopping level, greatest passing
level, and raw evidence.

Aggregate vs per-stream (contract: ``timing.aggregate_output_tps`` over
the union wall window): after each dispatched cell, ``aggregate_streams``
writes ``cell_json["aggregate"]`` = streams, output_tokens_total,
union_wall_ms, aggregate_output_tps, per_stream_decode_tps. Per-stream rates
never merge prefill into the decode denominator (core rule).

Memory-priced skip BEFORE dispatch (ds4 8 GiB reserve pattern): pricing
is active when ``memory_budget_gb`` is supplied; then every cell's
footprint estimate (``gb_per_stream_1k_tokens`` × tokens/1024 +
``gb_per_stream_base``, times streams) is priced against
min(budget, free - reserve). Skipped cells are recorded via
``skipped_cell`` (verdict "not-run" + pricing receipt in cell_json),
never silently dropped. An unpriced cell under active pricing fails
closed to skip. With no budget supplied pricing is disabled (cells run;
this is a baseline grid, not a memory probe).

API: ``WORKLOAD``, ``Options``, ``run(workload, target, store, args) -> Run``.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

from benchlib.core import fixtures as fixtures_mod
from benchlib.core import protocol
from benchlib.core import stats as stats_mod
from benchlib.core.model import Run
from benchlib.workloads.registry import resolve_class
from benchlib.workloads.runner import (
    ExecSpec,
    OptionsBase,
    aggregate_streams,
    begin_run,
    bucket_tokens,
    finish_run,
    make_run,
    memory_pricing,
    opt,
    plan_workload,
    resolve_profile,
    run_exec,
    run_purpose,
    select_fixture,
    skipped_cell,
    dry_run_plan,
    load_fixtures,
)

#: The C ladder when the run names none.
DEFAULT_LADDER = [1, 4]

WORKLOAD = protocol.CONCURRENCY

__all__ = ["WORKLOAD", "Options", "run"]


@dataclass
class Options(OptionsBase):
    """Run knobs (argparse.Namespace with the same attribute names works).

    arms: config labels to interleave (>=2 activates the class pairing).
    concurrency: the C ladder of the grid.
    memory_budget_gb: activates memory pricing; memory_free_gb is the
    observed free memory (else the target's ``memory_free_gb()`` hook).
    """
    arms: list | None = None
    contexts: list | None = None
    concurrency: list | None = None
    tier: str = "docqa"
    output_target: int = 512
    memory_budget_gb: float | None = None
    memory_free_gb: float | None = None
    gb_per_stream_1k_tokens: float | None = None
    gb_per_stream_base: float | None = None
    reserve_gb: float | None = None


def _estimate(args, plan, lanes):
    """Footprint estimate for one cell, or None when pricing can't price it
    (then an active budget fails the cell closed to skip)."""
    rate = opt(args, "gb_per_stream_1k_tokens", "gb_per_1k_tokens")
    base = opt(args, "gb_per_stream_base", default=0.0)
    if rate is None:
        return None
    tokens = bucket_tokens(plan.context_bucket)
    return float(lanes) * (float(base or 0.0)
                           + float(rate) * tokens / 1024.0)


def _pct_gain(new, old) -> float | None:
    """Percentage change of ``new`` over ``old`` (positive = higher)."""
    if new is None or old is None or not float(old):
        return None
    return (float(new) - float(old)) / float(old) * 100.0


def _pct_worse(new, old) -> float | None:
    """Percentage degradation of ``new`` vs ``old`` (positive = worse;
    both are higher-is-better rates)."""
    if new is None or old is None or not float(old):
        return None
    return (float(old) - float(new)) / float(old) * 100.0


def _lane_view(samples) -> dict:
    """Aggregate + tail view over every sample of one (bucket, lane) group:
    union-wall aggregate across the group's cells plus the p95 of per-stream
    decode rates (the escalation tail metric; higher is better)."""
    view = aggregate_streams(samples)
    rates = [getattr(s, "decode_tps", None) for s in samples]
    rates = [float(r) for r in rates if r is not None]
    view["tail_p95_decode_tps"] = stats_mod.p95(rates) if rates else None
    return view


def _dispatch(run_obj, cls, target, args, group, fx_by_bucket, out_target,
              temp, budget, free, reserve) -> tuple[list, list]:
    """Dispatch one plan group (already lane-bound, schedule order).

    Returns (cells, samples). Memory pricing applies per plan; skipped
    plans become ``skipped_cell`` rows (verdict not-run, audited receipt).
    """
    out_cells, out_samples = [], []
    for plan in group:
        lanes = int(plan.concurrency)
        pricing = None
        if budget is not None:
            skip, pricing = memory_pricing(
                _estimate(args, plan, lanes), budget, free, reserve)
            if skip:
                out_cells.append(skipped_cell(
                    plan, cache_state="cold",
                    reason="memory-priced skip before dispatch",
                    receipts={"memory": pricing},
                    extra={"grid_concurrency": lanes}))
                continue
        fixture = fx_by_bucket[plan.context_bucket]
        tokens = bucket_tokens(plan.context_bucket)
        salts = [f"{run_obj.run_id}:{plan.cell_id}:s{i}" for i in range(lanes)]
        prompts = [fixtures_mod.exact_prompt(
            fixture, tokens, fixture.tokenizer_class, salt=s) for s in salts]
        extra = {"grid_concurrency": lanes}
        if pricing is not None:
            extra["memory_pricing"] = pricing
        spec = ExecSpec(
            plan=plan, prompts=prompts, cache_state="cold", streams=lanes,
            salts=salts,
            slack=int(getattr(target, "cache_state_slack", 0) or 0),
            temperature=temp, output_target=out_target, extra=extra)
        cell, ss = run_exec(run_obj, cls, target, args, spec,
                            clear_first=True)
        cell.cell_json["aggregate"] = aggregate_streams(ss)
        out_cells.append(cell)
        out_samples.extend(ss)
    return out_cells, out_samples


def _record_undispatched(rest, groups, bucket, lanes, ladder, evidence,
                         cells) -> None:
    """Record every planned-but-never-dispatched cell of this bucket as
    not-run with the escalation stop receipt (append-only honesty; such
    cells are never averaged into results)."""
    todo = list(rest)
    for higher in ladder:
        if higher > lanes:
            todo.extend(groups[(bucket, higher)])
    for plan in todo:
        cells.append(skipped_cell(
            plan, cache_state="cold",
            reason=f"not dispatched: escalation stopped at c{lanes} "
                   f"({evidence['rule']})",
            receipts={"escalation": evidence},
            extra={"grid_concurrency": int(plan.concurrency)}))


def run(workload, target, store, args) -> Run:
    """Execute the concurrency×context grid with staged escalation;
    returns the finalized Run."""
    cls = resolve_class(workload)
    arms = [str(a) for a in (opt(args, "arms", "arm") or ["base"])]
    ladder = sorted(int(c) for c in (
        opt(args, "concurrency", "concurrency_ladder") or DEFAULT_LADDER))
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
    reserve = float(opt(args, "reserve_gb",
                        default=cls.slos.get("memory_reserve_gb", 0.0)))
    budget = opt(args, "memory_budget_gb", "memory_budget")
    free = opt(args, "memory_free_gb", "free_gb")
    if free is None:
        hook = getattr(target, "memory_free_gb", None)
        if callable(hook):
            free = hook()
    gain_max = float(cls.slos.get("saturation_agg_gain_pct_max", 5.0))
    worse_min = float(cls.slos.get("saturation_tail_worse_pct_min", 10.0))

    corpus = load_fixtures(corpus_id, store)
    fx_by_bucket = {b: select_fixture(corpus, b, tier) for b in buckets}

    # Grid plan (manifest-bound): every (lane, bucket, arm, rep) cell is
    # declared up front; dispatch below is staged — probe first, complete
    # on pass, record never-dispatched cells as not-run with receipts.
    plans = []
    for lanes in ladder:
        for p in plan_workload(cls, arms, ["cold"], buckets, reps, seed,
                               purpose=purpose):
            plans.append(dataclasses.replace(
                p, concurrency=lanes, cell_id=f"c{lanes}.{p.cell_id}",
                fixture_id=fx_by_bucket[p.context_bucket].fixture_id))
    groups: dict = {}
    for p in plans:
        groups.setdefault(
            (p.context_bucket, int(p.concurrency)), []).append(p)

    run_obj = make_run(
        cls, target, args, arms=arms, cache_states=["cold"],
        context_buckets=buckets,
        concurrency=(ladder[0] if len(ladder) == 1 else None),
        temperature=temp, seed=seed, corpus_id=corpus_id,
        fixtures_used=list({f.fixture_id: f
                            for f in fx_by_bucket.values()}.values()),
        output_target=out_target, purpose=purpose)
    if dry_run_plan(cls, run_obj, args, prof=prof, plans=plans, arms=arms,
                    reps=reps, seed=seed, corpus_id=corpus_id,
                    concurrency_ladder=ladder):
        return run_obj
    begin_run(cls, run_obj, args, arms=arms, plans=plans, reps=reps, seed=seed)

    cells, samples = [], []
    escalation: dict = {}
    for bucket in buckets:
        prev = None
        greatest = None
        for lanes in ladder:                     # ascending escalation
            group = groups[(bucket, lanes)]
            probe = [p for p in group if int(p.rep_index) == 1]
            rest = [p for p in group if int(p.rep_index) != 1]
            probe_cells, probe_samples = _dispatch(
                run_obj, cls, target, args, probe, fx_by_bucket, out_target,
                temp, budget, free, reserve)
            cells.extend(probe_cells)
            samples.extend(probe_samples)
            if not probe_samples:
                # the lane could not run at all (priced/unpriced skip):
                # a declared stop — higher lanes would only be worse
                escalation[bucket] = {
                    "rule": "memory-priced-grid-exhausted",
                    "stopping_level": lanes,
                    "greatest_passing_level": greatest,
                    "evidence": {"probe_cells_skipped": len(probe_cells)}}
                run_obj.notes.append(
                    f"escalation-stopped:{bucket}@c{lanes}:"
                    "memory-priced-grid-exhausted")
                _record_undispatched(rest, groups, bucket, lanes, ladder,
                                     escalation[bucket], cells)
                break
            view = _lane_view(probe_samples)
            if prev is not None:
                gain = _pct_gain(view.get("aggregate_output_tps"),
                                 prev.get("aggregate_output_tps"))
                worse = _pct_worse(view.get("tail_p95_decode_tps"),
                                   prev.get("tail_p95_decode_tps"))
                if (gain is not None and gain < gain_max
                        and worse is not None and worse >= worse_min):
                    escalation[bucket] = {
                        "rule": "saturation",
                        "stopping_level": lanes,
                        "greatest_passing_level": greatest,
                        "evidence": {
                            "aggregate_gain_pct": gain,
                            "tail_worse_pct": worse,
                            "prev_aggregate_output_tps":
                                prev.get("aggregate_output_tps"),
                            "probe_aggregate_output_tps":
                            view.get("aggregate_output_tps"),
                            "prev_tail_p95_decode_tps":
                                prev.get("tail_p95_decode_tps"),
                            "probe_tail_p95_decode_tps":
                                view.get("tail_p95_decode_tps")}}
                    run_obj.notes.append(
                        f"escalation-stopped:{bucket}@c{lanes}:saturation")
                    _record_undispatched(rest, groups, bucket, lanes, ladder,
                                         escalation[bucket], cells)
                    break
            # lane passes (or is the first lane): complete remaining reps
            rest_cells, rest_samples = _dispatch(
                run_obj, cls, target, args, rest, fx_by_bucket, out_target,
                temp, budget, free, reserve)
            cells.extend(rest_cells)
            samples.extend(rest_samples)
            prev = _lane_view(probe_samples + rest_samples)
            greatest = lanes

    skipped = sum(1 for c in cells if c.verdict == "not-run"
                  and (c.cell_json.get("receipts", {}).get("memory") or {})
                  .get("skip"))
    finish_run(store, run_obj, cells, samples, receipt_extras={
        "workload": cls.id,
        "grid": {"concurrency": ladder, "context_buckets": buckets,
                 "arms": arms},
        "memory_pricing_active": budget is not None,
        "cells_skipped_memory": skipped,
        "escalation": escalation,
    })
    return run_obj
