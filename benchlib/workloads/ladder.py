"""ladder (class version 3): doc-QA context ladder, cold + cached phases.

Per rung (reps=4, single arm): 5 cold requests (cold warmup + 4 measured
reps on per-cell salted prompts — independent prompt content) and 5 warm
requests (ONE shared seed per bucket + 4 measured repeats on that cached
prefix; the warm phase has no warmup — it self-seeds). Warm cells share one
salt per bucket, so cross-arm ABBA pairs compare the same serialized prefix
byte-for-byte; cold cells keep per-cell salts so cold reps sample independent
prompts. An explicit prompt namespace makes separate paired runs byte-identical
without changing their unique receipt IDs; it requires independent cache
isolation. The default run-scoped salts preserve cold-cache isolation on
adapters without cache-clear support.
"""
from __future__ import annotations

import dataclasses
from typing import Any

from benchlib.core import fixtures as fixtures_mod
from benchlib.core import protocol as protocol_mod
from benchlib.core import stats as stats_mod
from benchlib.workloads.registry import resolve_class
from benchlib.workloads.runner import (
    ExecSpec,
    OptionsBase,
    begin_run,
    bucket_tokens,
    finish_run,
    load_fixtures,
    make_run,
    opt,
    plan_workload,
    reps_policy,
    resolve_profile,
    run_exec,
    run_purpose,
    select_fixture,
    SPECMIX_KINDS,
    specmix_fixture,
    specmix_payload,
    specmix_pools,
)
import json as _json

WORKLOAD = protocol_mod.WORKLOAD_CLASSES["ladder"]
DEFAULT_CORPUS = "default"
DOCQA_TIER = "docqa"
DEFAULT_OUTPUT_TARGET = 512   # standard uniform decode length (profile may vary)

__all__ = ["WORKLOAD", "Options", "run"]


@dataclasses.dataclass
class Options(OptionsBase):
    """Ladder-v2 knobs (duck-typed with argparse.Namespace)."""
    contexts: Any | None = None
    cache_states: Any | None = None
    arms: Any | None = None
    output_target: int | None = None
    concurrency: int = 1
    store: object | None = None
    dry_run: bool = False
    #: ``docqa`` (default) and/or specmix kinds (reasoning, code,
    #: structured, prose): decode speed under speculative decoding depends
    #: on what is generated, so a content-aware ladder runs every kind.
    content_kinds: Any | None = None
    #: Fixed nonce for paired runs on fresh engines or independently isolated
    #: caches. None retains run-scoped nonces; cache-boundary gates still apply.
    prompt_namespace: str | None = None


# Kept as a module-level name for callers/tests; the loader is shared.


def _salt_for(run, plan, state: str) -> str:
    """Share warm prefixes; keep cold reps independent.

    A declared namespace excludes run/arm IDs from prompt content so paired
    runs have the same tokenization and uncached suffix length.
    """
    namespace = run.workload.prompt_namespace
    if namespace is None:
        namespace = run.run_id
        cold_key = plan.cell_id
    else:
        cold_key = (f"{plan.context_bucket}:{plan.rep_index}:"
                    f"{int(plan.is_warmup)}")
    if state == "warm":
        return f"{namespace}:warm:{plan.context_bucket}"
    return f"{namespace}:{cold_key}:{state}"


def _summary(cells, samples, kind_of=None) -> dict:
    """Per (bucket, cache_state[, content kind]) medians for cold vs cached
    prefill rates and decode. With content kinds, decode is also summarized
    per *observed* output kind (``<bucket>/<state>/observed:<kind>``): the
    model under test may answer a fixture with a different kind of output."""
    out = {}
    by_cell = {}
    kind_of = kind_of or {}
    for s in samples:
        by_cell.setdefault(s.cell_id, []).append(s)
    for c in cells:
        rows = by_cell.get(c.cell_id, [])
        if not rows or c.is_warmup or c.verdict != "valid":
            continue
        key = f"{c.context_bucket}/{c.cache_state}"
        if c.cell_id in kind_of:
            key += f"/{kind_of[c.cell_id]}"
            for s in rows:
                observed = (s.client_json or {}).get("output_kind")
                if observed and s.decode_tps is not None:
                    out.setdefault(
                        f"{c.context_bucket}/{c.cache_state}/"
                        f"observed:{observed}",
                        {"decode_tps": []})["decode_tps"].append(
                            float(s.decode_tps))
        bucket = out.setdefault(key, {
            "cold_prefill_tps": [], "cached_prefill_tps": [],
            "decode_tps": [], "ttft_ms": []})
        for s in rows:
            for field in ("cold_prefill_tps", "cached_prefill_tps",
                          "decode_tps", "ttft_ms"):
                value = getattr(s, field)
                if value is not None:
                    bucket[field].append(float(value))
    summary = {}
    for key, fields in out.items():
        summary[key] = {
            field: stats_mod.median(values)
            for field, values in fields.items() if values}
    return summary


def _run_specmix_cell(run, cls, target, args, plan, state, kind, fixture, *,
                      concurrency, temperature, output_target, corpus_id,
                      seed_registry):
    """One ladder cell on a specmix chat-request fixture. Warm cells share
    a salt (and one seed request) per fixture; cold cells salt per cell."""
    salt = _salt_for(run, plan, state)
    if state == "warm" or run.workload.prompt_namespace is not None:
        salt += f":{fixture.fixture_id}"
    payload = specmix_payload(fixture, salt)
    extra = {"tier": fixture.tier, "corpus_id": fixture.corpus_id,
             "content_kind": kind, "messages": payload["messages"],
             "request_options": payload["request_options"]}
    if payload.get("repaired_tool_args"):
        extra["repaired_tool_args"] = payload["repaired_tool_args"]
    spec = ExecSpec(
        plan=plan, prompts=[payload["prompt"]], cache_state=state,
        streams=concurrency, salts=[salt], temperature=temperature,
        output_target=output_target,
        slack=int(getattr(target, "cache_state_slack", 0) or 0),
        extra=extra)
    seed_cell = seed_group = None
    if state == "warm":
        seed_group = salt
        seed_cell = {
            "run_id": run.run_id, "cell_id": plan.cell_id, "arm": plan.arm,
            "cache_state": "warm", "context_bucket": plan.context_bucket,
            "output_target": output_target, "prompt": payload["prompt"],
            "temperature": temperature, "kind": "seed", **extra,
        }
    return run_exec(
        run, cls, target, args, spec,
        seed_cell=seed_cell, clear_first=(state == "cold"),
        retry_on_miss=bool(getattr(target, "retry_on_cache_miss", True)),
        seed_group=seed_group, seed_registry=seed_registry)


def _kind_plans(base_plans, kinds, fixtures, pools) -> tuple[list, dict]:
    """One cell per (plan, content kind); specmix reps rotate fixtures."""
    if kinds == ["docqa"]:
        return base_plans, {}
    plans, kind_of = [], {}
    for k in kinds:
        for p in base_plans:
            if k == "docqa":
                fid = select_fixture(fixtures, p.context_bucket, DOCQA_TIER).fixture_id
            else:
                fid = specmix_fixture(pools, p.context_bucket, k, p.rep_index).fixture_id
            np = dataclasses.replace(p, cell_id=f"{p.cell_id}.{k}", fixture_id=fid)
            plans.append(np)
            kind_of[np.cell_id] = k
    return plans, kind_of


def _dry_run_doc(cls, run, prof, *, contexts, cache_states, arms, reps, corpus_id,
                 docqa_used, kinds, plans) -> dict:
    return {
        "dry_run": True,
        "workload": cls.id,
        "class_version": cls.version,
        "run_id": run.run_id,
        "purpose": run.purpose,
        "profile": prof.name,
        "profile_overridden": prof.overridden,
        "contexts": contexts,
        "cache_states": cache_states,
        "arms": arms,
        "reps": reps,
        "reps_policy": reps_policy(cls, run.purpose, reps),
        "prompt_namespace": run.workload.prompt_namespace,
        "corpus_id": corpus_id,
        "fixtures": {b: (f.fixture_id, f.sha256) for b, f in zip(contexts, docqa_used) if f},
        "content_kinds": kinds,
        "cells": [dataclasses.asdict(p) for p in plans],
        "decision_margin": (dataclasses.asdict(run.decision_margin)
                            if run.decision_margin else None),
    }


def _run_docqa_cell(run, cls, target, args, plan, fixtures, *, concurrency,
                    temperature, output_target, corpus_id, seed_registry):
    """One document-QA cell: cold cells clear first, warm cells share one seed
    request per bucket."""
    state = plan.cache_state
    fixture = select_fixture(fixtures, plan.context_bucket, DOCQA_TIER)
    salt = _salt_for(run, plan, state)
    prompt = fixtures_mod.exact_prompt(fixture, bucket_tokens(plan.context_bucket), salt=salt)
    spec = ExecSpec(
        plan=plan, prompts=[prompt], cache_state=state, streams=concurrency,
        salts=[salt], temperature=temperature, output_target=output_target,
        slack=int(getattr(target, "cache_state_slack", 0) or 0),
        extra={"tier": DOCQA_TIER, "corpus_id": corpus_id},
    )
    seed_cell = seed_group = None
    if state == "warm":
        seed_group = f"{run.run_id}:warm:{plan.context_bucket}"
        seed_cell = {
            "run_id": run.run_id, "cell_id": plan.cell_id, "arm": plan.arm,
            "cache_state": "warm", "context_bucket": plan.context_bucket,
            "output_target": output_target, "prompt": prompt,
            "temperature": temperature, "kind": "seed",
        }
    return run_exec(run, cls, target, args, spec, seed_cell=seed_cell,
                    clear_first=(state == "cold"),
                    retry_on_miss=bool(getattr(target, "retry_on_cache_miss", True)),
                    seed_group=seed_group, seed_registry=seed_registry)


def run(workload, target, store, args) -> Any:
    """Execute the ladder workload; returns the finalized Run.

    ``store`` is a BenchStore (None in a dry run). With ``dry_run`` nothing is
    sent or written: the plan JSON is printed and the shell Run returned.
    """
    cls = resolve_class(workload)
    prof = resolve_profile(args, cls)
    contexts = prof.buckets
    cache_states = list(opt(args, "cache_states") or cls.cache_states)
    arms = list(opt(args, "arms") or ["measure"])
    purpose = run_purpose(args)
    # default reps stay the class minimum for every purpose, screen included
    reps = int(opt(args, "reps", default=cls.min_reps_per_arm))
    seed = int(opt(args, "seed", default=Options.seed))
    corpus_id = opt(args, "corpus_id", default=DEFAULT_CORPUS)
    output_target = prof.output_target
    concurrency = int(opt(args, "concurrency", default=1))
    temperature = float(opt(args, "temperature", default=0.0))
    if store is None and not opt(args, "dry_run"):
        raise ValueError("ladder.run: store required outside dry-run")

    kinds = [str(k) for k in (opt(args, "content_kinds") or ["docqa"])]
    unknown = [k for k in kinds if k != "docqa" and k not in SPECMIX_KINDS]
    if unknown:
        raise ValueError(f"ladder: unknown content kinds {unknown}; "
                         f"available: docqa, {', '.join(SPECMIX_KINDS)}")
    for bucket in contexts:
        bucket_tokens(bucket)  # validate labels early
    fixtures, docqa_used = None, []
    if "docqa" in kinds:
        fixtures = load_fixtures(corpus_id, store)
        docqa_used = [select_fixture(fixtures, bucket, DOCQA_TIER) for bucket in contexts]
        missing = [c for c, f in zip(contexts, docqa_used) if f is None]
        if missing:
            raise ValueError(f"ladder: corpus {corpus_id!r} tier {DOCQA_TIER!r} has no "
                             f"fixture for buckets {missing}")
    mix_kinds = [k for k in kinds if k != "docqa"]
    pools = specmix_pools(store, contexts, mix_kinds) if mix_kinds else {}
    base_plans = plan_workload(cls, arms, cache_states, contexts, reps, seed, purpose=purpose)
    plans, kind_of = _kind_plans(base_plans, kinds, fixtures, pools)
    used = docqa_used + [f for pool in pools.values() for f in pool]
    run = make_run(cls, target, args, arms=arms, cache_states=cache_states,
                   context_buckets=contexts, concurrency=concurrency,
                   temperature=temperature, seed=seed, corpus_id=corpus_id,
                   fixtures_used=[f for f in used if f is not None],
                   output_target=output_target, purpose=purpose,
                   prompt_namespace=opt(args, "prompt_namespace"))
    if opt(args, "dry_run"):
        print(_json.dumps(_dry_run_doc(
            cls, run, prof, contexts=contexts, cache_states=cache_states, arms=arms,
            reps=reps, corpus_id=corpus_id, docqa_used=docqa_used, kinds=kinds,
            plans=plans), indent=2, sort_keys=True, default=str))
        return run
    begin_run(cls, run, args, arms=arms, plans=plans, reps=reps, seed=seed)

    cells, samples = [], []
    seed_registry: dict = {}
    by_id = {f.fixture_id: f for pool in pools.values() for f in pool}
    common = {"concurrency": concurrency, "temperature": temperature,
              "output_target": output_target, "corpus_id": corpus_id,
              "seed_registry": seed_registry}
    for plan in plans:
        kind = kind_of.get(plan.cell_id, "docqa")
        if kind == "docqa":
            cell, cell_samples = _run_docqa_cell(run, cls, target, args, plan,
                                                 fixtures, **common)
        else:
            cell, cell_samples = _run_specmix_cell(
                run, cls, target, args, plan, plan.cache_state, kind,
                by_id[plan.fixture_id], **common)
        cells.append(cell)
        samples.extend(cell_samples)
    receipt_extras = {"summary": _summary(cells, samples, kind_of), "content_kinds": kinds}
    return finish_run(store, run, cells, samples, receipt_extras=receipt_extras)
