"""agent-turns: cold prefill + incremental turns on a hot agent prefix.

Mirrors the real coding-agent serving shape observed on this machine
(97.4% of decoded tokens at >=40k context; 97.6% of requests are incremental
~111-token tool-result prefills on a hot KV prefix): one ``cold-prefill``
cell per bucket (full rendered transcript, cache clear + ``cached == 0``),
then incremental ``warm`` cells per rep (the identical prefix plus a
deterministic ~111-token tool-result suffix, boundary receipt
``cached >= prompt_tokens - 1``).

Fixtures come from the transcript tier, built from a caller-provided real
session JSONL (fail-closed when absent — never synthetic filler).
"""
from __future__ import annotations

import dataclasses
from typing import Any

from benchlib.core import fixtures as fixtures_mod
from benchlib.core import protocol as protocol_mod
from benchlib.core import stats as stats_mod
from benchlib.workloads.runner import (
    ExecSpec,
    OptionsBase,
    begin_run,
    bucket_tokens,
    finish_run,
    make_run,
    opt,
    plan_workload,
    reps_policy,
    resolve_profile,
    run_exec,
    run_purpose,
    select_fixture,
)
from benchlib.core.model import Fixture
from benchlib.corpus.builder import load_manifest
import hashlib
import pathlib
from benchlib.corpus import transcript as transcript_mod
from benchlib.corpus import builder as builder_mod
import json
from benchlib.corpus.builder import fixture_file_path
import json as _json

WORKLOAD = protocol_mod.WORKLOAD_CLASSES["agent-turns"]
DEFAULT_CORPUS_PREFIX = "transcript-"
CODING_TIER = "coding"
INCREMENTAL_TOKENS = 111
DEFAULT_OUTPUT_TARGET = 512

__all__ = ["WORKLOAD", "Options", "run"]


@dataclasses.dataclass
class Options(OptionsBase):
    """agent-turns knobs. ``transcript_jsonl`` is required (fail-closed)."""
    contexts: Any | None = None
    cache_states: Any | None = None
    arms: Any | None = None
    output_target: int | None = None
    concurrency: int = 1
    store: object | None = None
    dry_run: bool = False
    transcript_jsonl: str | None = None


def _entry_to_fixture(corpus_id, e):
    return Fixture(corpus_id=corpus_id, fixture_id=e.fixture_id,
                   sha256=e.sha256, token_count=e.token_count,
                   tokenizer_class=e.tokenizer_class,
                   source_path=e.source_path,
                   source_sha256=e.source_sha256, tier=e.tier,
                   bucket_json=e.bucket_json)


def _load_fixtures(corpus_id, store):
    """Store fixtures for the corpus id; empty store rows (unknown corpus)
    fall through to the manifest path — never select from nothing."""
    if store is not None:
        try:
            rows = fixtures_mod.load_corpus(corpus_id, store)
            if rows:
                return rows
        except Exception:
            pass
    try:
        manifest = load_manifest(corpus_id)
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"corpus {corpus_id!r} is not registered in the store and no "
            f"manifest exists in the runtime corpus tree ({exc})") from exc
    return [_entry_to_fixture(manifest.corpus_id, e)
            for e in manifest.entries]


def _transcript_corpus(args, store) -> str:
    """Build (or reuse) a transcript-tier corpus from the caller-provided
    session JSONL; returns the corpus id. Fail-closed when missing."""
    path = opt(args, "transcript_jsonl")
    if not path:
        raise ValueError(
            "agent_turns_v2: Options.transcript_jsonl is required — the "
            "transcript tier is built from a REAL session JSONL (no "
            "synthetic filler); pass --transcript-jsonl <path>")
    source = pathlib.Path(path)
    if not source.is_file():
        raise ValueError(f"agent_turns_v2: transcript JSONL not found: {path}")
    src_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    corpus_id = DEFAULT_CORPUS_PREFIX + src_sha[:16]
    if store is not None:
        rows = store.query(
            "SELECT COUNT(*) AS n FROM fixtures WHERE corpus_id=? AND tier='transcript'",
            [corpus_id])
        if rows and rows[0].get("n"):
            return corpus_id  # already registered
    contexts = list(opt(args, "contexts") or WORKLOAD.context_buckets)
    targets = [bucket_tokens(b) for b in contexts]
    entries = transcript_mod.build_fixtures(str(source), targets=targets)
    manifest = builder_mod.build_corpus(
        corpus_id, fixtures=entries, tier="transcript", version=2,
        notes=[f"source {source} sha256 {src_sha}"])
    if store is not None:
        store.write_fixtures([_entry_to_fixture(corpus_id, e)
                              for e in manifest.entries])
    return corpus_id


def _messages_of(fixture) -> list | None:
    """Multi-turn payload from a transcript fixture (canonical JSON of the
    rendered message list); None when the bytes are not a message list."""
    try:
        path = fixture_file_path(fixture.corpus_id, fixture.sha256)
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if isinstance(data, list) and data and isinstance(
            data[0], dict) and "role" in data[0]:
        return data
    return None



def _salted_messages(messages, salt) -> list:
    """Embed the nonce salt in the first (system) message so the cold/warm
    boundary compares the same serialized prefix; body otherwise verbatim."""
    out = [dict(m) for m in messages]
    if out and isinstance(out[0].get("content"), str):
        out[0]["content"] = f"[benchlib-nonce:{salt}]\n\n{out[0]['content']}"
    else:
        out.insert(0, {"role": "user", "content": f"[benchlib-nonce:{salt}]"})
    return out

def _salt_for(run, plan, state: str) -> str:
    return f"{run.run_id}:{plan.cell_id}:{state}"


def _suffix_prompt(fixtures, rep_index: int) -> str:
    """A deterministic ~111-token tool-result suffix from a real coding
    fixture; varies by rep index so repeated turns are not byte-identical."""
    pool = [f for f in fixtures if getattr(f, "tier", "") == CODING_TIER]
    if not pool:
        raise ValueError("agent_turns_v2: coding tier fixtures required for "
                         "the incremental tool-result suffix")
    fixture = pool[rep_index % len(pool)]
    return fixtures_mod.exact_prompt(fixture, INCREMENTAL_TOKENS)


def _summary(cells, samples) -> dict:
    out = {}
    by_cell = {}
    for s in samples:
        by_cell.setdefault(s.cell_id, []).append(s)
    for c in cells:
        rows = by_cell.get(c.cell_id, [])
        if not rows or c.is_warmup:
            continue
        key = f"{c.context_bucket}/{c.cache_state}"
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


def run(workload, target, store, args) -> Any:
    """Execute agent-turns; returns the finalized Run (dry-run prints the
    plan and writes nothing)."""
    cls = protocol_mod.WORKLOAD_CLASSES[
        workload] if isinstance(workload, str) else workload
    prof = resolve_profile(args, cls)
    contexts = prof.buckets
    cache_states = list(opt(args, "cache_states") or cls.cache_states)
    arms = list(opt(args, "arms") or ["measure"])
    purpose = run_purpose(args)
    # default reps stay the class minimum for every purpose, screen included
    reps = int(opt(args, "reps", default=cls.min_reps_per_arm))
    seed = int(opt(args, "seed", default=Options.seed))
    output_target = prof.output_target
    concurrency = int(opt(args, "concurrency", default=1))
    temperature = float(opt(args, "temperature", default=0.0))
    dry_run = bool(opt(args, "dry_run"))
    if store is None and not dry_run:
        raise ValueError("agent_turns_v2.run: store required outside dry-run")

    transcript_corpus = _transcript_corpus(args, store)
    fixtures = _load_fixtures(transcript_corpus, store) + _load_fixtures(
        opt(args, "corpus_id", default="default"), store)
    used = []
    for bucket in contexts:
        bucket_tokens(bucket)
        used.append(select_fixture(fixtures, bucket, "transcript"))
    missing = [c for c, f in zip(contexts, used) if f is None]
    if missing:
        raise ValueError(
            f"agent_turns_v2: transcript corpus {transcript_corpus!r} has no "
            f"fixture for buckets {missing}")

    plans = plan_workload(cls, arms, cache_states, contexts, reps, seed,
                          purpose=purpose)
    run = make_run(cls, target, args, arms=arms, cache_states=cache_states,
                   context_buckets=contexts, concurrency=concurrency,
                   temperature=temperature, seed=seed,
                   corpus_id=transcript_corpus,
                   fixtures_used=[f for f in used if f is not None],
                   output_target=output_target, purpose=purpose)
    if dry_run:
        print(_json.dumps({
            "dry_run": True, "workload": cls.id, "class_version": cls.version,
            "run_id": run.run_id, "transcript_corpus": transcript_corpus,
            "purpose": run.purpose,
            "profile": prof.name, "profile_overridden": prof.overridden,
            "contexts": contexts, "cache_states": cache_states,
            "arms": arms, "reps": reps, "seed": seed,
            "reps_policy": reps_policy(cls, run.purpose, reps),
            "fixtures": {b: (f.fixture_id, f.sha256)
                         for b, f in zip(contexts, used) if f},
            "cells": [dataclasses.asdict(p) for p in plans],
            "incremental_tokens": INCREMENTAL_TOKENS,
            "decision_margin": (dataclasses.asdict(run.decision_margin)
                                if run.decision_margin else None),
        }, indent=2, sort_keys=True, default=str))
        return run
    begin_run(cls, run, args, arms=arms, plans=plans, reps=reps, seed=seed)

    cells, samples = [], []
    for plan in plans:
        state = plan.cache_state
        fixture = select_fixture(fixtures, plan.context_bucket, "transcript")
        messages = _messages_of(fixture)
        if messages is None:
            raise ValueError(
                f"agent_turns_v2: transcript fixture {fixture.fixture_id} "
                "is not a canonical message list")
        salt = _salt_for(run, plan, state)
        prefix_messages = _salted_messages(messages, salt)
        extra = {"tier": "transcript", "corpus_id": transcript_corpus}
        if state == "cold":
            # cold prefill: full transcript, salt embedded in the first
            # message, cache cleared, boundary receipt cached == 0.
            spec = ExecSpec(plan=plan, prompts=[None], cache_state=state,
                            streams=concurrency, salts=[salt],
                            temperature=temperature,
                            output_target=output_target,
                            extra=dict(extra, messages=prefix_messages))
            cell, cell_samples = run_exec(
                run, cls, target, args, spec, seed_cell=None,
                clear_first=True, retry_on_miss=False)
        else:
            # incremental turn: identical hot prefix + a fresh ~111-token
            # tool-result suffix appended as a user message; the seed
            # re-establishes the prefix; cache boundary allows exactly the
            # suffix (slack = suffix tokens + 1, recorded).
            suffix = _suffix_prompt(fixtures, plan.rep_index)
            suffix_tokens = int(fixtures_mod.estimate_tokens(suffix, None))
            measured = prefix_messages + [
                {"role": "user", "content": "[tool result]\n" + suffix}]
            spec = ExecSpec(plan=plan, prompts=[None], cache_state=state,
                            streams=concurrency, salts=[salt],
                            temperature=temperature,
                            output_target=output_target,
                            slack=suffix_tokens + 1,
                            extra=dict(extra, messages=measured,
                                       incremental_tokens=INCREMENTAL_TOKENS,
                                       suffix_tokens=suffix_tokens))
            seed_cell = {
                "run_id": run.run_id, "cell_id": plan.cell_id,
                "arm": plan.arm, "cache_state": "warm",
                "context_bucket": plan.context_bucket,
                "output_target": output_target,
                "messages": prefix_messages,
                "temperature": temperature, "kind": "seed",
            }
            cell, cell_samples = run_exec(
                run, cls, target, args, spec, seed_cell=seed_cell,
                clear_first=False, retry_on_miss=True)
        cells.append(cell)
        samples.extend(cell_samples)

    summary = _summary(cells, samples)
    return finish_run(store, run, cells, samples,
                      receipt_extras={"summary": summary,
                                      "incremental_tokens": INCREMENTAL_TOKENS})
