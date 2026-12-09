"""benchlib.workloads.runner — the cell execution engine every workload uses.

The loop: ``plan_cells`` -> per CellPlan establish the cache state (clear /
salt / seed) -> send via the target -> apply the class's gates (cache boundary,
engagement, contention, correctness, memory-priced skip) -> collect Samples ->
``protocol.finalize`` -> write via ``store.write_run`` / ``write_cells`` /
``write_samples``. Rows are written after verdicts are known, so a run row
always means a completed run.

The target interface is ``benchlib.adapters.base.Target``. ``cell`` payload
keys: run_id, cell_id, arm, arm_mode (spec-decode only), cache_state,
context_bucket, bucket_tokens, output_target, concurrency, stream_index,
rep_index, is_warmup, order_seed, fixture_id, prompt (full text), temperature,
seed, salt, kind ("measure" | "seed"), plus per-workload extras (turn_index,
thinking_policy, ...). ``sample_plan`` keys: run_id, cell_id, sample_idx, kind,
expected_engagement. ``send()`` must be thread-safe when
``cell["concurrency"] > 1`` (streams run in a thread pool).

Fail-closed: a required gate that cannot be verified (missing engagement,
missing contention receipt, unverifiable cache boundary) marks the cell
INVALID, recorded and never averaged. Cells skipped before dispatch (memory
pricing) get verdict "not-run" with an auditable receipt in ``cell_json``.
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import importlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from benchlib.core import host as host_mod
from benchlib.corpus import builder as corpus_builder
from benchlib.core import protocol, provenance, timing
from benchlib.core.cache_state import salt_prefix
from benchlib.core.contention import memory_priced_skip
from benchlib.core.model import (
    Cell,
    DecisionMargin,
    Fixture,
    GatewayIdentity,
    ModelIdentity,
    Run,
    Sample,
    WorkloadIdentity,
)

__all__ = [
    "WORKLOAD_MODULES", "for_class", "resolve_class", "plan_workload",
    "bucket_tokens", "select_fixture", "corpus_sha256", "make_run",
    "begin_run", "run_exec", "finish_run", "ExecSpec", "OptionsBase",
    "opt", "run_purpose", "reps_policy", "utc_now", "new_run_id",
    "finish_sample", "cold_clear",
    "memory_pricing", "aggregate_streams", "resolve_profile",
    "load_fixtures", "dry_run_plan", "SPECMIX_KINDS", "specmix_pools",
    "specmix_fixture", "specmix_payload",
]

from benchlib.core.profile import resolve_profile
from benchlib.workloads.registry import WORKLOAD_MODULES, for_class, resolve_class  # noqa: F401
import uuid
from benchlib.core import fixtures as fixtures_mod
from benchlib.corpus import specmix as specmix_mod
import json as _json
from benchlib.core.settings import harvest_settings


# ---------------------------------------------------------------------------
# time / id helpers
# ---------------------------------------------------------------------------

def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def new_run_id(workload_id: str) -> str:
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{workload_id}.{stamp}.{uuid.uuid4().hex[:8]}"


# ---------------------------------------------------------------------------
# options duck-typing (Options dataclass OR argparse.Namespace)
# ---------------------------------------------------------------------------

def opt(args, name: str, *aliases, default=None):
    """Read ``name`` (then ``aliases``) from a duck-typed args object.

    Falsy-but-present values (0, False, []) are honored: presence, not
    truthiness, decides.
    """
    for attr in (name, *aliases):
        if args is not None and hasattr(args, attr):
            value = getattr(args, attr)
            if value is not None:
                return value
    return default


def run_purpose(args, default: str = "baseline") -> str:
    """The run's declared purpose, resolved exactly as :func:`make_run` does.

    Planner callers resolve it once and give the same value to both
    ``plan_workload`` and ``make_run``, so the enforced repetition minimum
    and the recorded purpose can never disagree.
    """
    return protocol.normalize_purpose(opt(args, "purpose", default=default))


def reps_policy(workload, purpose=None, reps=None) -> dict:
    """The ``(class, purpose)`` repetition policy, plus this run's reps.

    Recorded in the pre-registration manifest and shown in dry-run plans:
    the planned ``reps``, the minimum the declared purpose owed, the class's
    inferential minimum, and whether the planned reps reach it. A screen
    planned below the class minimum is honest evidence of a rank-only run,
    not a confirm run with missing data.
    """
    cls = resolve_class(workload)
    policy = dict(protocol.reps_policy(cls, purpose))
    if reps is not None:
        policy["reps"] = int(reps)
        policy["reaches_class_minimum"] = protocol.reps_inferential(cls, reps)
    return policy


@dataclass
class OptionsBase:
    """Fields every workload Options dataclass repeats.

    Subclass with module-specific knobs. ``detector`` is a callable
    ``fn(cell: dict) -> ContentionReceipt | dict | None`` sampled per cell
    window; absent a detector the target's optional ``contention_receipt()``
    hook is used — with neither, contention-required classes fail closed.
    """
    model_id: str = "default"
    purpose: str = "baseline"
    reps: int = 4
    seed: int = 20260923
    corpus_id: str = "default"
    temperature: float = 0.0
    out_dir: str | None = None
    host_id: str | None = None
    detector: object | None = None
    decision_margin: dict | None = None


# ---------------------------------------------------------------------------
# buckets / fixtures
# ---------------------------------------------------------------------------

#: Explicit bucket -> token counts where 1000/1024 ambiguity is resolved by
#: the class manifest / SLOs (e.g. compaction 47k == 47000 observed size).
_KNOWN_BUCKETS = {
    "128": 128, "512": 512, "2k": 2048, "4k": 4096, "8k": 8192,
    "32k": 32768, "47k": 47000, "64k": 65536, "96k": 98304,
    "128k": 131072, "300k": 307200,
}


def bucket_tokens(bucket) -> int:
    """Resolve a context bucket label to a token count."""
    if isinstance(bucket, int):
        return bucket
    text = str(bucket).strip().lower()
    if text in _KNOWN_BUCKETS:
        return _KNOWN_BUCKETS[text]
    if text.endswith("k"):
        return int(float(text[:-1]) * 1024)
    if text.endswith("m"):
        return int(float(text[:-1]) * 1024 * 1024)
    return int(text)


def select_fixture(fixtures, bucket, tier) -> Fixture:
    """Pick the fixture for ``bucket`` in corpus ``tier``.

    Prefers the exact ``<tier>-<tokens>`` id; else the largest fixture of
    the tier at or below the target (grown deterministically by
    ``fixtures.exact_prompt``); else the smallest (trimmed). Empty tier =>
    ValueError naming what a corpus build would need.
    """
    tokens = bucket_tokens(bucket)
    pool = [f for f in fixtures if (f.tier or "") == tier]
    if not pool:
        raise ValueError(
            f"corpus has no {tier!r}-tier fixtures for bucket {bucket!r}; "
            "build the tier into the corpus first "
            "(benchlib.corpus seed/builder)")
    by_id = {f.fixture_id: f for f in pool}
    for fid in (f"{tier}-{tokens}", f"{tier}-{bucket}"):
        if fid in by_id:
            return by_id[fid]
    usable = [f for f in pool if (f.token_count or 0) <= tokens]
    if usable:
        return max(usable, key=lambda f: f.token_count or 0)
    return min(pool, key=lambda f: f.token_count or 0)


def load_fixtures(corpus_id, store) -> list:
    """Corpus fixtures via the store when present, else the manifest.

    An empty store result (corpus id unknown to the store) falls through to
    the manifest path rather than silently selecting from nothing. With no
    store (dry-run) the versioned manifest is the source.
    """
    if store is not None:
        try:
            rows = fixtures_mod.load_corpus(corpus_id, store)
            if rows:
                return rows
        except Exception:
            pass
    manifest = corpus_builder.load_manifest(corpus_id)
    return [
        Fixture(corpus_id=manifest.corpus_id,
                fixture_id=e.fixture_id, sha256=e.sha256,
                token_count=e.token_count,
                tokenizer_class=e.tokenizer_class,
                source_path=e.source_path,
                source_sha256=e.source_sha256, tier=e.tier,
                bucket_json=e.bucket_json)
        for e in manifest.entries]


#: Content kinds served by the specmix corpus (benchlib.corpus.specmix).
SPECMIX_KINDS = ("reasoning", "code", "structured", "prose")


def specmix_pools(store, buckets, kinds, corpus_id=None) -> dict:
    """``(bucket, kind) -> [fixtures]`` from the specmix corpus, sorted by
    fixture id. Fails closed naming the build command when a cell is empty."""
    corpus_id = corpus_id or specmix_mod.CORPUS_ID
    try:
        fixtures = load_fixtures(corpus_id, store)
    except FileNotFoundError:
        fixtures = []
    pools = {}
    for kind in kinds:
        tier = f"{specmix_mod.TIER_PREFIX}{kind}"
        for bucket in buckets:
            pool = sorted((f for f in fixtures if f.tier == tier
                           and specmix_mod.fixture_bucket(f) == bucket),
                          key=lambda f: f.fixture_id)
            if not pool:
                raise ValueError(
                    f"specmix corpus {corpus_id!r} has no {kind!r} fixtures "
                    f"for bucket {bucket!r}; build it with "
                    "`python3.11 -m benchlib.corpus.specmix build`")
            pools[(bucket, kind)] = pool
    return pools


def specmix_fixture(pools, bucket, kind, rep_index: int):
    """Fixture for one rep: reps rotate through the (bucket, kind) pool, so
    one session never stands for a whole cell; every arm of a rep shares it."""
    pool = pools[(bucket, kind)]
    return pool[int(rep_index) % len(pool)]


def specmix_payload(fixture, salt: str) -> dict:
    """Request fields for a specmix fixture: salted messages, request
    options (tools, thinking switch) and a canonical prompt string that
    identifies the full request (hashed into the cell receipts)."""
    req = specmix_mod.request_of(fixture)
    if req is None:
        raise ValueError(f"specmix fixture {fixture.fixture_id!r} is not a "
                         "chat request")
    messages = [dict(m) for m in req["messages"]]
    repaired = 0
    for m in messages:
        calls = m.get("tool_calls")
        if not calls:
            continue
        fixed = []
        for call in calls:
            fn = dict(call.get("function") or {})
            args = fn.get("arguments")
            if isinstance(args, str):
                try:
                    _json.loads(args)
                except ValueError:
                    # Corpora built before the arguments-aware sanitizer can
                    # hold tool-call arguments whose JSON a redaction broke;
                    # engines that parse arguments (the 27B chat path) reject
                    # the whole request. Same fallback as the builder's
                    # _args_of for unparsable arguments.
                    fn["arguments"] = _json.dumps({"input": args},
                                                  ensure_ascii=False)
                    repaired += 1
            fixed.append({**call, "function": fn})
        m["tool_calls"] = fixed
    # Digest-first nonce (salt_prefix): the salt opens with the run id shared
    # by every cell, so a raw salt would keep the first tokens identical.
    if messages and messages[0].get("role") == "system":
        messages[0]["content"] = salt_prefix(
            "\n" + str(messages[0].get("content") or ""), salt)
    else:
        messages.insert(0, {"role": "system",
                            "content": salt_prefix("", salt).strip()})
    options = {k: req[k] for k in ("tools", "chat_template_kwargs")
               if k in req}
    if options.get("tools"):
        # Chat templates may render the tools block BEFORE the request's own
        # system message (Qwen4: a "Reasoning effort is set to ..." system
        # turn carries the tools, ~620 tokens, and the request's system
        # message follows it), so a nonce only in the system message left
        # the template preamble + tools shared by every cold request: one
        # 512-token cache block hit on every cold request. The
        # first tool's description carries the nonce too, which puts it
        # within the first ~60 rendered tokens on such templates.
        tools = [dict(t) for t in options["tools"]]
        fn = dict(tools[0].get("function") or {})
        fn["description"] = salt_prefix(str(fn.get("description") or ""), salt)
        tools[0] = {**tools[0], "function": fn}
        options["tools"] = tools
    prompt = _json.dumps({"messages": messages, **options},
                         sort_keys=True, ensure_ascii=False)
    return {"messages": messages, "request_options": options,
            "prompt": prompt, "content_kind": req.get("content_kind"),
            "repaired_tool_args": repaired}


def corpus_sha256(fixtures_used) -> str:
    """Content hash binding the exact fixture set a run consumed."""
    pairs = sorted((f.fixture_id or "", f.sha256 or "")
                   for f in fixtures_used)
    return provenance.sha256_text(provenance.canonical_json(pairs))


# ---------------------------------------------------------------------------
# run identity / manifest
# ---------------------------------------------------------------------------

def make_run(workload, target, args, *, arms, cache_states, context_buckets,
             concurrency, temperature, seed, corpus_id, fixtures_used,
             output_target=None, purpose=None, prompt_namespace=None) -> Run:
    """Build the Run identity shell, including target-supplied artifact receipts."""
    cls = resolve_class(workload)
    run_note_host = None
    host_id = opt(args, "host_id") or getattr(target, "host_id", None)
    declared_host = getattr(target, "host_identity", None)
    if declared_host is not None:
        if not isinstance(declared_host, host_mod.HostIdentity):
            raise TypeError("target.host_identity must be a HostIdentity")
        if declared_host.host_id != host_id:
            raise ValueError("target host identity does not match selected host")
        hostident = dataclasses.replace(declared_host)
    elif host_id and host_id in host_mod.registry():
        hostident = host_mod.registry()[host_id]
    elif host_id:
        # declared but unregistered (offline fake targets, ad-hoc hosts):
        # record the id honestly as an ad-hoc identity — comparability is
        # keyed on exact host_id, so it can never blend with registry hosts
        hostident = host_mod.HostIdentity(host_id=host_id)
        run_note_host = f"host-id-unregistered:{host_id}"
    else:
        hostident = host_mod.detect_host()
    model_id = opt(args, "model_id", "model",
                   default=getattr(target, "model_id", None) or "default")
    declared_model = getattr(target, "model_identity", None)
    if declared_model is not None:
        if not isinstance(declared_model, ModelIdentity):
            raise TypeError("target.model_identity must be a ModelIdentity")
        if declared_model.requested_id != model_id:
            raise ValueError("target model identity does not match requested model")
        model = dataclasses.replace(declared_model)
    else:
        model = ModelIdentity(
            requested_id=model_id,
            resolved_id=getattr(target, "model_id", None) or model_id)
    gateway = None
    url = getattr(target, "url", None)
    if url:
        gateway = GatewayIdentity(
            url=url, lease_owner=getattr(target, "lease_owner", None))
    work = WorkloadIdentity(
        workload_class=cls.id, workload_version=cls.version,
        corpus_id=corpus_id, corpus_sha256=corpus_sha256(fixtures_used),
        fixture_ids=sorted({f.fixture_id for f in fixtures_used}),
        context_bucket=(context_buckets[0] if len(context_buckets) == 1
                        else None),
        output_target=output_target,
        cache_state=(cache_states[0] if len(cache_states) == 1 else None),
        concurrency=concurrency, temperature=temperature, seed=seed,
        prompt_namespace=prompt_namespace)
    margin = cls.decision_margin
    override = opt(args, "decision_margin")
    if isinstance(override, dict) and override:
        margin = DecisionMargin(**override)
    run = Run(
        run_id=new_run_id(cls.id), created_utc=utc_now(),
        purpose=purpose or opt(args, "purpose", default="baseline"),
        host=hostident, model=model,
        engine=getattr(target, "engine", None), gateway=gateway,
        workload=work, decision_margin=margin,
        provenance_completeness="unknown")
    if run_note_host:
        run.notes.append(run_note_host)
    completeness, missing = provenance.validate_provenance(run.to_json())
    run.provenance_completeness = completeness
    for p in missing:
        run.notes.append(f"provenance-missing:{p}")
    # Automatic engine/launch-config capture — the agent never supplies it.
    settings, settings_source = harvest_settings(target)
    run.settings = settings
    run.settings_source = settings_source
    if settings is None:
        run.notes.append("settings-missing")
    return run


def dry_run_plan(workload, run, args, *, prof, plans, arms, reps, seed,
                 corpus_id, **extra) -> bool:
    """With ``dry_run``, print the plan JSON and return True (the caller
    returns its shell Run: nothing is sent or written). Else False."""
    if not opt(args, "dry_run"):
        return False
    cls = resolve_class(workload)
    print(_json.dumps({
        "dry_run": True,
        "workload": cls.id,
        "class_version": cls.version,
        "run_id": run.run_id,
        "purpose": run.purpose,
        "profile": prof.name,
        "profile_overridden": prof.overridden,
        "contexts": list(prof.buckets),
        "arms": list(arms),
        "reps": reps,
        "reps_policy": reps_policy(cls, run.purpose, reps),
        "seed": seed,
        "corpus_id": corpus_id,
        "cells": [dataclasses.asdict(p) for p in plans],
        "decision_margin": (dataclasses.asdict(run.decision_margin)
                            if run.decision_margin else None),
        **extra,
    }, indent=2, sort_keys=True, default=str))
    return True


def begin_run(workload, run, args, *, arms, plans, reps, seed) -> None:
    """Pre-registration: build the manifest, bind its hash, optionally write
    ``<out_dir>/<run_id>/manifest.json`` (immutable).

    The manifest records the planned ``reps`` with the policy that allowed
    them, so a low-rep screen reads as a screen after the fact instead of
    looking like a confirm run with missing data."""
    cls = resolve_class(workload)
    manifest = provenance.build_manifest(
        run, arms=[str(a) for a in arms],
        cells=[dataclasses.asdict(p) for p in plans],
        order_seed=seed, reps=reps, slos=cls.slos,
        reps_policy=reps_policy(cls, run.purpose, reps))
    run.manifest_sha256 = manifest["sha256"]
    out_dir = opt(args, "out_dir")
    if out_dir:
        d = Path(out_dir) / run.run_id
        provenance.write_manifest(manifest, d)
        run.dir_path = str(d)
        run.receipt_path = str(d / "receipt.json")


# ---------------------------------------------------------------------------
# cell execution engine
# ---------------------------------------------------------------------------

@dataclass
class ExecSpec:
    """One cell's execution unit understood by ``run_exec``."""
    plan: object                    # protocol.CellPlan
    prompts: list                   # one prompt string per stream
    cache_state: str | None = None  # gating state (defaults to plan's)
    streams: int = 1
    salts: list | None = None
    slack: int = 0                  # engine cache-boundary slack (tokens)
    engagement_expected: dict | None = None
    temperature: float | None = None
    output_target: int | None = None
    extra: dict | None = None  # merged into cell payload + cell_json
    correctness: object | None = None  # agreement payload for gate_correctness
    reference_sha256: str | None = None
    apply_gates: bool = True


def _payload(run, spec: ExecSpec, idx: int) -> dict:
    plan = spec.plan
    prompt = spec.prompts[idx] if idx < len(spec.prompts) else spec.prompts[0]
    p = {
        "run_id": run.run_id, "cell_id": plan.cell_id, "arm": plan.arm,
        "cache_state": spec.cache_state or plan.cache_state,
        "context_bucket": plan.context_bucket,
        "bucket_tokens": (bucket_tokens(plan.context_bucket)
                          if plan.context_bucket else None),
        "output_target": spec.output_target or plan.output_target,
        "concurrency": spec.streams, "stream_index": idx,
        "rep_index": plan.rep_index, "is_warmup": plan.is_warmup,
        "order_seed": plan.order_seed, "fixture_id": plan.fixture_id,
        "prompt": prompt,
        "temperature": spec.temperature, "seed": plan.order_seed,
        "salt": spec.salts[idx] if spec.salts else None,
        "kind": "measure",
    }
    p.update(spec.extra or {})
    return p


def cold_clear(target) -> dict:
    """Clear the target cache; receipt always produced (fail-closed audited)."""
    fn = getattr(target, "clear_cache", None)
    if not callable(fn):
        return {"cleared": False, "error": "target has no clear_cache()"}
    try:
        receipt = fn()
    except Exception as exc:  # adapter error is a receipt, not a crash
        return {"cleared": False, "error": str(exc)}
    return {"cleared": True,
            "receipt": receipt if isinstance(receipt, dict) else str(receipt)}


def _seed(target, seed_cell: dict) -> dict:
    """Send one cache-establishing request (kind="seed"); receipt out."""
    cell = dict(seed_cell)
    cell["kind"] = "seed"
    plan = {"run_id": cell.get("run_id"), "cell_id": cell.get("cell_id"),
            "sample_idx": -1, "kind": "seed"}
    try:
        s = target.send(cell, plan)
    except Exception as exc:
        return {"seeded": False, "error": str(exc)}
    if s is None:
        return {"seeded": False, "error": "target.send returned None"}
    return {"seeded": True,
            "prompt_tokens": getattr(s, "prompt_tokens", None),
            "cached_tokens": getattr(s, "cached_tokens", None)}


def _send_one(run, target, spec: ExecSpec, idx: int) -> Sample:
    cell = _payload(run, spec, idx)
    sample_plan = {
        "run_id": run.run_id, "cell_id": spec.plan.cell_id, "sample_idx": idx,
        "kind": "measure",
        "expected_engagement": dict(spec.engagement_expected or {}),
    }
    sample = target.send(cell, sample_plan)
    if sample is None:
        raise RuntimeError(
            f"target {getattr(target, 'name', '?')}.send returned None for "
            f"cell {spec.plan.cell_id}")
    if not isinstance(sample.engagement_json, dict) or not sample.engagement_json:
        fn = getattr(target, "engagement_receipt", None)
        if callable(fn):
            try:
                receipt = fn(cell)
            except Exception:
                receipt = None  # missing engagement then fails the gate
            if isinstance(receipt, dict) and receipt:
                sample.engagement_json = receipt
    finish_sample(sample, run.run_id, spec.plan.cell_id, idx)
    return sample


def _join_authoritative_timings(target, samples: list[Sample]) -> None:
    """Join server-side timings for adapters that expose a timing store."""
    join = getattr(target, "join_timings", None)
    if not callable(join):
        return
    sqlite_path = getattr(target, "perf_store_path", None)
    if not sqlite_path:
        raise RuntimeError(
            f"target {getattr(target, 'name', '?')} requires perf_store_path "
            "for authoritative timing"
        )
    windows = []
    for sample in samples:
        client = sample.client_json or {}
        start = client.get("window_start_ms")
        end = client.get("window_end_ms")
        if start is None or end is None:
            raise RuntimeError(
                "authoritative timing join requires client request windows"
            )
        windows.append((float(start), float(end)))
    join(
        samples,
        sqlite_path=sqlite_path,
        window=(min(start for start, _ in windows), max(end for _, end in windows) + 1),
    )
    for sample in samples:
        finish_sample(
            sample,
            sample.run_id,
            sample.cell_id,
            sample.sample_idx,
        )


def finish_sample(sample, run_id, cell_id, sample_idx) -> None:
    """Stamp identity + derive any rate fields the target left unset."""
    sample.run_id = run_id
    sample.cell_id = cell_id
    sample.sample_idx = sample_idx
    if not sample.started_utc:
        sample.started_utc = utc_now()
    if sample.decode_tps is None:
        sample.decode_tps = timing.decode_rate(sample.completion_tokens,
                                               sample.decode_ms)
    if sample.cold_prefill_tps is None:
        new_prefill = sample.new_prefill_tokens
        if (new_prefill is None and sample.prompt_tokens is not None
                and sample.cached_tokens is not None):
            new_prefill = sample.prompt_tokens - sample.cached_tokens
        sample.cold_prefill_tps = timing.cold_prefill_tps(
            new_prefill, sample.prefill_ms)
    if sample.cached_prefill_tps is None:
        sample.cached_prefill_tps = timing.cached_prefill_tps(
            sample.prompt_tokens, sample.ttft_ms)


def contention_for(args, target, cell: dict):
    """Per-cell contention receipt: args.detector(cell) preferred, else the
    target's optional contention_receipt() hook, else None (gate fails)."""
    detector = opt(args, "detector")
    if callable(detector):
        return detector(cell)
    fn = getattr(target, "contention_receipt", None)
    if callable(fn):
        try:
            return fn()
        except Exception:
            return None
    return None


def _gate_failures(run, cls, target, args, spec: ExecSpec,
                   samples: list, state: str) -> list:
    """First-principle fail-closed gate pass; returns list of reasons."""
    gates = cls.gates or {}
    reasons: list[str] = []
    if gates.get("cache_boundary"):
        for s in samples:
            ok, reason = protocol.gate_cache_boundary(s, state, spec.slack)
            if not ok:
                reasons.append(f"cache_boundary: {reason}")
                break
    if gates.get("engagement"):
        for s in samples:
            ok, reason = protocol.gate_engagement(
                s, spec.engagement_expected or {})
            if not ok:
                reasons.append(f"engagement: {reason}")
                break
    if gates.get("contention"):
        receipt = contention_for(args, target, _payload(run, spec, 0))
        ok, reason = protocol.gate_contention(receipt, cls)
        if not ok:
            reasons.append(f"contention: {reason}")
        spec._contention_receipt = receipt
    if gates.get("correctness") and (spec.correctness is not None
                                     or spec.reference_sha256 is not None):
        for s in samples:
            ok, reason = protocol.gate_correctness(
                s, spec.reference_sha256, agreement=spec.correctness)
            if not ok:
                reasons.append(f"correctness: {reason}")
                break
    return reasons


def run_exec(run, workload, target, args, spec: ExecSpec, *,
             seed_cell=None, clear_first=False, retry_on_miss=False,
             seed_group=None, seed_registry=None):
    """Execute one cell: establish cache state, send streams, gate, build Cell.

    ``seed_cell``: payload dict sent once as kind="seed" BEFORE the measured
    request(s) (warm/partial establishment). ``clear_first``: clear the
    target cache before seeding. ``retry_on_miss``: for warm single-stream
    cells, re-seed and resend once when the cache-boundary gate fails
    (eviction retry; recorded in cell_json, never hidden).
    ``seed_group``/``seed_registry``: shared-seed dedupe — cells whose seed
    prompt (sha256) is already registered under ``seed_group`` skip the seed
    request and record a ``{"reused": True}`` seed receipt; the eviction
    retry always re-seeds for real and refreshes the registry.

    Returns ``(Cell, [Sample])`` — measured samples only (seeds are receipts).
    """
    cls = resolve_class(workload)
    state = spec.cache_state or spec.plan.cache_state
    receipts: dict = {}
    if clear_first:
        receipts["clear"] = cold_clear(target)
    if seed_cell is not None:
        group = seed_group or f"{run.run_id}:{spec.plan.cell_id}"
        seed_sha = provenance.sha256_text(str(seed_cell.get("prompt") or ""))
        if seed_registry is not None and seed_registry.get(group) == seed_sha:
            receipts["seed"] = {"seeded": True, "group": group, "reused": True}
        else:
            receipts["seed"] = _seed(target, seed_cell)
            if seed_registry is not None and receipts["seed"].get("seeded"):
                seed_registry[group] = seed_sha
    samples: list = []
    if spec.streams <= 1:
        samples.append(_send_one(run, target, spec, 0))
    else:
        with ThreadPoolExecutor(max_workers=spec.streams) as ex:
            futs = [ex.submit(_send_one, run, target, spec, i)
                    for i in range(spec.streams)]
            samples = [f.result() for f in futs]
    _join_authoritative_timings(target, samples)
    if (retry_on_miss and spec.streams == 1
            and (spec.cache_state or spec.plan.cache_state) == "warm"
            and seed_cell is not None):
        ok, reason = protocol.gate_cache_boundary(samples[0], state, spec.slack)
        if not ok:
            receipts["cache_retry"] = {"from": reason}
            receipts["seed2"] = _seed(target, seed_cell)
            if (seed_registry is not None
                    and receipts["seed2"].get("seeded")):
                seed_registry[group] = seed_sha
            samples[0] = _send_one(run, target, spec, 0)
            _join_authoritative_timings(target, samples)

    invalid_reason = None
    skip_reason = None
    if spec.apply_gates:
        reasons = _gate_failures(run, cls, target, args, spec, samples, state)
        if (state == "warm" and samples
                and all(protocol.warm_reuse_unreachable(s, spec.slack)
                        for s in samples)
                and all(r.startswith("cache_boundary:") for r in reasons)):
            # Not measurable at this engine's cache granularity: excluded
            # with a receipt rather than invalidating the whole run.
            skip_reason = (
                f"warm reuse unreachable: cached=0, prompt_tokens="
                f"{samples[0].prompt_tokens} within engine slack={spec.slack}")
            reasons = []
        if reasons:
            invalid_reason = "; ".join(reasons)

    cell_json = {
        "plan": dataclasses.asdict(spec.plan),
        "fixture_id": spec.plan.fixture_id,
        "prompt_sha256": [provenance.sha256_text(p)
                          for p in spec.prompts if p is not None],
        "receipts": receipts,
        "gates": {"cache_state": state, "slack": spec.slack,
                  "expected_engagement": spec.engagement_expected or {}},
    }
    cr = getattr(spec, "_contention_receipt", None)
    if cr is not None:
        cell_json["contention"] = (cr.to_dict()
                                   if hasattr(cr, "to_dict")
                                   else cr if isinstance(cr, dict)
                                   else str(cr))
    if skip_reason:
        cell_json["skip_reason"] = skip_reason
    if spec.extra:
        cell_json.update({k: v for k, v in spec.extra.items()
                          if k not in cell_json})
    cell = Cell(
        run_id=run.run_id, cell_id=spec.plan.cell_id, arm=spec.plan.arm,
        cache_state=state, context_bucket=spec.plan.context_bucket,
        output_target=spec.output_target or spec.plan.output_target,
        concurrency=spec.streams, order_seed=spec.plan.order_seed,
        rep_index=spec.plan.rep_index, is_warmup=spec.plan.is_warmup,
        verdict=("invalid" if invalid_reason
                 else "not-run" if skip_reason else "valid"),
        invalid_reason=invalid_reason, cell_json=cell_json)
    return cell, samples


def skipped_cell(plan, *, cache_state, reason, receipts, extra=None) -> Cell:
    """A cell never dispatched (memory-priced skip): verdict "not-run" +
    auditable receipt. Never silently dropped."""
    cell_json = {"plan": dataclasses.asdict(plan), "receipts": receipts,
                 "skip_reason": reason}
    if extra:
        cell_json.update(extra)
    return Cell(
        run_id=None, cell_id=plan.cell_id, arm=plan.arm,
        cache_state=cache_state or "unknown",
        context_bucket=plan.context_bucket,
        output_target=plan.output_target, concurrency=plan.concurrency,
        order_seed=plan.order_seed, rep_index=plan.rep_index,
        is_warmup=plan.is_warmup, verdict="not-run",
        invalid_reason=None, cell_json=cell_json)


def memory_pricing(cell_estimate_gb, budget_gb, free_gb, reserve_gb=0.0):
    """Pre-dispatch memory pricing -> (skip: bool, receipt: dict).

    Unpriced cells (no budget or free observation) skip fail-closed with an
    auditable receipt; priced cells go through contention.memory_priced_skip
    with the reserve subtracted from free.
    """
    if budget_gb is None or free_gb is None or cell_estimate_gb is None:
        return True, {"cell_estimate_gb": cell_estimate_gb,
                      "budget_gb": budget_gb, "free_gb": free_gb,
                      "reserve_gb": reserve_gb, "skip": True,
                      "reason": "unpriced cell (fail-closed)"}
    skip, receipt = memory_priced_skip(
        float(cell_estimate_gb), float(budget_gb),
        float(free_gb) - float(reserve_gb or 0.0))
    receipt["reserve_gb"] = float(reserve_gb or 0.0)
    return skip, receipt


# ---------------------------------------------------------------------------
# aggregate math (concurrency-style stream cells)
# ---------------------------------------------------------------------------

def _epoch_ms(iso: str):
    if not iso:
        return None
    text = str(iso)
    try:
        parsed = dt.datetime.strptime(
            text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)
        return parsed.timestamp() * 1000.0
    except ValueError:
        pass
    try:
        parsed = dt.datetime.fromisoformat(text.replace("Z", "+00:00"))
        return parsed.timestamp() * 1000.0
    except ValueError:
        return None


def stream_window_ms(sample):
    """(start_ms, end_ms) for one stream: adapter-provided millisecond
    window wins; else started_utc + total_ms."""
    cj = getattr(sample, "client_json", None) or {}
    start, end = cj.get("window_start_ms"), cj.get("window_end_ms")
    if start is not None and end is not None:
        return float(start), float(end)
    start = _epoch_ms(getattr(sample, "started_utc", None))
    if start is None or getattr(sample, "total_ms", None) is None:
        return None
    return start, start + float(sample.total_ms)


def aggregate_streams(samples) -> dict:
    """Aggregate vs per-stream view of one concurrent cell."""
    windows = [stream_window_ms(s) for s in samples]
    complete = all(w is not None for w in windows) and bool(windows)
    union = timing.union_wall_ms([w for w in windows if w]) if complete else None
    tokens = sum(int(getattr(s, "completion_tokens", 0) or 0) for s in samples)
    return {
        "streams": len(samples),
        "output_tokens_total": tokens,
        "union_wall_ms": union,
        "aggregate_output_tps": (timing.aggregate_output_tps(tokens, union)
                                 if complete else None),
        "per_stream_decode_tps": [getattr(s, "decode_tps", None)
                                  for s in samples],
    }


# ---------------------------------------------------------------------------
# finalize + write
# ---------------------------------------------------------------------------

def _write_receipt(run, cells, extras) -> None:
    receipt = {
        "schema_id": "benchlib.receipt.v2",
        "run_id": run.run_id,
        "manifest_sha256": run.manifest_sha256,
        "verdict": run.verdict,
        "generated_utc": utc_now(),
        "cells": [{"cell_id": c.cell_id, "arm": c.arm,
                   "verdict": c.verdict, "invalid_reason": c.invalid_reason,
                   "is_warmup": bool(c.is_warmup)} for c in cells],
    }
    if extras:
        receipt.update(extras)
    path = Path(run.receipt_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(provenance.canonical_json(receipt) + "\n",
                    encoding="utf-8")


def finish_run(store, run, cells, samples, *, receipt_extras=None) -> Run:
    """Stamp the verdict (protocol.finalize), write cells+samples+run.

    Rows are written after verdicts are known; run row last, so a run row
    implies a completed run. If every measured cell was skipped before
    dispatch, the run verdict is "not-run" (not a spurious "valid").
    """
    completeness, missing = provenance.validate_provenance(run.to_json())
    run.provenance_completeness = completeness
    run.notes = [note for note in run.notes
                 if not note.startswith("provenance-missing:")]
    run.notes.extend(f"provenance-missing:{field}" for field in missing)
    measured = [c for c in cells if not c.is_warmup]
    if not measured:
        run.verdict = "not-run"
    elif all(c.verdict == "not-run" for c in measured):
        run.verdict = "not-run"
    else:
        run.verdict = protocol.finalize(run, cells)
    for c in cells:
        c.run_id = run.run_id
    for s in samples:
        s.run_id = run.run_id
    store.write_cells(run.run_id, cells)
    store.write_samples(run.run_id, samples)
    store.write_run(run)
    if run.receipt_path:
        _write_receipt(run, cells, receipt_extras)
    return run


def _write_receipt(run, cells, extras) -> None:
    receipt = {
        "schema_id": "benchlib.receipt.v2",
        "run_id": run.run_id,
        "manifest_sha256": run.manifest_sha256,
        "verdict": run.verdict,
        "generated_utc": utc_now(),
        "settings": run.settings,
        "settings_source": run.settings_source,
        "cells": [{"cell_id": c.cell_id, "arm": c.arm,
                   "verdict": c.verdict, "invalid_reason": c.invalid_reason,
                   "is_warmup": bool(c.is_warmup)} for c in cells],
    }
    if extras:
        receipt.update(extras)
    path = Path(run.receipt_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(provenance.canonical_json(receipt) + "\n",
                    encoding="utf-8")


def plan_workload(workload, arms, cache_states, context_buckets,
                  reps, seed, purpose=None) -> list:
    """plan_cells with the single-arm carve-out: pairing is meaningless for
    one arm, so it degrades to "none" instead of erroring (A/B still gets
    ABBA / order-balanced from the class manifest).

    ``purpose`` selects the repetition minimum (protocol.reps_policy):
    confirm-grade purposes owe the class minimum, a declared
    screen/exploratory run may plan fewer. Pairing and warmup rules do not
    depend on it."""
    cls = resolve_class(workload)
    canonical = {"warm-prefix": "warm", "partial-prefix": "partial",
                 "warm": "warm", "cold": "cold", "partial": "partial"}
    cache_states = [canonical.get(str(s), str(s)) for s in cache_states]
    arms = [str(a) for a in arms]
    if not arms:
        raise ValueError("plan_workload: at least one arm required")
    for b in context_buckets:
        bucket_tokens(b)  # validate label
    cls_for_plan = cls
    if len(arms) < 2 and cls.pairing != "none":
        cls_for_plan = dataclasses.replace(cls, pairing="none")
    return protocol.plan_cells(cls_for_plan, arms, list(cache_states),
                               list(context_buckets), int(reps), int(seed),
                               purpose=purpose)
