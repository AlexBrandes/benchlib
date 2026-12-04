"""benchlib.workloads.spec_decode — speculative-decode arms (serial /
MTP / DFlash / PLD), engaged-window measurement.

Protocol (design doc §5 + contract):

* **Engaged-mode receipt is mandatory.** Every cell declares its arm in
  the payload (``arm_mode``; serial = control) and the class's engagement
  gate fails closed unless the sample's engagement_json confirms the
  expected mode — ``{"spec_mode": "<arm>"}`` for speculative arms,
  ``{"spec_mode": "off"}`` for the serial control (an engaged control is
  a contaminated A/B, an unconfirmed arm is an unmeasured arm). Mode is
  read from engine receipts (server log/health), never assumed from
  launch env.
* **In-window cells.** A group = one (context bucket, rep, content kind)
  slot; every arm runs one cell inside the group back-to-back with the
  identical salted prompt (same salt across arms ⇒ byte-identical
  prompts), so arm deltas are paired inside one thermal/contention
  window. Cache state is warm: each cell seeds the full prompt first
  (eviction retries are recorded, never hidden).
* **Token-agreement co-check.** At temperature 0 the outputs of every
  speculative arm must equal the serial arm's output byte-for-byte in
  the same group (``output_sha256`` equality via
  ``protocol.gate_correctness``); disagreement marks the arm's cell
  INVALID. Without a serial arm in the group the co-check is
  unverifiable ⇒ fail closed. At temperature > 0 it is recorded
  informationally only.
* **Paired vs serial.** Per (bucket, content kind), per candidate arm,
  the per-rep decode_tps series (valid measured cells only) is compared
  against the serial series with ``stats.paired_stats`` (compare_1k
  method); the result lands in the receipt under ``paired_vs_serial``
  keyed bucket → kind → arm.

API: ``WORKLOAD``, ``Options``, ``run(workload, target, store, args) -> Run``.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

from benchlib.core import fixtures as fixtures_mod
from benchlib.core import protocol, stats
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
    SPECMIX_KINDS,
    specmix_fixture,
    specmix_payload,
    specmix_pools,
)

WORKLOAD = protocol.SPEC_DECODE

ARMS = ["serial", "mtp", "dflash", "pld"]

#: Content kinds for the acceptance matrix; each kind pairs against the
#: serial control inside its own groups. The specmix kinds (reasoning,
#: code, structured, prose) are chat requests from the specmix corpus whose
#: natural next output is that kind (benchlib.corpus.specmix). Legacy kinds
#: read default tiers: ``docqa`` (tiled real prose), ``coding``
#: (real-traffic coding prompts), ``json`` (requires a ``json`` tier).
KIND_TO_TIER = {**{k: f"specmix-{k}" for k in SPECMIX_KINDS},
                "docqa": "docqa", "coding": "coding", "json": "json"}

#: Content kinds measured by default (the specmix kinds).
DEFAULT_CONTENT_KINDS = list(SPECMIX_KINDS)

__all__ = ["WORKLOAD", "Options", "ARMS", "run", "KIND_TO_TIER",
           "DEFAULT_CONTENT_KINDS"]


@dataclass
class Options(OptionsBase):
    """Run knobs. arms: subset/order of {serial,mtp,dflash,pld} (or custom
    labels — serial_arm names which label is the control). content_kinds:
    acceptance-matrix content kinds (default prose+code; see KIND_TO_TIER)."""
    arms: list | None = None
    contexts: list | None = None
    content_kinds: list | None = None
    output_target: int = 512
    serial_arm: str | None = None


def _mark_invalid(cell, reason: str) -> None:
    cell.verdict = "invalid"
    cell.invalid_reason = (f"{cell.invalid_reason}; {reason}"
                           if cell.invalid_reason else reason)


def _group_key(plan):
    return (plan.context_bucket, int(plan.rep_index), bool(plan.is_warmup))


def _launch_arms(run_obj, arms, serial) -> tuple[dict | None, list | None, set]:
    """The run's captured launch settings decide which speculative arms the
    engine actually enables; a requested arm it does not launch cannot be
    measured (fail-closed)."""
    settings = run_obj.settings if isinstance(run_obj.settings, dict) else {}
    spec_settings = settings.get("spec")
    config_arms = settings.get("spec_arms")
    unavailable = ({a for a in arms if a != serial and a not in config_arms}
                   if config_arms else set())
    return spec_settings, config_arms, unavailable


def _cell_request(fixture, bucket: str, kind: str, salt: str) -> tuple[str, dict]:
    """The prompt and extra request fields for one cell."""
    if kind in SPECMIX_KINDS:
        payload = specmix_payload(fixture, salt)
        return payload["prompt"], {"messages": payload["messages"],
                                   "request_options": payload["request_options"]}
    prompt = fixtures_mod.exact_prompt(fixture, bucket_tokens(bucket),
                                       fixture.tokenizer_class, salt=salt)
    return prompt, {}


def _record_decode(series: dict, bucket: str, kind: str, arm: str, rep: int,
                   cell, ss, is_warmup: bool) -> None:
    if not is_warmup and cell.verdict == "valid" and ss and ss[0].decode_tps is not None:
        series.setdefault((bucket, kind), {}).setdefault(arm, {})[rep] = float(ss[0].decode_tps)


def _check_agreement(results: dict, serial: str, *, enforce: bool, agreement_min: float,
                     is_warmup: bool) -> None:
    """Each speculative arm's output must match the serial arm's, byte for
    byte, in the same window (greedy runs only; recorded otherwise)."""
    ref = results.get(serial)
    for arm, (cell, ss) in results.items():
        if arm == serial:
            continue
        if ref is None:
            payload = {"skipped": "no serial arm in group", "enforced": enforce}
            if enforce and not cell.is_warmup:
                _mark_invalid(cell, "token agreement unverifiable: serial arm absent "
                                    "(fail-closed)")
        else:
            ref_cell, ref_ss = ref
            ref_sha = ref_ss[0].output_sha256 if ref_ss else None
            if ref_sha:
                ok, reason = protocol.gate_correctness(ss[0], reference_sha256=ref_sha)
            else:
                ok, reason = False, "serial sample has no output_sha256"
            payload = {"reference_cell": ref_cell.cell_id, "value": 1.0 if ok else 0.0,
                       "min": agreement_min, "enforced": enforce}
            if not ok and enforce:
                _mark_invalid(cell, f"token_agreement vs serial: {reason}"
                                    f" (min={agreement_min})")
        cell.cell_json["token_agreement"] = payload


def _paired_vs_serial(series: dict, serial: str) -> dict:
    """Rep-aligned paired statistics of each arm against serial (valid cells)."""
    paired: dict = {}
    for (bucket, kind), by_arm in series.items():
        serial_pts = by_arm.get(serial, {})
        paired.setdefault(bucket, {}).setdefault(kind, {})
        for arm, pts in by_arm.items():
            common = sorted(set(serial_pts) & set(pts))
            if arm == serial or len(common) < 2:
                continue
            paired[bucket][kind][arm] = stats.paired_stats(
                [serial_pts[r] for r in common], [pts[r] for r in common])
    return paired


def run(workload, target, store, args) -> Run:
    """Run the spec-decode engaged-window cells; returns the finalized Run."""
    cls = resolve_class(workload)
    arms = [str(a) for a in (opt(args, "arms", "arm") or ARMS)]
    serial = str(opt(args, "serial_arm", default="serial"))
    prof = resolve_profile(args, cls)
    buckets = prof.buckets
    kinds = [str(k) for k in (opt(args, "content_kinds") or DEFAULT_CONTENT_KINDS)]
    for k in kinds:
        if k not in KIND_TO_TIER:
            raise ValueError(f"unknown content kind {k!r}; available: "
                             f"{sorted(KIND_TO_TIER)} (build the tier into the corpus)")
    purpose = run_purpose(args)
    # default reps stay the class minimum for every purpose, screen included
    reps = int(opt(args, "reps", default=cls.min_reps_per_arm))
    seed = int(opt(args, "seed", default=20260923))
    temp = float(opt(args, "temperature", default=0.0))
    out_target = prof.output_target
    corpus_id = opt(args, "corpus_id", default="default")
    agreement_min = float(cls.slos.get("token_agreement_vs_serial", 1.0))

    legacy = [k for k in kinds if k not in SPECMIX_KINDS]
    mix = [k for k in kinds if k in SPECMIX_KINDS]
    fx_by_key = {}
    if legacy:
        corpus = load_fixtures(corpus_id, store)
        for k in legacy:
            for b in buckets:
                fx_by_key[(b, k)] = select_fixture(corpus, b, KIND_TO_TIER[k])
    pools = specmix_pools(store, buckets, mix) if mix else {}

    def fixture_for(bucket, kind, rep_index):
        if kind in SPECMIX_KINDS:
            return specmix_fixture(pools, bucket, kind, rep_index)
        return fx_by_key[(bucket, kind)]

    plans, kind_of = [], {}
    for k in kinds:
        for p in plan_workload(cls, arms, ["warm"], buckets, reps, seed, purpose=purpose):
            np = dataclasses.replace(
                p, cell_id=f"{p.cell_id}.{k}",
                fixture_id=fixture_for(p.context_bucket, k, p.rep_index).fixture_id)
            plans.append(np)
            kind_of[np.cell_id] = k
    fx_used = list(fx_by_key.values()) + [f for pool in pools.values() for f in pool]

    run_obj = make_run(
        cls, target, args, arms=arms, cache_states=["warm"],
        context_buckets=buckets, concurrency=1, temperature=temp, seed=seed,
        corpus_id=corpus_id,
        fixtures_used=list({f.fixture_id: f for f in fx_used}.values()),
        output_target=out_target, purpose=purpose)
    if dry_run_plan(cls, run_obj, args, prof=prof, plans=plans, arms=arms,
                    reps=reps, seed=seed, corpus_id=corpus_id, content_kinds=kinds):
        return run_obj
    begin_run(cls, run_obj, args, arms=arms, plans=plans, reps=reps, seed=seed)
    spec_settings, config_arms, unavailable_arms = _launch_arms(run_obj, arms, serial)

    # In-window groups, in schedule order: each group closes with its
    # token-agreement check against the serial arm.
    groups: dict = {}
    for p in plans:
        groups.setdefault((*_group_key(p), kind_of[p.cell_id]), []).append(p)

    cells, samples = [], []
    series: dict = {}   # (bucket, kind) -> arm -> {rep: decode_tps}, valid cells
    enforce = (temp == 0.0)
    slack = int(getattr(target, "cache_state_slack", 0) or 0)
    for (bucket, rep, is_warmup, kind), g_plans in groups.items():
        results = {}
        # The salt is identical across the arms of a group, so their prompt
        # bytes match and the output-agreement check is meaningful.
        salt = f"{run_obj.run_id}:{bucket}:{'w' if is_warmup else 'r'}{rep}:{kind}"
        prompt, request = _cell_request(fixture_for(bucket, kind, rep), bucket, kind, salt)
        for plan in g_plans:
            seed_cell = {
                "run_id": run_obj.run_id, "cell_id": plan.cell_id,
                "arm": plan.arm, "arm_mode": plan.arm,
                "cache_state": "warm", "context_bucket": bucket,
                "bucket_tokens": bucket_tokens(bucket), "output_target": out_target,
                "concurrency": 1, "rep_index": rep, "is_warmup": is_warmup,
                "order_seed": plan.order_seed, "fixture_id": plan.fixture_id,
                "prompt": prompt, "temperature": temp,
                "seed": plan.order_seed, "salt": salt, "kind": "seed",
                "content_kind": kind, **request,
            }
            spec = ExecSpec(
                plan=plan, prompts=[prompt], cache_state="warm", streams=1,
                salts=[salt], slack=slack,
                engagement_expected={"spec_mode": "off" if plan.arm == serial else plan.arm},
                temperature=temp, output_target=out_target,
                extra={"arm_mode": plan.arm, "content_kind": kind, **request})
            cell, ss = run_exec(run_obj, cls, target, args, spec,
                                seed_cell=seed_cell, retry_on_miss=True)
            results[plan.arm] = (cell, ss)
            cells.append(cell)
            samples.extend(ss)
            if plan.arm in unavailable_arms and not cell.is_warmup and cell.verdict == "valid":
                _mark_invalid(cell, f"spec arm {plan.arm!r} not present in engine "
                                    f"launch config (spec_arms={config_arms}; fail-closed)")
        _check_agreement(results, serial, enforce=enforce, agreement_min=agreement_min,
                         is_warmup=is_warmup)
        for arm, (cell, ss) in results.items():
            _record_decode(series, bucket, kind, arm, rep, cell, ss, is_warmup)

    finish_run(store, run_obj, cells, samples, receipt_extras={
        "workload": cls.id,
        "arms": arms,
        "serial_arm": serial,
        "content_kinds": kinds,
        "profile": prof.name,
        "profile_overridden": prof.overridden,
        "agreement_enforced": enforce,
        "token_agreement_min": agreement_min,
        "spec_settings": spec_settings,
        "spec_arms_from_launch": config_arms,
        "unavailable_spec_arms": sorted(unavailable_arms) or None,
        "paired_vs_serial": _paired_vs_serial(series, serial),
    })
    return run_obj
