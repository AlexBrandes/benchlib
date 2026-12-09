"""benchlib core.protocol — workload-class manifests, cell plans, fail-closed gates.

Design principles (design doc §3/§5):
* Every workload class is a versioned manifest carrying phases, pairing,
  reps, cache states, context buckets, SLOs, gates, a PREDECLARED decision
  margin (declared before results are read), and stop rules.
* Cell plans are deterministic from (class, arms, states, buckets, reps,
  seed): same seed ⇒ same plan. Schedules are ABBA / order-balanced so no
  arm is systematically first; warmups are emitted first and excluded from
  measurement by finalize().
* Repetition minima are purpose-aware (§2 rule 4, §6): every purpose owes its
  class's ``min_reps_per_arm``, and only a declared screen/exploratory run may
  plan :data:`SCREEN_MIN_REPS`, because screens rank candidates and never
  promote. Default reps are the class minimum for every purpose — planning
  fewer is always explicit.
* Gates are pure functions returning ``(ok, reason)`` and fail CLOSED: a
  cell with unverifiable cache boundary / engagement / contention /
  correctness is INVALID — recorded, never averaged.
"""
from __future__ import annotations

from benchlib import plugins

import json
import random
from dataclasses import dataclass, field

from benchlib.core.model import PURPOSES, DecisionMargin

__all__ = [
    "WorkloadClass", "WORKLOAD_CLASSES", "CellPlan", "plan_cells",
    "gate_cache_boundary", "gate_engagement", "gate_contention",
    "gate_correctness", "gate_memory", "finalize",
    "SCREEN_PURPOSES", "SCREEN_MIN_REPS", "DEFAULT_MIN_REPS",
    "normalize_purpose", "is_screen_purpose", "class_min_reps",
    "canonical_workload", "canonical_version",
    "workload_names",
    "reps_policy", "validate_reps", "reps_inferential",
    "LADDER", "AGENT_TURNS", "CONCURRENCY", "COMPACTION",
    "SPEC_DECODE", "QUALITY_GATE", "CORRECTNESS", "MIXED",
    "SPARKDASH", "QUALITY_TRIAL", "VISION",
]

# Decision margin shared defaults: any paired gain whose bootstrap-CI lower
# bound is above zero, with no tail, quality or resource regression. There is
# no minimum effect size.
_TPS_MARGIN = DecisionMargin(
    primary_metric="decode_tps", direction="higher",
    required_delta_pct=0.0, ci_lower_pct=0.0, tail_reg_pct=5.0,
    quality_reg_pp=0.0,
)

_STOP_BASE = [
    "peer-process-in-rep-window",
    "cache-boundary-violation",
    "lease-lost-mid-run",
    "restart-detected-in-run",
    "timing-source-downgrade-to-client-mono",
]


@dataclass
class WorkloadClass:
    id: str
    version: str
    phases: list
    pairing: str                      # "ABBA" | "order-balanced" | "none"
    # confirm-grade paired reps per arm: the inferential minimum every purpose
    # except screen/exploratory must plan (NOT uniformly 4 across classes)
    min_reps_per_arm: int = 4
    warmups: int = 1
    # empty = warmup cells in every cache state; ladder warmups are
    # cold-only (the warm phase self-seeds and needs no priming warmup)
    warmup_cache_states: list = field(default_factory=list)
    slos: dict = field(default_factory=dict)
    gates: dict = field(default_factory=dict)
    decision_margin: DecisionMargin | None = None
    stop_rules: list = field(default_factory=list)
    cache_states: list = field(default_factory=list)
    context_buckets: list = field(default_factory=list)
    synthetic_only: bool = False
    profile_fixed_buckets: bool = False  # compaction probes 47k, not ladder


LADDER = WorkloadClass(
    id="ladder", version="3",
    phases=["cold", "warm-prefix"], pairing="ABBA",
    min_reps_per_arm=4, warmups=1, warmup_cache_states=["cold"],
    cache_states=["cold", "warm"],
    context_buckets=["4k", "16k", "32k", "64k"],   # standard ladder
    slos={
        "cold": {"ttft_p95_ms_max": 900000.0},          # 128k cold prefill ceiling
        "warm": {"ttft_p95_ms_max": 5000.0},
        "cache_boundary_violations_max": 0,
        "throughput_metrics": ["cold_prefill_tps", "cached_prefill_tps", "decode_tps"],
    },
    gates={"cache_boundary": True, "engagement": True, "contention": True,
           "correctness": False, "memory": False},
    decision_margin=_TPS_MARGIN,
    stop_rules=list(_STOP_BASE),
)

AGENT_TURNS = WorkloadClass(
    id="agent-turns", version="2",
    phases=["cold-prefill", "incremental"], pairing="order-balanced",
    min_reps_per_arm=4, warmups=1,
    cache_states=["cold", "warm"],
    context_buckets=["4k", "16k", "32k", "64k"],   # standard ladder
    slos={
        # real median incremental prefill observed on production traffic
        "incremental_tokens_median_typical": 111,
        "incremental": {"ttft_p95_ms_max": 1500.0},
        "cache_boundary_violations_max": 0,
    },
    gates={"cache_boundary": True, "engagement": True, "contention": True,
           "correctness": False, "memory": False},
    decision_margin=_TPS_MARGIN,
    stop_rules=list(_STOP_BASE),
)

CONCURRENCY = WorkloadClass(
    id="concurrency", version="3",
    phases=["cold"], pairing="order-balanced",
    min_reps_per_arm=4, warmups=0,     # staged escalation: no warmup cells
    cache_states=["cold"],
    context_buckets=["4k", "16k", "32k", "64k"],   # standard ladder
    slos={
        "memory_reserve_gb": 8.0,          # ds4 session-bench reserve
        "aggregate_metric": "aggregate_output_tps",   # union-wall denominator
        "per_stream_metric": "decode_tps",
        # staged-escalation declared stop (methodology §3): each new lane
        # dispatches as a probe (1 rep per arm, no warmup); saturation =
        # aggregate gain below max AND tail worsening at or above min
        # → stop probing that bucket's ladder, report stopping level +
        # greatest passing level with raw evidence.
        "saturation_agg_gain_pct_max": 5.0,
        "saturation_tail_worse_pct_min": 10.0,
    },
    gates={"cache_boundary": True, "engagement": True, "contention": True,
           "correctness": False, "memory": True},
    decision_margin=DecisionMargin(
        primary_metric="aggregate_output_tps", direction="higher",
        required_delta_pct=0.0, ci_lower_pct=0.0, tail_reg_pct=5.0,
        quality_reg_pp=0.0),
    stop_rules=list(_STOP_BASE)
               + ["memory-priced-grid-exhausted", "saturation"],
)

COMPACTION = WorkloadClass(
    id="compaction", version="2",
    phases=["partial-prefix"], pairing="ABBA",
    min_reps_per_arm=4, warmups=1,
    cache_states=["partial"],
    context_buckets=["47k"],
    profile_fixed_buckets=True,
    slos={
        "re_prefill_tokens_target": 47000,   # observed compaction size
        "traffic_share_observed": 0.024,
    },
    gates={"cache_boundary": True, "engagement": True, "contention": True,
           "correctness": False, "memory": False},
    decision_margin=DecisionMargin(
        primary_metric="cached_prefill_tps", direction="higher",
        required_delta_pct=0.0, ci_lower_pct=0.0, tail_reg_pct=5.0,
        quality_reg_pp=0.0),
    stop_rules=list(_STOP_BASE),
)

SPEC_DECODE = WorkloadClass(
    # Default content matrix: the specmix kinds (reasoning, code, structured,
    # prose); docqa and coding are available too.
    id="spec-decode", version="3",
    phases=["engaged-window"], pairing="ABBA",
    min_reps_per_arm=4, warmups=1,
    cache_states=["warm"],
    context_buckets=["4k", "16k", "32k", "64k"],   # standard ladder
    slos={
        "token_agreement_vs_serial": 1.0,     # mandatory co-check
        "engagement_receipts_mandatory": True,  # engaged mode read from logs/health
    },
    gates={"cache_boundary": True, "engagement": True, "contention": True,
           "correctness": True, "memory": False},
    decision_margin=_TPS_MARGIN,
    stop_rules=list(_STOP_BASE) + ["spec-mode-not-engaged-receipt"],
)

QUALITY_GATE = WorkloadClass(
    id="quality-gate", version="2",
    phases=["score"], pairing="none",
    min_reps_per_arm=4, warmups=1,
    cache_states=["unknown"],
    context_buckets=["4k", "16k", "32k", "64k"],   # standard ladder
    slos={
        "thinking_budget_policy_required": True,   # MMLU no-thinking lesson
        "scorers": ["needle-retrieval", "gsm8k", "humaneval",
                    "context-window"],
    },
    gates={"cache_boundary": False, "engagement": True, "contention": True,
           "correctness": True, "memory": True},
    decision_margin=DecisionMargin(
        primary_metric="quality_pp", direction="higher",
        required_delta_pct=0.0, ci_lower_pct=0.0, tail_reg_pct=0.0,
        quality_reg_pp=0.0),
    stop_rules=["peer-process-in-rep-window", "scorer-error", "lease-lost-mid-run"],
)

CORRECTNESS = WorkloadClass(
    # Leak phase judges only filler-dependent output (repeated rounds; run-to-run
    # noise is recorded, not failed). Prompt logprobs of the short probes must
    # agree with the longest probe at the same offset (a graph-replay defect can
    # return finite but wrong logprobs). Answer and reasoning channels are
    # compared independently; an empty generation cannot pass agreement.
    # Residue copies honor the reasoning budget and need a visible answer;
    # observed prompt lengths prove coverage.
    id="correctness", version="7",
    phases=["short-prompt", "agreement", "leak", "long-prompt", "residue"],
    pairing="none", min_reps_per_arm=1, warmups=0, cache_states=["unknown"],
    context_buckets=[],
    slos={"short_prompt_lengths": "2-16,24,32,64",
          "first_position_acceptance_min_ratio": 0.8,
          # Harmless numerics changes diverged early on 6-31% of short probes
          # in our measurements, corruption on 81-100%.
          "early_divergence_max_fraction": 0.5,
          "prompt_logprob_prefix_mean_max_nats": 1.0,
          "prompt_logprob_prefix_abs_max_nats": 3.0,
          # --weights-change (a requantized model): greedy agreement with the
          # reference is reported, not gated, since different weights pick
          # different but equally good tokens. Gated instead: the NLL of the
          # fixed short-probe paragraph within this ratio of the reference's.
          "weights_change_nll_max_ratio": 1.05},
    gates={"cache_boundary": False, "engagement": True, "contention": True,
           "correctness": True, "memory": False},
    decision_margin=DecisionMargin(
        primary_metric="correctness", direction="higher",
        required_delta_pct=0.0, ci_lower_pct=0.0, tail_reg_pct=0.0,
        quality_reg_pp=0.0),
    stop_rules=["peer-process-in-rep-window", "lease-lost-mid-run"],
)

MIXED = WorkloadClass(
    # Reference cells with no background streams and per-cell SLOs, gated by
    # ``compare --gate`` (mixed.slo_compare). Optional --temperature/--top-p
    # sampling; per-stream-count speculative acceptance over a steady
    # pre-arrival window is gated in-run and across runs.
    id="mixed", version="3",
    phases=["mixed"], pairing="none",
    min_reps_per_arm=3, warmups=0, cache_states=["cold"],
    context_buckets=["16k", "64k"],
    slos={"metrics": ["arrival_ttft_ms", "bg_window_p95_gap_ms",
                      "bg_window_max_gap_ms", "bg_steps_per_window_s",
                      "bg_acceptance_rate"],
          "timing": "client-stream (compare arms of one machine; SLO-gated)",
          # A long arrival may wait at most 2x its solo TTFT behind running
          # streams; a running stream may stall at most 400 ms (p95) for it.
          "ttft_ratio_max": 2.0, "stall_p95_max_ms": 400.0,
          # Concurrent decode may not collapse speculation: N >= 2 keeps at
          # least half the N = 1 acceptance, and a
          # candidate keeps at least 0.8x the baseline's per cell (the same
          # ratio correctness applies to first-position acceptance).
          "acceptance_ratio_min": 0.5, "acceptance_regression_min": 0.8},
    gates={"cache_boundary": False, "engagement": False, "contention": False,
           "correctness": False, "memory": False},
    decision_margin=DecisionMargin(
        primary_metric="bg_window_p95_gap_ms", direction="lower",
        required_delta_pct=0.0, ci_lower_pct=0.0, tail_reg_pct=5.0,
        quality_reg_pp=0.0),
    stop_rules=["lease-lost-mid-run"],
)

SPARKDASH = WorkloadClass(
    # sparkDash 3e6d4ef decode + prefill protocol, measured on
    # the engine endpoint; plus a decode-at-depth table (benchlib addition). The
    # publication headline; promotion claims stay with paired confirm runs.
    id="sparkdash", version="1",
    phases=["decode", "prefill", "depth-decode"], pairing="none",
    min_reps_per_arm=1, warmups=0, cache_states=["cold"],
    context_buckets=["4k", "8k", "16k", "32k", "64k", "128k"],
    slos={"metrics": ["aggregate_decode_tps", "mean_decode_tps", "mean_ttft_ms",
                      "prefill_tps", "depth_decode_tps"],
          "timing": "client-stream (sparkDash method, engine endpoint)"},
    gates={"cache_boundary": False, "engagement": False, "contention": False,
           "correctness": False, "memory": False},
    decision_margin=DecisionMargin(
        primary_metric="decode_tps", direction="higher",
        required_delta_pct=0.0, ci_lower_pct=0.0, tail_reg_pct=5.0,
        quality_reg_pp=0.0),
    stop_rules=["lease-lost-mid-run"],
)

QUALITY_TRIAL = WorkloadClass(
    # Pairs are per item (same prompt, seed and sampling in both arms), so
    # class-level rep pairing does not apply: min_reps_per_arm=1 is the one
    # pass per arm each pair owes; the sample size is frozen by
    # `benchlib trial plan`, not by reps.
    id="quality-trial", version="1",
    phases=["paired-generation"], pairing="paired",
    min_reps_per_arm=1, warmups=0, cache_states=["unknown"],
    context_buckets=[],
    slos={"pairing": "identical prompt/seed/sampling across arms",
          "denominator": "fixed registered inventory, never conditioned "
                         "on completion",
          "scorers": "numeric, python_tests, json_object, "
                     "controlled_summary (deterministic, suite-hashed)"},
    gates={"cache_boundary": False, "engagement": False, "contention": False,
           "correctness": False, "memory": False},
    decision_margin=DecisionMargin(
        primary_metric="pair_pass_rate", direction="higher",
        required_delta_pct=0.0, ci_lower_pct=0.0, tail_reg_pct=0.0,
        quality_reg_pp=0.0),
    stop_rules=["lease-lost-mid-run", "trial-envelope-expired"],
)

VISION = WorkloadClass(
    # Seven pinned cases (corpus ``vision``): a text control, three single
    # images (64x64 to 4000x3000), two images in one message and two 4 s MP4
    # videos; greedy, thinking off, 300 tokens. A case passes when its visible
    # reply contains every expected string (case-insensitive; an entry may be a
    # list of alternatives). A failed case is an invalid cell, so the run is
    # valid only when every case passes. Per-model modality profiles:
    # ``benchlib.workloads.vision.MODEL_PROFILES``.
    id="vision", version="2",
    phases=["probe"], pairing="none",
    min_reps_per_arm=1, warmups=0, cache_states=["unknown"],
    context_buckets=[],
    slos={"cases": 7, "modalities": ["text", "image", "multi-image", "video"],
          "max_tokens": 300, "pass_rule": "every case passes"},
    gates={"cache_boundary": False, "engagement": True, "contention": True,
           "correctness": True, "memory": False},
    decision_margin=DecisionMargin(
        primary_metric="correctness", direction="higher",
        required_delta_pct=0.0, ci_lower_pct=0.0, tail_reg_pct=0.0,
        quality_reg_pp=0.0),
    stop_rules=["peer-process-in-rep-window", "lease-lost-mid-run"],
)

def canonical_workload(name: str | None) -> str | None:
    """The class id for ``name``, which may be another name a plugin
    registered for it (``WORKLOAD_ALIASES``)."""
    return plugins.merged("WORKLOAD_ALIASES").get(name, name)


def canonical_version(workload: str | None, version: str | None) -> str | None:
    """The version string for a recorded (class, version); plugins may map
    other version strings (``VERSION_ALIASES``)."""
    workload = canonical_workload(workload)
    return plugins.merged("VERSION_ALIASES").get((workload, version), version)


def workload_names(name: str) -> list[str]:
    """Every name a class answers to (its id first)."""
    current = canonical_workload(name)
    return [current] + sorted(k for k, v in plugins.merged("WORKLOAD_ALIASES").items()
                              if v == current)


WORKLOAD_CLASSES = {c.id: c for c in [
    LADDER, AGENT_TURNS, CONCURRENCY, COMPACTION,
    SPEC_DECODE, QUALITY_GATE, CORRECTNESS, MIXED, SPARKDASH,
    QUALITY_TRIAL, VISION,
]}

# --------------------------------------------------------------------------
# repetition policy (METHODOLOGY §2 rule 4, §6)
# --------------------------------------------------------------------------

#: Purposes whose runs rank candidates but never back a promotion (§6.2
#: rule 5). Declared once so the planner, the ``compare --gate`` gate and
#: the docs cannot drift apart.
SCREEN_PURPOSES = ("screen", "exploratory")

#: An explicitly requested screen/exploratory run may plan this many reps:
#: it ranks candidates and is never read as evidence of a gain, so paying
#: for more repetitions is a cost decision, not an integrity rule
#: (METHODOLOGY §6). Every other purpose keeps the class
#: manifest's own minimum, which is NOT uniformly 4 (mixed 3,
#: correctness and sparkdash 1).
SCREEN_MIN_REPS = 1

#: Minimum for a run whose workload class is absent from the registry
#: (legacy/imported records): the standard ladder, never a lower guess.
DEFAULT_MIN_REPS = LADDER.min_reps_per_arm


def normalize_purpose(purpose) -> str:
    """The declared purpose, or the documented default (``baseline``).

    Unknown purposes fail CLOSED: a misspelt purpose would silently pick a
    different repetition minimum and mislabel the pre-registration
    manifest, and manifests are not editable after the first request.
    """
    if purpose is None:
        return "baseline"
    text = str(purpose)
    if text not in PURPOSES:
        raise ValueError(f"unknown purpose {text!r}; expected one of "
                         f"{sorted(PURPOSES)}")
    return text


def is_screen_purpose(purpose) -> bool:
    """Whether ``purpose`` ranks only (``screen`` / ``exploratory``)."""
    return normalize_purpose(purpose) in SCREEN_PURPOSES


def _class_of(workload_class) -> WorkloadClass:
    if isinstance(workload_class, WorkloadClass):
        return workload_class
    try:
        return WORKLOAD_CLASSES[canonical_workload(workload_class)]
    except (KeyError, TypeError):
        raise ValueError(f"unknown workload class {workload_class!r}") from None


def class_min_reps(workload_class) -> int:
    """The class manifest's inferential minimum (paired reps per arm).

    Falls back to :data:`DEFAULT_MIN_REPS` for an unregistered class id, so a
    legacy record is never trusted with a lower bar than the standard ladder.
    """
    cls = (workload_class if isinstance(workload_class, WorkloadClass)
           else WORKLOAD_CLASSES.get(canonical_workload(workload_class)))
    return int(cls.min_reps_per_arm) if cls is not None else DEFAULT_MIN_REPS


def reps_policy(workload_class, purpose=None) -> dict:
    """Declared repetition policy for one ``(class, purpose)`` pair.

    ``class_min_reps_per_arm`` is the class minimum from which a paired
    comparison may support a claim. A declared screen/exploratory run may
    plan down to :data:`SCREEN_MIN_REPS`; ``promotable`` says whether this
    purpose may back a promotion at all (§6.2 rule 5). Default reps stay at
    the class minimum for every purpose — planning fewer is always an
    explicit request, never the default.
    """
    cls = _class_of(workload_class)
    resolved = normalize_purpose(purpose)
    screen = resolved in SCREEN_PURPOSES
    return {
        "purpose": resolved,
        "screen": screen,
        "promotable": not screen,
        "class_min_reps_per_arm": int(cls.min_reps_per_arm),
        "min_reps_per_arm": (SCREEN_MIN_REPS if screen
                             else int(cls.min_reps_per_arm)),
        "workload_class": cls.id,
    }


def validate_reps(workload_class, reps, purpose=None) -> dict:
    """Reject a rep count the ``(class, purpose)`` pair may not plan.

    ``reps=None`` means "not explicitly requested" — the class minimum is
    then the default, so there is nothing to reject. Returns the policy on
    success, so callers record exactly what was enforced.
    """
    policy = reps_policy(workload_class, purpose)
    if reps is None:
        return policy
    try:
        reps = int(reps)
    except (TypeError, ValueError):
        raise ValueError(f"{policy['workload_class']}: reps must be an "
                         f"integer, got {reps!r}") from None
    if reps < 1:
        raise ValueError(f"{policy['workload_class']}: reps must be >= 1, "
                         f"got {reps}")
    if reps < policy["min_reps_per_arm"]:
        raise ValueError(
            f"{policy['workload_class']}: reps={reps} below "
            f"min_reps_per_arm={policy['min_reps_per_arm']} for purpose "
            f"{policy['purpose']!r}; only purposes "
            f"{list(SCREEN_PURPOSES)} may plan fewer, and they never promote")
    return policy


def reps_inferential(workload_class, reps) -> bool:
    """Whether ``reps`` reaches the class minimum, i.e. may carry an
    inferential claim (CI, significance, promotion).

    Purpose-independent on purpose: a 1-rep screen is a legitimate plan and
    still not evidence of a gain, while a 4-rep screen may be quoted as a
    ranked measurement.
    """
    try:
        reps = int(reps)
    except (TypeError, ValueError):
        return False
    return reps >= class_min_reps(workload_class)


# --------------------------------------------------------------------------
# cell plans
# --------------------------------------------------------------------------

@dataclass
class CellPlan:
    cell_id: str
    arm: str
    cache_state: str
    context_bucket: str
    output_target: int | None = None
    concurrency: int = 1
    rep_index: int = 0
    is_warmup: bool = False
    fixture_id: str | None = None
    order_seed: int | None = None


def _arm_schedule(pairing: str, arms: list, reps: int,
                  rng: random.Random) -> list[str]:
    """Round-based arm schedule: every round places each arm once ⇒ each arm
    gets exactly ``reps`` measured cells. A seed-drawn rotation makes plans
    deterministic per seed while keeping every arm on every first position
    within a full cycle of len(arms) rounds.
    """
    k = len(arms)
    if pairing == "none":
        # unpaced workloads (quality-gate): each arm's reps in one block
        return [arm for arm in arms for _ in range(reps)]
    off = rng.randrange(k)
    base = arms[off:] + arms[:off]
    slots: list[str] = []
    for r in range(reps):
        if pairing == "ABBA":
            order = base if r % 2 == 0 else list(reversed(base))
        elif pairing == "order-balanced":
            j = r % k
            order = base[j:] + base[:j]
        else:
            raise ValueError(f"unknown pairing {pairing!r}")
        slots.extend(order)
    return slots


def plan_cells(workload_class, arms, cache_states, context_buckets,
               reps: int, seed: int, purpose=None) -> list[CellPlan]:
    """Deterministic cell plan: warmups first, then an order-balanced
    ABBA schedule of ``reps`` measured cells per (arm, cache_state, bucket).
    Warmup cells are emitted only for the class's ``warmup_cache_states``
    (empty manifest field = every requested cache state).
    Same inputs ⇒ byte-identical plan list. ``reps`` below the purpose-aware
    minimum is rejected (protocol is mandatory, not advisory): every purpose
    owes its class's ``min_reps_per_arm``, except a declared
    screen/exploratory run, which may plan :data:`SCREEN_MIN_REPS` because it
    ranks candidates instead of backing a claim. ``purpose`` is recorded
    honestly in the manifest and never changes warmup or pairing rules.
    """
    cls = (WORKLOAD_CLASSES[canonical_workload(workload_class)]
           if isinstance(workload_class, str) else workload_class)
    arms = list(arms)
    if not arms:
        raise ValueError("plan_cells: at least one arm required")
    if cls.pairing != "none" and len(arms) < 2:
        raise ValueError(f"plan_cells: pairing {cls.pairing!r} needs >=2 arms")
    if reps < 1:
        raise ValueError("plan_cells: reps must be >= 1")
    validate_reps(cls, reps, purpose)
    rng = random.Random(seed)
    plans: list[CellPlan] = []
    if (cls.warmup_cache_states
            and not set(cls.warmup_cache_states) <= set(cls.cache_states)):
        raise ValueError(
            f"{cls.id}: warmup_cache_states must be a subset of "
            f"cache_states, got {cls.warmup_cache_states}")
    warm_states = (set(cls.warmup_cache_states or cache_states)
                   if cls.warmups > 0 else set())
    for cache_state in cache_states:
        for bucket in context_buckets:
            for arm in arms:                      # warmup first, per arm
                if cache_state not in warm_states:
                    continue
                plans.append(CellPlan(
                    cell_id=f"{arm}.{cache_state}.{bucket}.warmup",
                    arm=arm, cache_state=cache_state, context_bucket=bucket,
                    rep_index=0, is_warmup=True, order_seed=seed))
            counts: dict[str, int] = {}
            for arm in _arm_schedule(cls.pairing, arms, reps, rng):
                counts[arm] = counts.get(arm, 0) + 1
                plans.append(CellPlan(
                    cell_id=f"{arm}.{cache_state}.{bucket}.r{counts[arm]}",
                    arm=arm, cache_state=cache_state, context_bucket=bucket,
                    rep_index=counts[arm], is_warmup=False, order_seed=seed))
    return plans


# --------------------------------------------------------------------------
# gates (pure, fail-closed)
# --------------------------------------------------------------------------

def _attr(obj, name, default=None):
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _as_dict(value):
    """engagement/correctness payloads may arrive dict- or JSON-string-shaped."""
    if value is None:
        return None
    if isinstance(value, dict):
        return value
    if isinstance(value, (str, bytes)):
        try:
            parsed = json.loads(value)
        except (ValueError, TypeError):
            return None
        return parsed if isinstance(parsed, dict) else None
    return None


def gate_cache_boundary(sample, cache_state, cache_state_slack: int = 0):
    """Boundary invariants per cache state (design doc §5):

    cold    ⇒ cached_tokens == 0
    warm    ⇒ cached_tokens >= prompt_tokens - 1 - slack
              (``cache_state_slack`` = engine-adapter-declared slack; the
              used value is RECORDED in the reason)
    partial ⇒ 0 < cached_tokens < prompt_tokens
    anything else (incl. "unknown") is unverifiable ⇒ FAIL (fail-closed).
    """
    cached = _attr(sample, "cached_tokens")
    prompt = _attr(sample, "prompt_tokens")
    if cached is None or prompt is None:
        return False, "missing cached_tokens/prompt_tokens — cache boundary unverifiable"
    cached = int(cached)
    prompt = int(prompt)
    slack = int(cache_state_slack or 0)
    if cache_state == "cold":
        if cached == 0:
            return True, "cold: cached==0"
        return False, f"cold: cached_tokens={cached} != 0"
    if cache_state == "warm":
        if cached <= 0:
            return False, "warm: cached_tokens=0 proves no prefix reuse"
        need = max(1, prompt - 1 - slack)
        if cached >= need:
            note = f"warm: cached={cached}>={need}"
            if slack > 0:
                note += f" (engine slack={slack} recorded)"
            return True, note
        return False, (f"warm: cached_tokens={cached} < prompt-1"
                       f"{f'-slack({slack})' if slack else ''}={need}")
    if cache_state == "partial":
        if 0 < cached < prompt:
            return True, f"partial: 0<cached={cached}<prompt={prompt}"
        return False, f"partial: cached={cached} not in (0,{prompt})"
    return False, f"cache state {cache_state!r} unverifiable (fail-closed)"


def warm_reuse_unreachable(sample, cache_state_slack: int = 0) -> bool:
    """A warm hit of 0 tokens on a prompt the engine-declared slack covers.

    The engine may legitimately reuse nothing: a hybrid Mamba model with
    EAGLE/MTP drops one cache block from every hit, so a prompt with one full
    block caches 0. The cell cannot measure reuse at this engine's
    granularity; it is excluded (not-run), never counted as valid. A 0-token
    hit on a longer prompt still fails the boundary gate."""
    cached = _attr(sample, "cached_tokens")
    prompt = _attr(sample, "prompt_tokens")
    slack = int(cache_state_slack or 0)
    if cached is None or prompt is None or slack <= 0:
        return False
    return int(cached) == 0 and int(prompt) - 1 <= slack


def gate_engagement(sample, expected: dict):
    """Every expected key must be PRESENT in engagement_json with a matching
    value. Missing key ⇒ fail — never assume engagement from silence."""
    engagement = _as_dict(_attr(sample, "engagement_json"))
    if engagement is None:
        return False, "no engagement_json on sample"
    for key, want in (expected or {}).items():
        if key not in engagement:
            return False, f"engagement key {key!r} missing"
        got = engagement[key]
        if got != want:
            return False, f"engagement {key!r}: got {got!r} want {want!r}"
    return True, "engagement verified"


def gate_contention(contention_receipt, workload_class):
    """Any peer process during the rep window ⇒ FAIL (recorded, never
    averaged). Missing receipt while the class requires the gate ⇒ FAIL."""
    cls = (WORKLOAD_CLASSES[canonical_workload(workload_class)]
           if isinstance(workload_class, str) else workload_class)
    gates = (_attr(cls, "gates") or {}) if cls is not None else {}
    if not gates.get("contention", True):
        return True, "contention gate not required for class"
    if contention_receipt is None:
        return False, "missing contention receipt (fail-closed)"
    peers = _attr(contention_receipt, "peer_processes")
    quiet = _attr(contention_receipt, "quiet", None)
    if peers is None and quiet is None:
        return False, "contention receipt has no peer_processes/quiet field"
    if peers:
        cmds = (_attr(contention_receipt, "extra", None) or {}).get("peer_commands") or {}
        named = [f"{p} ({cmds[str(p)]})" if str(p) in cmds else p for p in peers]
        return False, f"peer processes in rep window: {named!r}"
    if quiet is False:
        return False, "contention receipt reports not quiet"
    return True, "quiet window"


def gate_correctness(sample, reference_sha256=None, agreement=None):
    """Output-identity co-check.

    * reference_sha256: sample.output_sha256 must equal it (byte identity).
    * agreement: dict {"value": x, "min": y} (e.g. token-agreement ratio vs
      the serial arm) or a bare bool.
    No evidence at all ⇒ FAIL (fail-closed).
    """
    checks = 0
    if reference_sha256 is not None:
        got = _attr(sample, "output_sha256")
        if not got:
            return False, "no output_sha256 to compare against reference"
        if got != reference_sha256:
            return False, f"output_sha256 {got!r} != reference {reference_sha256!r}"
        checks += 1
    if agreement is not None:
        if isinstance(agreement, bool):
            if not agreement:
                return False, "agreement flag is False"
        else:
            payload = agreement if isinstance(agreement, dict) else _as_dict(agreement)
            if payload is None:
                return False, f"unparseable agreement payload {agreement!r}"
            if "agreed" in payload:
                if not payload["agreed"]:
                    return False, f"agreement.agreed is false: {payload!r}"
            else:
                value = payload.get("value", payload.get("ratio"))
                minimum = payload.get("min")
                if value is None or minimum is None:
                    return False, f"agreement needs value+min or agreed: {payload!r}"
                if float(value) < float(minimum):
                    return False, (f"agreement {value} < min {minimum}")
        checks += 1
    if checks == 0:
        correctness = _as_dict(_attr(sample, "correctness_json"))
        if correctness and correctness.get("ok") is True:
            return True, "correctness_json.ok"
        return False, "no correctness evidence (no reference, no agreement, no receipt)"
    return True, "correctness verified"


def gate_memory(cell, free_budget_gb, cell_estimate_gb) -> str:
    """Run/skip decision for memory-priced cells.

    ``free_budget_gb`` should already carry the reserve (caller subtracts
    it); the receipt for a skip is recorded by the caller via
    contention.memory_priced_skip. Returns "run" or "skip".
    """
    if cell_estimate_gb is None or free_budget_gb is None:
        return "skip"          # unpriced cell: fail-closed
    return "run" if float(cell_estimate_gb) <= float(free_budget_gb) else "skip"


def finalize(run, cells) -> str:
    """Run verdict from cell verdicts.

    * zero measured (non-warmup) cells ⇒ "not-run"
    * ANY measured cell invalid ⇒ "invalid" (iff)
    * run carries a stop receipt (run.verdict == "stop") ⇒ "stop"
    * otherwise "valid"
    """
    measured = [c for c in cells if not _attr(c, "is_warmup", False)]
    if not measured:
        return "not-run"
    invalid = [c for c in measured
               if _attr(c, "verdict") == "invalid"]
    if invalid:
        return "invalid"
    if _attr(run, "verdict") == "stop":
        return "stop"
    return "valid"
