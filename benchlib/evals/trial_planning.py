"""benchlib.evals.trial_planning — sample size and bounds for
paired non-inferiority quality trials.

The trial's two registered mechanisms:

1. **Registered bounds**: conservative,
   finite-sample Clopper–Pearson bounds on the discordant pair counts.
   For kind ``k``, ``U_k = CPupper(b_k, n_k; alpha) - CPlower(c_k, n_k;
   alpha)`` with ``b_k`` = reference-only successes and ``c_k`` =
   candidate-only successes; the aggregate is the equal-weight mean of the
   kind bounds at the aggregate tail allocation. All endpoints must meet
   their margins in one analysis; failure of non-inferiority is never
   reported as inferiority. Stdlib only (the study's simulation helpers
   used numpy and are not part of the registered rule).

2. **Prospective sample size** (policy proposal v3 §5): the planning
   formula ``n = (z_1-a + z_1-b)^2 * (pi10 + pi01) / (margin - L)^2`` per
   endpoint, where ``pi10 + pi01`` is the discordance and ``L`` the
   reference-minus-candidate loss. **Floor-only-grows**: the design-time
   basis (an assumed discordance, loss 0) fixes a planning floor; pilot
   discordance may only *increase* the frozen n — a small or zero observed
   discordance on a 60-per-kind pilot can never justify shrinking it. The
   final calculation is frozen before confirmatory dispatch. When an
   endpoint's estimated loss is at or beyond its margin, no sample size
   rescues the design and planning says so instead of printing a number.

``plan_trial(receipt, ...)`` accepts either a benchlib ``quality-trial``
receipt or the campaign's ``PILOT-RECEIPT.json`` shape (per-kind discordance
with ``hybrid_only``/``candidate_only``); ``plan_main`` is the CLI behind
``benchlib trial plan``.
"""
from __future__ import annotations

import json
import math
import sys
from statistics import NormalDist
import argparse

__all__ = ["cp_upper", "cp_lower", "kind_bound", "aggregate_bound",
           "decision", "required_n", "load_pilot_receipt", "plan_trial",
           "format_plan", "plan_main"]

#: Design-time planning basis (campaign default): the assumed discordance the
#: floor is computed at. Pilot evidence may exceed it, never undercut it.
DESIGN_DISCORDANCE = 0.16
#: Default registered margins (aggregate / per kind).
DEFAULT_MARGINS = {"aggregate": 0.02, "per_kind": 0.05}

FLOOR_RULE = ("floor-only-grows: the design-time basis (assumed discordance "
              f"{DESIGN_DISCORDANCE}, loss 0) fixes the planning floor; the "
              "pilot estimate may only raise it, never shrink it; the final "
              "n is frozen before confirmatory dispatch")


# ---------------------------------------------------------------------------
# Clopper-Pearson machinery (stdlib port of the study's stats.py)
# ---------------------------------------------------------------------------

def _betacf(a: float, b: float, x: float) -> float:
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = tiny if abs(d) < tiny else d
    d = 1.0 / d
    h = d
    for m in range(1, 400):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = tiny if abs(d) < tiny else d
        c = 1.0 + aa / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = tiny if abs(d) < tiny else d
        c = 1.0 + aa / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_front = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                 + a * math.log(x) + b * math.log1p(-x))
    front = math.exp(log_front)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def _bisect(func, target: float, lo: float, hi: float,
            tolerance: float = 1e-12, iterations: int = 200) -> float:
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        value = func(mid)
        if abs(value - target) < tolerance:
            return mid
        if value < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _check_counts(successes: int, n: int) -> None:
    for name, value in (("successes", successes), ("n", n)):
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError(f"{name} must be an integer")
    if n <= 0:
        raise ValueError("n must be positive")
    if successes < 0:
        raise ValueError("counts must be non-negative")
    if successes > n:
        raise ValueError("counts must not exceed n")


def _check_alpha(alpha) -> None:
    if not isinstance(alpha, (int, float)) or isinstance(alpha, bool):
        raise ValueError("alpha must be a number")
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError("alpha must lie strictly between 0 and 1")
    if not math.isfinite(float(alpha)):
        raise ValueError("alpha must be finite")


def cp_upper(successes: int, n: int, alpha: float) -> float:
    """One-sided Clopper-Pearson upper bound for a binomial proportion."""
    _check_counts(successes, n)
    _check_alpha(alpha)
    if successes >= n:
        return 1.0
    target = 1.0 - alpha
    return _bisect(lambda p: _betainc(successes + 1, n - successes, p),
                   target, 0.0, 1.0)


def cp_lower(successes: int, n: int, alpha: float) -> float:
    """One-sided Clopper-Pearson lower bound."""
    _check_counts(successes, n)
    _check_alpha(alpha)
    if successes <= 0:
        return 0.0
    return _bisect(lambda p: _betainc(successes, n - successes + 1, p),
                   alpha, 0.0, 1.0)


def kind_bound(b: int, c: int, n: int, alpha: float = 0.005) -> float:
    """U_k = CPupper(b) - CPlower(c); b = reference-only, c = candidate-only."""
    _check_counts(b, n)
    _check_counts(c, n)
    if b + c > n:
        raise ValueError("discordant pairs exceed the pair count")
    _check_alpha(alpha)
    return cp_upper(b, n, alpha) - cp_lower(c, n, alpha)


def aggregate_bound(counts, alpha: float = 0.00125, kinds: int = 4) -> float:
    """Equal-weight mean of the kind bounds at the aggregate tail allocation."""
    if len(counts) != kinds:
        raise ValueError(f"expected {kinds} kinds, got {len(counts)}")
    return sum(kind_bound(b, c, n, alpha) for b, c, n in counts) / kinds


def decision(counts, aggregate_margin: float = 0.02,
             kind_margin: float = 0.05,
             kind_alpha: float = 0.005,
             aggregate_alpha: float = 0.00125) -> dict:
    """All endpoints must meet their margins in one joint analysis."""
    per_kind = [kind_bound(b, c, n, kind_alpha) for b, c, n in counts]
    agg = aggregate_bound(counts, aggregate_alpha, kinds=len(counts))
    return {"per_kind": per_kind, "aggregate": agg,
            "passes_per_kind": [value <= kind_margin for value in per_kind],
            "passes_aggregate": agg <= aggregate_margin,
            "verdict": "non_inferior" if (agg <= aggregate_margin
                                          and all(v <= kind_margin
                                                  for v in per_kind))
                       else "not_established",
            "note": "failure of non-inferiority is never reported as "
                    "inferiority"}


# ---------------------------------------------------------------------------
# prospective planning (policy v3 §5 + floor-only-grows)
# ---------------------------------------------------------------------------

def required_n(alpha: float, power: float, discordance: float,
               margin: float, loss: float = 0.0):
    """n = (z_1-a + z_1-b)^2 * D / (margin - L)^2; None when L >= margin."""
    if loss >= margin:
        return None
    z = NormalDist().inv_cdf(1.0 - alpha) + NormalDist().inv_cdf(power)
    return (z * z) * float(discordance) / (margin - loss) ** 2


def _discordance_row(disc: dict, kinds_seen):
    """Normalize one per-kind discordance row from either receipt shape."""
    n = disc.get("paired")
    b = next((disc[k] for k in ("baseline_only", "reference_only",
                                "hybrid_only", "fast_only_reference")
              if k in disc), None)
    c = next((disc[k] for k in ("candidate_only", "fast_only")
              if k in disc), None)
    if n is None or b is None or c is None:
        return None
    return int(n), int(b), int(c)


def load_pilot_receipt(path) -> dict:
    """Read a pilot/trial receipt and normalize it to planning inputs.

    Accepts the benchlib ``quality-trial`` receipt (``trial.discordance`` with
    ``baseline_only``/``candidate_only`` + ``trial.kinds``) and the campaign's
    ``PILOT-RECEIPT.json`` (``discordance`` with ``hybrid_only``).
    """
    with open(path, encoding="utf-8") as handle:
        receipt = json.load(handle)
    disc = None
    if isinstance(receipt.get("trial"), dict):
        disc = receipt["trial"].get("discordance")
        reference = receipt["trial"].get("reference_arm")
        candidate = receipt["trial"].get("candidate_arm")
    elif isinstance(receipt.get("discordance"), dict):
        disc = receipt["discordance"]
        arms = list(receipt.get("arms") or {})
        reference = next((a for a in arms if a in ("hybrid", "baseline",
                                                   "reference")),
                         arms[0] if arms else None)
        candidate = next((a for a in arms if a in ("candidate", "fast")),
                         arms[1] if len(arms) > 1 else None)
    if not disc:
        raise SystemExit(f"trial plan: {path} carries no discordance table "
                         "(per-kind paired/b/c); not a pilot receipt")
    rows = {}
    for kind, entry in disc.items():
        row = _discordance_row(entry, kind)
        if row is None:
            raise SystemExit(f"trial plan: discordance row {kind!r} lacks "
                             "paired/b/c counts")
        rows[kind] = row
    agg = receipt.get("discordance_aggregate")
    if isinstance(receipt.get("trial"), dict):
        agg = receipt["trial"].get("discordance_aggregate")
    agg_row = _discordance_row(agg, "aggregate") if agg else None
    return {"path": str(path), "kinds": rows, "aggregate": agg_row,
            "reference_arm": reference, "candidate_arm": candidate}


def plan_trial(pilot: dict, alpha: float = 0.01, power: float = 0.80,
               margins=None, design_discordance: float = DESIGN_DISCORDANCE,
               design_loss: float = 0.0) -> dict:
    """Frozen per-kind n under the floor-only-grows rule.

    ``pilot`` is the normalized receipt from :func:`load_pilot_receipt`; a
    missing pilot (planning before any pilot) freezes the design floor.
    """
    margins = dict(margins or DEFAULT_MARGINS)
    margin_kind = float(margins["per_kind"])
    margin_agg = float(margins["aggregate"])
    kinds = sorted(pilot["kinds"]) or ["<registered kinds>"]
    k_count = max(len(pilot["kinds"]), 1)
    z_sum = NormalDist().inv_cdf(1.0 - alpha) + NormalDist().inv_cdf(power)

    # design-time floor (assumed discordance, design loss)
    floor_kind_raw = required_n(alpha, power, design_discordance,
                                margin_kind, design_loss)
    floor_agg_raw = required_n(alpha, power, design_discordance,
                               margin_agg, design_loss)
    if floor_kind_raw is None or floor_agg_raw is None:
        raise ValueError("design basis loss is at or beyond the margin: "
                         "no design is fundable at these margins")
    floor_per_kind = max(math.ceil(floor_kind_raw),
                         math.ceil(floor_agg_raw / k_count))

    rows, infeasible = {}, []
    losses = []
    for kind in sorted(pilot["kinds"]):
        n_pilot, b, c = pilot["kinds"][kind]
        d = (b + c) / n_pilot if n_pilot else 0.0
        loss = (b - c) / n_pilot if n_pilot else 0.0
        losses.append(loss)
        need = (required_n(alpha, power, d, margin_kind, loss)
                if n_pilot else None)
        # floor-only-grows: the pilot estimate may only raise the floor
        frozen = floor_per_kind
        source = "floor"
        if need is None and n_pilot:
            infeasible.append(kind)
        elif need is not None and math.ceil(need) > frozen:
            frozen = math.ceil(need)
            source = "pilot"
        rows[kind] = {"n_pilot": n_pilot, "b_reference_only": b,
                      "c_candidate_only": c, "discordance": round(d, 6),
                      "loss_reference_minus_candidate": round(loss, 6),
                      "n_required_pilot": None if need is None
                                           else math.ceil(need),
                      "floor_per_kind": floor_per_kind,
                      "frozen_n_per_kind": frozen, "binding": source}
    # aggregate endpoint (equal-weight kinds): its per-kind requirement
    # scales the frozen per-kind n up as well
    agg_need = None
    if pilot["kinds"]:
        d_agg = sum(r["discordance"] for r in rows.values()) / k_count
        loss_agg = sum(losses) / k_count
        if loss_agg >= margin_agg:
            infeasible.append("aggregate")
        else:
            agg_need = math.ceil(required_n(alpha, power, d_agg, margin_agg,
                                            loss_agg))
    if agg_need is not None:
        per_from_agg = math.ceil(agg_need / k_count)
        for row in rows.values():
            if per_from_agg > row["frozen_n_per_kind"]:
                row["frozen_n_per_kind"] = per_from_agg
                row["binding"] = "pilot-aggregate"
    frozen_per_kind = max([r["frozen_n_per_kind"] for r in rows.values()],
                          default=floor_per_kind)
    verdict = ("infeasible" if infeasible else
               "increased" if any(r["binding"] != "floor"
                                  for r in rows.values()) else "floor")
    return {
        "rule": FLOOR_RULE,
        "alpha": alpha, "power": power, "margins": margins,
        "design_basis": {"discordance": design_discordance,
                         "loss": design_loss, "z_sum": round(z_sum, 6)},
        "floor_per_kind": floor_per_kind,
        "floor_total": floor_per_kind * k_count,
        "pilot": {"reference_arm": pilot.get("reference_arm"),
                  "candidate_arm": pilot.get("candidate_arm"),
                  "receipt": pilot.get("path")},
        "kinds": rows,
        "aggregate": {"n_required_pilot_total": agg_need,
                      "loss_estimate": round(sum(losses) / len(losses), 6)
                      if losses else None},
        "frozen_n_per_kind": frozen_per_kind,
        "frozen_total": frozen_per_kind * k_count,
        "infeasible_endpoints": infeasible,
        "verdict": verdict,
        "note": ("planning floor, not demonstrated power; (margin - loss)^2 "
                 "must not fund a design whose loss is at or beyond the "
                 "margin; pilot answers are never reused confirmatorily"),
    }


def format_plan(plan: dict) -> str:
    """Human summary; the JSON follows in the same output."""
    lines = []
    lines.append(f"floor (design basis): {plan['floor_per_kind']}/kind, "
                 f"{plan['floor_total']} total "
                 f"(alpha={plan['alpha']}, power={plan['power']}, "
                 f"margins {json.dumps(plan['margins'], sort_keys=True)})")
    for kind, row in plan["kinds"].items():
        lines.append(
            f"{kind:>20}: pilot n={row['n_pilot']} "
            f"b={row['b_reference_only']} c={row['c_candidate_only']} "
            f"D={row['discordance']:.4f} L={row['loss_reference_minus_candidate']:+.4f} "
            f"n_req={row['n_required_pilot']} -> frozen "
            f"{row['frozen_n_per_kind']} ({row['binding']})")
    if plan["aggregate"].get("n_required_pilot_total") is not None:
        lines.append(f"aggregate endpoint: n_required "
                     f"{plan['aggregate']['n_required_pilot_total']} total")
    if plan["infeasible_endpoints"]:
        lines.append("INFEASIBLE endpoints (loss at/beyond margin): "
                     + ", ".join(plan["infeasible_endpoints"])
                     + " — no sample size rescues these; return to the gate")
    lines.append(f"frozen n: {plan['frozen_n_per_kind']}/kind, "
                 f"{plan['frozen_total']} total  [{plan['verdict']}]")
    lines.append("rule: " + plan["rule"])
    lines.append("note: " + plan["note"])
    return "\n".join(lines)


def plan_main(argv=None) -> int:
    """``benchlib trial plan`` — freeze n from a pilot receipt (text + JSON)."""
    p = argparse.ArgumentParser(
        prog="benchlib trial plan",
        description="freeze the confirmatory sample size from a pilot "
                    "receipt (floor-only-grows)")
    p.add_argument("--pilot-receipt", required=True,
                   help="pilot/trial receipt JSON (benchlib quality-trial or "
                        "campaign PILOT-RECEIPT.json)")
    p.add_argument("--alpha", type=float, default=0.01,
                   help="one-sided tail per endpoint (default 0.01)")
    p.add_argument("--power", type=float, default=0.80,
                   help="planning power (default 0.80)")
    p.add_argument("--margins", default=None,
                   help='JSON margins dict, default '
                        '{"aggregate":0.02,"per_kind":0.05}')
    p.add_argument("--design-discordance", type=float,
                   default=DESIGN_DISCORDANCE,
                   help="design-time assumed discordance for the floor "
                        "(default 0.16)")
    args = p.parse_args(argv)
    margins = json.loads(args.margins) if args.margins else dict(DEFAULT_MARGINS)
    if "per_kind" not in margins or "aggregate" not in margins:
        raise SystemExit("trial plan: --margins needs both 'aggregate' and "
                         "'per_kind'")
    pilot = load_pilot_receipt(args.pilot_receipt)
    plan = plan_trial(pilot, alpha=args.alpha, power=args.power,
                      margins=margins,
                      design_discordance=args.design_discordance)
    print(format_plan(plan))
    print(json.dumps(plan, indent=1, sort_keys=True))
    return 1 if plan["verdict"] == "infeasible" else 0


if __name__ == "__main__":
    sys.exit(plan_main())
