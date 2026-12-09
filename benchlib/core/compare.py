"""benchlib.core.compare — paired comparison of two recorded runs.

``compare_runs(store, run_a, run_b, gate=..., metric=..., cache_state=...)``
pairs the valid measured cells of two runs of the same workload class, version
and prompt namespace, and reports per-cell and aggregate deltas as improvement
percentages (positive means ``run_b`` is better). With ``gate=True`` it applies
the decision margin the runs pre-registered (METHODOLOGY §2 rule 10): a
bootstrap-CI lower bound above zero with no tail, quality or resource
regression, and no decision at all on screening runs or evidence thinner than
the class minimum (§6.2). ``mixed`` runs pair per stream count instead.

Refusals (different classes, no paired cells, unknown metric) raise
``CompareError``.
"""
from __future__ import annotations

import json
from pathlib import Path

from benchlib.core import protocol
from benchlib.core import stats as stats_mod
from benchlib.core.model import DecisionMargin
from benchlib.core.protocol import SCREEN_PURPOSES
from benchlib.workloads import mixed

__all__ = ["CompareError", "COMPARE_METRICS", "DESCRIPTIVE_DECISION", "compare_runs"]


class CompareError(ValueError):
    """Two runs cannot be compared (the message says why)."""


def _run_model_id(store, run_id):
    """The run's target model identity (resolved, else requested id; None if
    unrecorded): mixed's relative acceptance gate compares a model with
    itself only."""
    for r in store.query("SELECT model_json FROM runs WHERE run_id=?", [run_id]):
        try:
            m = json.loads(r["model_json"] or "{}")
        except (TypeError, ValueError):
            return None
        return m.get("resolved_id") or m.get("requested_id") or m.get("id")
    return None


#: Metrics ``compare`` can pair, with the direction that counts as better.
#: Deltas are reported as improvement percentages: positive = run_b better.
COMPARE_METRICS = {
    "decode_tps": "higher",
    "cold_prefill_tps": "higher",
    "cached_prefill_tps": "higher",
    "ttft_ms": "lower",
}

#: Decision for a paired comparison too thin to support an inferential claim
#: (§2 rules 4 and 10): deltas are reported, promotion is not on the table.
DESCRIPTIVE_DECISION = "insufficient reps (descriptive only)"


def _cell_kind(row) -> str:
    """Content kind of a stored cell: specmix cells record it; docqa cells
    record their corpus tier. Older cells carry neither (docqa)."""
    try:
        blob = json.loads(row.get("cell_json") or "{}")
    except (TypeError, ValueError):
        blob = {}
    kind = blob.get("content_kind") or blob.get("tier")
    if kind:
        return str(kind)
    # sparkdash cells carry their phase and decode kind only in the cell id
    # (decode.<kind>.c<N>, prefill.<size>, depth-decode.<size>); without them
    # every decode kind and both long-context phases share one key.
    cell_id = str(row.get("cell_id") or "")
    phase, _, rest = cell_id.partition(".")
    if phase == "decode" and rest:
        return "decode." + rest.split(".")[0]
    if phase in ("prefill", "depth-decode"):
        return phase
    return "docqa"


def _run_workload(store, run_id: str) -> tuple:
    row = store.query("SELECT workload_json FROM runs WHERE run_id=?",
                      [run_id])
    try:
        work = json.loads(row[0]["workload_json"]) if row else {}
        cls = protocol.canonical_workload(work.get("workload_class"))
        return (cls, protocol.canonical_version(cls, work.get("workload_version")),
                work.get("prompt_namespace"))
    except (TypeError, ValueError, AttributeError):
        return (None, None, None)


def _purposes(store, *run_ids) -> dict:
    marks = ", ".join("?" for _ in run_ids)
    return {row["run_id"]: row.get("purpose") for row in store.query(
        f"SELECT run_id, purpose FROM runs WHERE run_id IN ({marks})",
        list(run_ids))}


def _reps_evidence(workload_class, groups: dict, purposes: dict) -> dict:
    """How many paired reps each pairing group actually carries.

    Below the class minimum a comparison may still report what it measured,
    but not what it cannot support: no bootstrap CI, no significance, no
    promotion (METHODOLOGY §2 rules 4 and 10). Both a deliberately thin
    screen and a run whose reps were lost to invalid cells land here — that
    is the honest reading of the evidence, not a broken comparison.
    """
    minimum = protocol.class_min_reps(workload_class)
    counts = list(groups.values())
    thin = {" / ".join(str(part) for part in key): n
            for key, n in sorted(groups.items(),
                                 key=lambda kv: tuple(map(str, kv[0])))
            if n < minimum}
    return {
        "workload_class": workload_class,
        "class_min_reps_per_arm": minimum,
        "paired_reps_min": min(counts) if counts else 0,
        "paired_reps_max": max(counts) if counts else 0,
        "thin_groups": thin or None,
        "purposes": purposes,
        "screen_runs": sorted(rid for rid, purpose in purposes.items()
                             if purpose in SCREEN_PURPOSES),
        # no paired groups at all is not inferential either (fail closed)
        "inferential": bool(counts) and not thin,
    }


def _saturation_probes(store, run_a: str, run_b: str) -> dict:
    """concurrency escalation stopping levels per context bucket of both runs
    (receipt ``escalation``); ``common`` = (bucket, level) pairs that are the
    probe in both runs, ``differing`` = buckets whose stopping level differs."""
    levels = {}
    for rid in (run_a, run_b):
        rows = store.query("SELECT receipt_path FROM runs WHERE run_id = ?", (rid,))
        esc = {}
        if rows and rows[0].get("receipt_path"):
            try:
                esc = json.loads(Path(rows[0]["receipt_path"]).read_text()).get("escalation") or {}
            except (OSError, ValueError):
                esc = {}
        levels[rid] = {str(b): int(v["stopping_level"]) for b, v in esc.items()
                       if isinstance(v, dict) and v.get("stopping_level") is not None}
    la, lb = levels[run_a], levels[run_b]
    common = {(b, la[b]) for b in la if lb.get(b) == la[b]}
    differing = {b: [la.get(b), lb.get(b)] for b in set(la) | set(lb) if la.get(b) != lb.get(b)}
    return {"stopping_levels": {run_a: la, run_b: lb}, "common": common,
            "differing": differing or None}


def _descriptive_note(evidence: dict) -> str:
    """Why a comparison is descriptive-only, in the record next to it."""
    return (f"{evidence['paired_reps_min']} paired rep(s) per group vs "
            f"{evidence['workload_class'] or 'house'} "
            f"min_reps_per_arm={evidence['class_min_reps_per_arm']}: deltas "
            "only — no bootstrap CI, no significance claim, no promotion")


def _mixed_paired_reps(store, run_a: str, run_b: str) -> dict:
    """Paired valid reps per (bucket, streams) group of two mixed runs."""
    def groups(run_id):
        out = {}
        for r in store.query(
                "SELECT context_bucket, concurrency, rep_index FROM cells "
                "WHERE run_id=? AND verdict='valid' AND is_warmup=0",
                [run_id]):
            streams = r.get("concurrency")
            out.setdefault((r["context_bucket"], 1 if streams is None else streams),
                           set()).add(r["rep_index"])
        return out

    ga, gb = groups(run_a), groups(run_b)
    return {key: len(reps & gb.get(key, set())) for key, reps in ga.items()}


def _compare_mixed(store, run_a: str, run_b: str, *, gate: bool) -> dict:
    """mixed: per-cell SLO tables of both runs, gated by slo_compare."""

    def _receipt(run_id):
        row = store.query("SELECT receipt_path, purpose FROM runs WHERE "
                          "run_id=?", [run_id])
        if not row or not row[0].get("receipt_path"):
            raise CompareError(f"compare: {run_id} has no receipt")
        rec = json.loads(Path(row[0]["receipt_path"]).read_text())
        return rec, row[0].get("purpose")

    def _valid_summary(run_id):
        # Rebuilt from the stored cells, valid ones only: older receipts also
        # summarized invalid cells (a background stream that finished inside
        # the window), and their numbers are not a measurement of the cell.
        planned, rows = set(), []
        for r in store.query(
                "SELECT context_bucket, concurrency, verdict, cell_json FROM "
                "cells WHERE run_id=? AND is_warmup=0", [run_id]):
            planned.add(f"{r['context_bucket']}/n{r['concurrency']}")
            if r["verdict"] == "valid":
                rows.append((r["context_bucket"], r["concurrency"],
                             json.loads(r["cell_json"])))
        return mixed.summarize(rows), planned

    (rec_a, purpose_a), (rec_b, purpose_b) = _receipt(run_a), _receipt(run_b)
    greedy = {"temperature": 0.0, "top_p": None}
    sampling_a = rec_a.get("sampling") or greedy
    sampling_b = rec_b.get("sampling") or greedy
    if sampling_a != sampling_b:
        raise CompareError(f"compare: mixed sampling differs ({sampling_a} "
                         f"vs {sampling_b}); pair greedy with greedy and "
                         "sampled with sampled")
    acc_sources = {run_a: rec_a.get("acceptance_source"),
                   run_b: rec_b.get("acceptance_source")}
    (summary_a, planned_a), (summary_b, planned_b) = (_valid_summary(run_a),
                                                      _valid_summary(run_b))
    table_a = mixed.slo_table(summary_a)
    table_b = mixed.slo_table(summary_b)
    # A group with no valid cell on one side is unmeasured there: it is
    # reported, never gated. Different plans are still a reject below.
    planned_cells = {k for k in planned_a | planned_b if not k.endswith("/n0")}
    unmeasured = {key: [run for run, table in ((run_a, table_a), (run_b, table_b))
                        if key not in table]
                  for key in sorted(planned_cells - (set(table_a) & set(table_b)))}
    cells = {}
    for key in sorted(set(table_a) | set(table_b)):
        a, b = table_a.get(key) or {}, table_b.get(key) or {}
        pct = lambda x, y: ((x - y) / x * 100.0) if x and y else None
        cells[key] = {"baseline": a, "candidate": b,
                      "ttft_improvement_pct": pct(a.get("ttft_ms"), b.get("ttft_ms")),
                      "stall_improvement_pct": pct(a.get("stall_p95_ms"),
                                                   b.get("stall_p95_ms")),
                      "acceptance_baseline": a.get("acceptance_rate"),
                      "acceptance_candidate": b.get("acceptance_rate")}
    evidence = _reps_evidence(mixed.WORKLOAD,
                              _mixed_paired_reps(store, run_a, run_b),
                              {run_a: purpose_a, run_b: purpose_b})
    out = {"run_a": run_a, "run_b": run_b, "workload": "mixed",
           "slos": {k: mixed.WORKLOAD.slos[k]
                    for k in ("ttft_ratio_max", "stall_p95_max_ms")},
           "sampling": sampling_a, "acceptance_source": acc_sources,
           "cells": cells, "unmeasured": unmeasured, "reps": evidence}
    if gate:
        # Gate the cells both runs measured. Runs recorded under a different
        # plan (the grid follows the placement's admission limit since
        # 2026-11-14) or background length are compared as recorded, with the
        # difference as a caveat, never re-run to pair (METHODOLOGY 6.2).
        common = set(table_a) & set(table_b)
        model_a, model_b = _run_model_id(store, run_a), _run_model_id(store, run_b)
        same_model = model_a is None or model_b is None or model_a == model_b
        verdict = mixed.slo_compare(
            {k: v for k, v in table_a.items() if k in common},
            {k: v for k, v in table_b.items() if k in common},
            same_model=same_model, models=(model_a, model_b))
        caveats = []
        if planned_a != planned_b:
            caveats.append(
                f"plans differ: baseline-only {sorted(planned_a - planned_b)}, "
                f"candidate-only {sorted(planned_b - planned_a)}; gated on the "
                f"{len(common)} cells both runs measured")
        bg_a, bg_b = rec_a.get("background_tokens"), rec_b.get("background_tokens")
        if bg_a != bg_b:
            caveats.append(f"background_tokens differ ({bg_a} vs {bg_b})")
        if not common:
            verdict["decision"], verdict["reason"] = (
                "reject", "no cell measured by both runs")
        if caveats:
            verdict["caveats"] = caveats
        if evidence["screen_runs"] and verdict["decision"] == "promote":
            # Screens rank candidates; only paired confirm runs may promote,
            # and that holds when the SCREEN side is the baseline too.
            verdict["decision"] = "screen-only (rank)"
            verdict["screen_runs"] = evidence["screen_runs"]
        elif not evidence["inferential"] and verdict["decision"] == "promote":
            verdict["decision"] = DESCRIPTIVE_DECISION
            verdict["descriptive_only"] = _descriptive_note(evidence)
        unread = {r: s for r, s in acc_sources.items()
                  if s not in ("engine-metrics", "no-spec-counters")}
        if unread and verdict["decision"] == "promote":
            # Acceptance is a promotion gate: a run that could not read the
            # engine's speculative counters cannot show it did not collapse.
            verdict["decision"] = "hold"
            verdict["reason"] = f"acceptance unmeasured: {unread}"
        out.update(verdict)
    return out


def _pair_key(r) -> tuple:
    """(content kind, cache state, bucket, concurrency, rep): a content-kind
    ladder has one cell per (kind, state, bucket, rep), so the kind is part of
    the key."""
    return (_cell_kind(r), r["cache_state"], r["context_bucket"],
            r.get("concurrency") or 1, r["rep_index"])


def _run_margin(store, run_id: str) -> DecisionMargin | None:
    row = store.query("SELECT decision_margin_json FROM runs WHERE run_id=?", [run_id])
    return DecisionMargin.from_json(
        json.loads(row[0]["decision_margin_json"])
        if row and row[0].get("decision_margin_json") else None)


def _resolve_metric(metric: str | None, margin: DecisionMargin | None) -> str:
    if metric is None:
        metric = (margin.primary_metric if margin is not None
                  and margin.primary_metric in COMPARE_METRICS else "decode_tps")
    if metric not in COMPARE_METRICS:
        raise CompareError(f"compare: unknown metric {metric!r}; known: "
                           f"{sorted(COMPARE_METRICS)}")
    return metric


def _valid_cells(store, run_id: str, cache_state: str | None) -> dict:
    """Valid measured cells by pairing key (two cells on one key is an error)."""
    state_clause = "AND c.cache_state=? " if cache_state is not None else ""
    params = [run_id, cache_state] if cache_state is not None else [run_id]
    rows = store.query(
        "SELECT c.* FROM cells c WHERE c.run_id=? AND c.verdict='valid' "
        "AND c.is_warmup=0 " + state_clause + "ORDER BY c.cell_id", params)
    out: dict = {}
    for r in rows:
        k = _pair_key(r)
        if k in out:
            raise CompareError(
                f"compare: {run_id} has two valid cells for pairing key "
                f"{list(k)} ({out[k]['cell_id']}, {r['cell_id']})")
        out[k] = r
    return out


def _metric_by_key(store, cell_rows, run_id: str, metric: str) -> dict:
    """Median of ``metric`` over each cell's samples, by pairing key."""
    by_cell: dict = {}
    for r in store.query(
            "SELECT s.* FROM samples s JOIN cells c ON "
            "s.run_id=c.run_id AND s.cell_id=c.cell_id "
            "WHERE s.run_id=? AND c.verdict='valid' AND c.is_warmup=0 "
            "ORDER BY s.cell_id, s.sample_idx", [run_id]):
        by_cell.setdefault(r["cell_id"], []).append(r)
    out = {}
    for r in cell_rows:
        vals = [s.get(metric) for s in by_cell.get(r["cell_id"], [])
                if s.get(metric) is not None]
        out[_pair_key(r)] = stats_mod.median(vals) if vals else None
    return out


def _split_output_targets(keys, ka: dict, kb: dict) -> tuple[list, dict]:
    """A decode-length change is itself a confound: pairs whose output_target
    differs are set aside (and reported), the rest are compared."""
    comparable, mismatch = [], {}
    for k in keys:
        ta, tb = ka[k].get("output_target"), kb[k].get("output_target")
        if ta is not None and tb is not None and ta != tb:
            mismatch[k] = [ta, tb]
        else:
            comparable.append(k)
    return comparable, mismatch


def _delta_pct(a: float, b: float, higher: bool) -> float:
    """Improvement of ``b`` over ``a`` in percent (positive: ``b`` is better)."""
    return ((b - a) / a if higher else (a - b) / a) * 100.0


def _drop_common_probes(store, workload: str, run_a: str, run_b: str, pairs: list,
                        ma: dict, mb: dict, higher: bool) -> tuple[list, dict | None]:
    """``concurrency`` runs its stopping level once, as a probe that locates
    saturation. A group that is the probe in both runs is reported (deltas
    only) and kept out of the inferential pairing; otherwise every model that
    saturates would stay descriptive. Different stopping levels exclude nothing
    and are reported as a finding."""
    if workload != "concurrency":
        return pairs, None
    probes = _saturation_probes(store, run_a, run_b)
    if probes["common"]:
        minimum = protocol.class_min_reps(workload)
        counts: dict = {}
        for k in pairs:
            counts.setdefault(k[:4], set()).add(k[4])
        drop = {g for g, reps in counts.items()
                if (str(g[2]), int(g[3])) in probes["common"] and len(reps) < minimum}
        probe_pairs = [k for k in pairs if k[:4] in drop]
        if probe_pairs and len(probe_pairs) < len(pairs):
            probes["excluded_groups"] = sorted(" / ".join(map(str, g)) for g in drop)
            probes["excluded_cells"] = len(probe_pairs)
            probes["probe_deltas_pct"] = [_delta_pct(ma[k], mb[k], higher)
                                          for k in probe_pairs]
            pairs = [k for k in pairs if k[:4] not in drop]
    probes["common"] = sorted(f"{b} / {c}" for b, c in probes["common"])
    return pairs, probes


def _by_kind(pairs: list, deltas: list, inferential: bool) -> dict | None:
    groups: dict = {}
    for k, d in zip(pairs, deltas):
        groups.setdefault(k[0], []).append(d)
    if len(groups) <= 1 and "docqa" in groups:
        return None
    return {kind: {"paired_cells": len(ds),
                   "delta_pct_mean": sum(ds) / len(ds),
                   "delta_pct_median": stats_mod.median(ds),
                   "wins": sum(1 for d in ds if d > 0) if inferential else None,
                   "bootstrap_ci_pct": (list(stats_mod.bootstrap_ci(ds, seed=20260923))
                                        if inferential else None)}
            for kind, ds in sorted(groups.items())}


def _gate(margin: DecisionMargin | None, ci, mean_pct: float | None,
          evidence: dict) -> dict:
    """The decision fields ``--gate`` adds (METHODOLOGY §2 rule 10, §6.2)."""
    if margin is None:
        raise CompareError("compare --gate: run has no decision margin")
    inferential = evidence["inferential"]
    if isinstance(ci, (list, tuple)) and len(ci) == 2:
        lower = ci[0]
    elif isinstance(ci, dict):
        lower = ci.get("lower")
    else:
        lower = None
    # Evidence thinner than the class minimum is not assessed against the
    # margin at all: None, not a False that reads as "no gain".
    passes = None if not inferential else (
        mean_pct is not None and mean_pct >= margin.required_delta_pct
        and lower is not None and lower >= margin.ci_lower_pct)
    out = {"margin": margin.to_json()}
    if evidence["screen_runs"]:
        # Screens rank candidates; only paired confirm runs may support a
        # decision, whichever side of the pair is the screen.
        out.update({"decision": "screen-only (rank)",
                    "screen_runs": evidence["screen_runs"],
                    "would_meet_margin": passes})
    elif not inferential:
        out["decision"] = DESCRIPTIVE_DECISION
    else:
        out["decision"] = "promote" if passes else "tied/inconclusive (does not meet margin)"
    return out


def compare_runs(store, run_a: str, run_b: str, *, gate: bool = False,
                 metric: str | None = None, cache_state: str | None = None) -> dict:
    """Pair ``run_a`` (baseline) with ``run_b`` (candidate); see the module
    docstring. Returns the comparison as a JSON-ready dict."""
    identities = [_run_workload(store, run_a), _run_workload(store, run_b)]
    kinds = {identity[0] for identity in identities}
    if "mixed" in kinds and kinds != {"mixed"}:
        raise CompareError("compare: mixed runs pair only with mixed")
    if identities[0] != identities[1]:
        raise CompareError("compare: workload class/version and prompt namespace must match")
    if "mixed" in kinds:
        if cache_state is not None:
            raise CompareError("compare: cache-state selection is not supported for mixed")
        return _compare_mixed(store, run_a, run_b, gate=gate)
    workload = identities[0][0]

    margin = _run_margin(store, run_a)
    metric = _resolve_metric(metric, margin)
    higher = COMPARE_METRICS[metric] == "higher"
    if cache_state is None:
        cache_state = {"cold_prefill_tps": "cold", "cached_prefill_tps": "warm"}.get(metric)

    ka, kb = _valid_cells(store, run_a, cache_state), _valid_cells(store, run_b, cache_state)
    keys = sorted(set(ka) & set(kb), key=lambda k: tuple(map(str, k)))
    if not keys:
        raise CompareError(f"compare: no paired cells between {run_a} and {run_b}")
    keys, mismatch = _split_output_targets(keys, ka, kb)
    if not keys:
        raise CompareError(
            "compare: runs not comparable — output_target differs on "
            f"every paired cell (e.g. {list(mismatch.values())[0] if mismatch else '?'}); "
            "rerun both sides under the same named profile")
    ma = _metric_by_key(store, [ka[k] for k in keys], run_a, metric)
    mb = _metric_by_key(store, [kb[k] for k in keys], run_b, metric)
    pairs = [k for k in keys if ma[k] and mb[k]]
    if not pairs:
        raise CompareError(f"compare: no paired cells carry {metric} in both runs")
    pairs, probes = _drop_common_probes(store, workload, run_a, run_b, pairs, ma, mb, higher)

    # Paired reps per group (kind, cache state, bucket, concurrency), valid
    # cells only: a rep that failed a gate carries no evidence.
    group_reps: dict = {}
    for k in pairs:
        group_reps.setdefault(k[:4], set()).add(k[4])
    evidence = _reps_evidence(workload, {g: len(r) for g, r in group_reps.items()},
                              _purposes(store, run_a, run_b))
    inferential = evidence["inferential"]

    deltas = [_delta_pct(ma[k], mb[k], higher) for k in pairs]
    paired = stats_mod.paired_stats([ma[k] for k in pairs], [mb[k] for k in pairs],
                                    higher_is_better=higher)
    stat = (lambda key: paired.get(key)) if inferential else (lambda key: None)
    ci = stats_mod.bootstrap_ci(deltas, seed=20260923)
    if not inferential:
        ci_out = None
    elif isinstance(ci, dict):
        ci_out = ci
    else:
        ci_out = list(ci)
    result = {
        "run_a": run_a, "run_b": run_b, "metric": metric,
        "direction": COMPARE_METRICS[metric], "cache_state": cache_state,
        "paired_cells": len(pairs), "reps": evidence, "saturation_probes": probes,
        "unpaired_cells": {"run_a_only": len(set(ka) - set(kb)),
                           "run_b_only": len(set(kb) - set(ka))},
        "output_target_mismatches": {str(list(k)): v for k, v in mismatch.items()},
        "paired_se": stat("se"), "z": stat("z"), "wins": stat("wins"),
        "losses": stat("losses"), "binomial_p": stat("binomial_p"),
        "first_match": stat("first_match"), "drift": stat("drift"),
        "deltas_pct": deltas, "bootstrap_ci_pct": ci_out,
    }
    if not inferential:
        # Too few paired reps: the deltas stay, every inferential quantity is
        # withheld rather than reported in a form that looks like confidence.
        result["descriptive_only"] = _descriptive_note(evidence)
    mean_pct = (sum(deltas) / len(deltas)) if deltas else None
    result["paired_delta_pct_mean"] = mean_pct
    by_kind = _by_kind(pairs, deltas, inferential)
    if by_kind is not None:
        result["by_kind"] = by_kind
    if gate:
        result.update(_gate(margin, ci, mean_pct, evidence))
    return result
