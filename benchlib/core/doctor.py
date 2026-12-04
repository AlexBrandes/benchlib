"""benchlib.core.doctor — audit a recorded run, and accept one with a caveat.

``audit_run(store, run_id)`` lists everything that limits a run's use as
evidence: missing provenance fields, invalid verdicts, cells without a cache
clear or seed receipt, launch settings that were not captured, and samples timed
only by the client clock. An empty list means nothing to report.

``apply_caveat(store, run_id, reason, ...)`` marks a run's invalid measured
cells valid with a recorded reason, for runs that completed with data but
failed a protocol technicality. The original reasons stay in each cell's
``caveats`` and the override is appended to the store's ``overrides`` table.
"""
from __future__ import annotations

import json

from benchlib.core.provenance import validate_provenance

__all__ = ["RunNotFound", "HARD_INVALID_MARKERS", "audit_run", "apply_caveat",
           "load_run"]


class RunNotFound(LookupError):
    """No run with this id in the store."""


#: Invalid-cell reasons that mean the data is unusable (the request failed or
#: the output is wrong); ``caveat`` refuses them without --force. Every other
#: reason is a protocol technicality (window coverage, cache state not as
#: planned, contention, engagement, a cold/warm mismatch, short outputs): the run
#: completed and its numbers stand, read with the caveat.
HARD_INVALID_MARKERS = ("http", "error", "failed", "no tokens", "empty",
                        "missing", "correctness:")


def load_run(store, run_id: str) -> dict:
    rows = store.query("SELECT * FROM runs WHERE run_id=?", [run_id])
    if not rows:
        raise RunNotFound(f"run_id {run_id!r} not found")
    return rows[0]


def audit_run(store, run_id: str) -> list[str]:
    findings = []
    run_row = load_run(store, run_id)
    completeness, missing = validate_provenance(run_row)
    if completeness != "complete":
        findings.append(
            f"provenance: {completeness} (missing: {missing})")
    if run_row.get("verdict") == "invalid":
        findings.append(f"verdict: invalid ({run_row.get('notes_json')})")
    cells = store.query(
        "SELECT * FROM cells WHERE run_id=? AND is_warmup=0", [run_id])
    for c in cells:
        if c.get("cache_state") == "unknown":
            findings.append(f"cell {c['cell_id']}: cache_state unknown")
        receipts = json.loads(c.get("cell_json") or "{}").get("receipts", {})
        if not receipts.get("clear") and c.get("cache_state") == "cold":
            findings.append(f"cell {c['cell_id']}: cold cell has no clear receipt")
        if not receipts.get("seed") and c.get("cache_state") == "warm":
            findings.append(f"cell {c['cell_id']}: warm cell has no seed receipt")
    # engine/launch-config provenance: the automatic capture must exist
    settings = run_row.get("settings_json")
    source = run_row.get("settings_source")
    if not settings:
        findings.append(
            "settings: engine/launch config not captured "
            f"(source: {source or 'unknown'})")
    elif source and source.startswith(("error", "unknown")):
        findings.append(f"settings: degraded capture (source: {source})")
    samples = store.query("SELECT * FROM samples WHERE run_id=?", [run_id])
    if not samples:
        findings.append("no samples recorded")
    for s in samples:
        if s.get("timing_source") == "client-mono":
            findings.append(
                f"sample {s['cell_id']}/{s['sample_idx']}: client-mono only "
                "(exploratory, never promotion-grade)")
    return findings


def apply_caveat(store, run_id: str, reason: str, *, cells=None, force: bool = False,
                 author: str | None = None) -> dict:
    """Accept a run's invalid measured cells (all, or ``cells``) as valid.

    Returns the override record, or a dict with ``error`` (nothing to
    override) or ``refused`` (a cell failed for a reason in
    ``HARD_INVALID_MARKERS`` and ``force`` is False). Nothing is written then.
    """
    rows = store.conn.execute(
        "SELECT cell_id, invalid_reason FROM cells WHERE run_id = ? AND "
        "verdict = 'invalid' AND is_warmup = 0", (run_id,)).fetchall()
    wanted = set(cells) if cells else None
    chosen = [(r[0], r[1] or "") for r in rows if wanted is None or r[0] in wanted]
    if not chosen:
        return {"run_id": run_id, "error": "no invalid measured cells to override"}
    hard = [(c, r) for c, r in chosen
            if any(m in r.lower() for m in HARD_INVALID_MARKERS)]
    if hard and not force:
        return {"run_id": run_id, "refused": "hard failures (data unusable); "
                "use --force only if you are sure", "cells": hard}
    return store.caveat_override(run_id, [c for c, _ in chosen], reason, author)
