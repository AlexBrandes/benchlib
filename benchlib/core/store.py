"""benchlib SQLite index — append-only run/cell/sample store + query API.

Plain rollback journal (NOT WAL), synchronous=NORMAL — append-only, no
concurrent writers expected.

Append-only discipline: there is no public UPDATE/DELETE API except
``finalize_run(run_id, verdict)``. Row writes use INSERT OR REPLACE purely for
idempotency of re-importing the same immutable record (same primary key => same
content); it is not an update channel for live mutation.
"""

from __future__ import annotations

import json
import os
import sqlite3
import statistics
from pathlib import Path

from .model import (
    Cell,
    Fixture,
    Run,
    Sample,
    VERDICTS,
    _validate_literal,
)
from benchlib.corpus.builder import default_runtime_dir
import datetime

SCHEMA_VERSION = 3

def default_db_path() -> str:
    """``BENCHLIB_DB``, else ``<runtime dir>/benchlib.sqlite``."""
    env = os.environ.get("BENCHLIB_DB")
    if env:
        return env
    return str(default_runtime_dir() / "benchlib.sqlite")

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS runs (
  run_id TEXT PRIMARY KEY, schema_version INTEGER NOT NULL,
  created_utc TEXT NOT NULL, purpose TEXT NOT NULL, host_id TEXT NOT NULL,
  host_json TEXT NOT NULL, model_json TEXT NOT NULL, engine_json TEXT NOT NULL,
  gateway_json TEXT NOT NULL, workload_json TEXT NOT NULL,
  decision_margin_json TEXT, manifest_sha256 TEXT, verdict TEXT NOT NULL,
  provenance_completeness TEXT NOT NULL, receipt_path TEXT, dir_path TEXT,
  settings_json TEXT, settings_source TEXT,
  notes_json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS cells (
  run_id TEXT NOT NULL, cell_id TEXT NOT NULL, arm TEXT, cache_state TEXT,
  context_bucket TEXT, output_target INTEGER, concurrency INTEGER, order_seed INTEGER,
  rep_index INTEGER, is_warmup INTEGER NOT NULL DEFAULT 0, verdict TEXT NOT NULL,
  invalid_reason TEXT, cell_json TEXT, PRIMARY KEY(run_id, cell_id));
CREATE TABLE IF NOT EXISTS samples (
  run_id TEXT NOT NULL, cell_id TEXT NOT NULL, sample_idx INTEGER NOT NULL,
  request_key TEXT, started_utc TEXT, status TEXT, timing_source TEXT,
  queue_ms REAL, ttft_ms REAL, prefill_ms REAL, decode_ms REAL, total_ms REAL,
  tpot_ms REAL, prompt_tokens INTEGER, completion_tokens INTEGER,
  cached_tokens INTEGER, new_prefill_tokens INTEGER,
  cold_prefill_tps REAL, cached_prefill_tps REAL, decode_tps REAL,
  engagement_json TEXT, correctness_json TEXT, output_sha256 TEXT, client_json TEXT,
  PRIMARY KEY(run_id, cell_id, sample_idx));
CREATE TABLE IF NOT EXISTS fixtures (
  corpus_id TEXT NOT NULL, fixture_id TEXT NOT NULL, sha256 TEXT,
  token_count INTEGER, tokenizer_class TEXT, source_path TEXT, source_sha256 TEXT,
  tier TEXT, bucket_json TEXT, PRIMARY KEY(corpus_id, fixture_id));
CREATE TABLE IF NOT EXISTS engines (
  engine_id TEXT PRIMARY KEY, name TEXT, revision TEXT, dirty INTEGER,
  config_sha256 TEXT, host_id TEXT, timing_source TEXT);
CREATE INDEX IF NOT EXISTS runs_host_idx ON runs(host_id, created_utc DESC);
CREATE INDEX IF NOT EXISTS runs_model_idx ON runs(model_json, created_utc DESC);
CREATE INDEX IF NOT EXISTS cells_run_idx ON cells(run_id);
CREATE INDEX IF NOT EXISTS samples_run_idx ON samples(run_id, cell_id);
CREATE TABLE IF NOT EXISTS overrides (
  run_id TEXT NOT NULL, created_utc TEXT NOT NULL, kind TEXT NOT NULL,
  from_verdict TEXT, to_verdict TEXT NOT NULL, cells_json TEXT NOT NULL,
  reason TEXT NOT NULL, author TEXT);
"""

_JSON_COLUMNS = {
    "runs": ("host_json", "model_json", "engine_json", "gateway_json",
             "workload_json", "decision_margin_json", "notes_json",
             "settings_json"),
    "cells": ("cell_json",),
    "samples": ("engagement_json", "correctness_json", "client_json"),
    "fixtures": ("bucket_json",),
}


def _dumps(value) -> str | None:
    if value is None:
        return None
    return json.dumps(value, ensure_ascii=False, separators=(", ", ": "))


def _loads(text):
    if text is None:
        return None
    return json.loads(text)


def _decode_row(table: str, row: dict) -> dict:
    row = dict(row)
    for col in _JSON_COLUMNS.get(table, ()):
        if col in row:
            row[col] = _loads(row[col])
    return row


class BenchStore:
    """Append-only SQLite index over bench records."""

    def __init__(self, path: str | Path, conn: sqlite3.Connection) -> None:
        self.path = str(path)
        self.conn = conn

    # ------------------------------------------------------------------ core

    def query(self, sql: str, params=()) -> list[dict]:
        """Read-only ad-hoc query. SELECT/WITH only; single statement only."""
        stripped = sql.strip().rstrip(";").strip()
        if not stripped.upper().startswith(("SELECT", "WITH")):
            raise ValueError("query() is read-only: SELECT/WITH statements only")
        if ";" in stripped:
            raise ValueError("query() accepts a single statement only")
        cur = self.conn.execute(stripped, tuple(params))
        return [dict(r) for r in cur.fetchall()]

    # ---------------------------------------------------------------- writes

    def write_run(self, run: Run) -> None:
        if run.run_id is None:
            raise ValueError("run.run_id is required")
        model = run.model.to_json() if run.model is not None else {}
        wl = run.workload
        wl_json = (wl if isinstance(wl, dict)
                   else wl.to_json() if wl is not None else {})
        self.conn.execute(
            """INSERT OR REPLACE INTO runs (
                 run_id, schema_version, created_utc, purpose, host_id,
                 host_json, model_json, engine_json, gateway_json, workload_json,
                 decision_margin_json, manifest_sha256, verdict,
                 provenance_completeness, receipt_path, dir_path,
                 settings_json, settings_source, notes_json)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                run.run_id,
                run.schema_version if run.schema_version is not None else SCHEMA_VERSION,
                run.created_utc or "",
                run.purpose or "",
                (run.host.host_id if run.host else None) or "",
                _dumps(run.host.to_json() if run.host is not None else {}) or "",
                _dumps(model) or "",
                _dumps(run.engine.to_json() if run.engine is not None else {}) or "",
                _dumps(run.gateway.to_json() if run.gateway is not None else {}) or "",
                _dumps(wl_json) or "",
                _dumps(run.decision_margin.to_json() if run.decision_margin is not None else None),
                run.manifest_sha256,
                run.verdict or "",
                run.provenance_completeness or "unknown",
                run.receipt_path,
                run.dir_path,
                _dumps(run.settings if run.settings is not None else None),
                run.settings_source,
                _dumps(run.notes if run.notes is not None else []) or "",
            ),
        )
        self.conn.commit()

    def write_cells(self, run_id: str, cells: list[Cell]) -> None:
        with self.conn:
            for c in cells:
                self.conn.execute(
                    """INSERT OR REPLACE INTO cells (
                         run_id, cell_id, arm, cache_state, context_bucket,
                         output_target, concurrency, order_seed, rep_index,
                         is_warmup, verdict, invalid_reason, cell_json)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        run_id, c.cell_id, c.arm, c.cache_state, c.context_bucket,
                        c.output_target, c.concurrency, c.order_seed, c.rep_index,
                        1 if c.is_warmup else 0,
                        c.verdict or "", c.invalid_reason, _dumps(c.cell_json),
                    ),
                )

    def write_samples(self, run_id: str, samples: list[Sample]) -> None:
        with self.conn:
            for s in samples:
                self.conn.execute(
                    """INSERT OR REPLACE INTO samples (
                         run_id, cell_id, sample_idx, request_key, started_utc,
                         status, timing_source, queue_ms, ttft_ms, prefill_ms,
                         decode_ms, total_ms, tpot_ms, prompt_tokens,
                         completion_tokens, cached_tokens, new_prefill_tokens,
                         cold_prefill_tps, cached_prefill_tps, decode_tps,
                         engagement_json, correctness_json, output_sha256,
                         client_json)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        run_id, s.cell_id, s.sample_idx, s.request_key,
                        s.started_utc, s.status, s.timing_source, s.queue_ms,
                        s.ttft_ms, s.prefill_ms, s.decode_ms, s.total_ms,
                        s.tpot_ms, s.prompt_tokens, s.completion_tokens,
                        s.cached_tokens, s.new_prefill_tokens, s.cold_prefill_tps,
                        s.cached_prefill_tps, s.decode_tps,
                        _dumps(s.engagement_json), _dumps(s.correctness_json),
                        s.output_sha256, _dumps(s.client_json),
                    ),
                )

    def write_fixtures(self, fixtures: list[Fixture]) -> None:
        with self.conn:
            for f in fixtures:
                self.conn.execute(
                    """INSERT OR REPLACE INTO fixtures (
                         corpus_id, fixture_id, sha256, token_count,
                         tokenizer_class, source_path, source_sha256, tier,
                         bucket_json)
                       VALUES (?,?,?,?,?,?,?,?,?)""",
                    (
                        f.corpus_id, f.fixture_id, f.sha256, f.token_count,
                        f.tokenizer_class, f.source_path, f.source_sha256,
                        f.tier, _dumps(f.bucket_json),
                    ),
                )

    def write_engine(self, engine, host_id: str | None = None,
                     engine_id: str | None = None) -> str:
        """Record an engine identity (idempotent on engine_id).

        Returns the engine_id used. Derived default: ``<name>@<revision|config>``.
        """
        if engine_id is None:
            tag = engine.revision or engine.config_sha256 or "unknown"
            engine_id = f"{engine.name}@{tag}"
        with self.conn:
            self.conn.execute(
                """INSERT OR REPLACE INTO engines (
                     engine_id, name, revision, dirty, config_sha256,
                     host_id, timing_source)
                   VALUES (?,?,?,?,?,?,?)""",
                (
                    engine_id, engine.name, engine.revision,
                    None if engine.dirty is None else int(bool(engine.dirty)),
                    engine.config_sha256, host_id, engine.timing_source,
                ),
            )
        return engine_id

    # --------------------------------------------------------------- presets

    def query_runs(self) -> list[dict]:
        rows = self.query(
            "SELECT * FROM runs ORDER BY created_utc DESC, run_id")
        return [_decode_row("runs", r) for r in rows]

    def query_cells(self, run_id: str) -> list[dict]:
        rows = self.query(
            "SELECT * FROM cells WHERE run_id = ? ORDER BY cell_id", (run_id,))
        return [_decode_row("cells", r) for r in rows]

    def query_samples(self, run_id: str, cell_id: str | None = None) -> list[dict]:
        if cell_id is None:
            rows = self.query(
                "SELECT * FROM samples WHERE run_id = ? ORDER BY cell_id, sample_idx",
                (run_id,))
        else:
            rows = self.query(
                "SELECT * FROM samples WHERE run_id = ? AND cell_id = ?"
                " ORDER BY cell_id, sample_idx", (run_id, cell_id))
        return [_decode_row("samples", r) for r in rows]

    def query_cold_vs_warm(self, model: str | None = None,
                           host_id: str | None = None) -> list[dict]:
        """Paired cold/warm aggregates per (model resolved_id, context bucket).

        Only measured (non-warmup) cells with verdict 'valid' contribute;
        missing cache-state side yields None columns for that half of the pair.
        """
        rows = self.query(
            """SELECT r.run_id AS run_id, r.model_json AS model_json,
                      r.host_id AS host_id, c.cell_id AS cell_id,
                      c.cache_state AS cache_state, c.context_bucket AS context_bucket,
                      s.ttft_ms AS ttft_ms, s.prefill_ms AS prefill_ms,
                      s.decode_tps AS decode_tps, s.cached_prefill_tps AS cached_prefill_tps,
                      s.cached_tokens AS cached_tokens, s.prompt_tokens AS prompt_tokens
                 FROM cells c
                 JOIN runs r ON r.run_id = c.run_id
                 JOIN samples s ON s.run_id = c.run_id AND s.cell_id = c.cell_id
                WHERE c.is_warmup = 0 AND c.verdict = 'valid'
                ORDER BY r.run_id, c.cell_id, s.sample_idx""")
        groups: dict[tuple, dict] = {}
        for row in rows:
            model_json = row["model_json"]
            if isinstance(model_json, str):
                model_json = _loads(model_json)
            resolved = (model_json or {}).get("resolved_id")
            # defensive: some legacy importers could have stored non-scalar
            # identities; keep the grouping key hashable and honest
            if not isinstance(resolved, str):
                resolved = (json.dumps(resolved, sort_keys=True, default=str)
                            if resolved is not None else None)
            if model is not None and resolved != model:
                continue
            if host_id is not None and row["host_id"] != host_id:
                continue
            key = (resolved, row["context_bucket"])
            g = groups.setdefault(key, {"model": resolved, "context_bucket": row["context_bucket"], "states": {}})
            state = row["cache_state"] or "unknown"
            side = g["states"].setdefault(
                state, {"ttft": [], "prefill": [], "decode_tps": [],
                        "cached_prefill_tps": [], "runs": set(), "n": 0})
            side["runs"].add(row["run_id"])
            for col, bucket in (("ttft_ms", "ttft"), ("prefill_ms", "prefill"),
                                ("decode_tps", "decode_tps"),
                                ("cached_prefill_tps", "cached_prefill_tps")):
                if row[col] is not None:
                    side[bucket].append(row[col])
            side["n"] += 1

        out: list[dict] = []
        for (resolved, bucket), g in sorted(groups.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1]))):
            def side_row(state: str) -> dict:
                side = g["states"].get(state)
                if side is None:
                    return {f"{state}_median_ttft_ms": None,
                            f"{state}_median_prefill_ms": None,
                            f"{state}_median_decode_tps": None,
                            f"{state}_median_cached_prefill_tps": None,
                            f"{state}_n_samples": 0,
                            f"{state}_run_ids": []}
                return {
                    f"{state}_median_ttft_ms": statistics.median(side["ttft"]) if side["ttft"] else None,
                    f"{state}_median_prefill_ms": statistics.median(side["prefill"]) if side["prefill"] else None,
                    f"{state}_median_decode_tps": statistics.median(side["decode_tps"]) if side["decode_tps"] else None,
                    f"{state}_median_cached_prefill_tps": statistics.median(side["cached_prefill_tps"]) if side["cached_prefill_tps"] else None,
                    f"{state}_n_samples": side["n"],
                    f"{state}_run_ids": sorted(side["runs"]),
                }
            row = {"model": resolved, "context_bucket": bucket}
            row.update(side_row("cold"))
            row.update(side_row("warm"))
            out.append(row)
        return out

    # ------------------------------------------------------------ lifecycle

    def import_run(self, run: Run, cells: list[Cell], samples: list[Sample],
                   completeness: str) -> None:
        """write_run + write_cells + write_samples with provenance_completeness."""
        if completeness not in ("complete", "partial", "unknown"):
            raise ValueError(
                f"invalid completeness {completeness!r}; "
                "expected 'complete'|'partial'|'unknown'")
        run.provenance_completeness = completeness
        self.write_run(run)
        self.write_cells(run.run_id, cells)
        self.write_samples(run.run_id, samples)

    def finalize_run(self, run_id: str, verdict: str) -> None:
        """The only public mutation: stamp a run's final verdict."""
        _validate_literal(verdict, VERDICTS, "verdict")
        with self.conn:
            cur = self.conn.execute(
                "UPDATE runs SET verdict = ? WHERE run_id = ?", (verdict, run_id))
            if cur.rowcount == 0:
                raise KeyError(f"unknown run_id {run_id!r}")

    def caveat_override(self, run_id: str, cell_ids: list, reason: str,
                        author: str | None = None) -> dict:
        """Mark invalid cells of a completed run valid with a caveat (and the run
        valid when no measured cell stays invalid). Each cell keeps its old
        invalid reason under cell_json["caveats"]; the override itself is
        appended to ``overrides``, so the original verdicts stay auditable
        (the receipt file on disk is not rewritten)."""
        now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with self.conn:
            run = self.conn.execute("SELECT verdict FROM runs WHERE run_id = ?",
                                    (run_id,)).fetchone()
            if run is None:
                raise KeyError(f"unknown run_id {run_id!r}")
            changed = []
            for cid in cell_ids:
                row = self.conn.execute(
                    "SELECT verdict, invalid_reason, cell_json FROM cells "
                    "WHERE run_id = ? AND cell_id = ?", (run_id, cid)).fetchone()
                if row is None or row[0] != "invalid":
                    continue
                cj = json.loads(row[2]) if row[2] else {}
                cj.setdefault("caveats", []).append(
                    {"was": "invalid", "invalid_reason": row[1], "override": reason,
                     "utc": now})
                self.conn.execute(
                    "UPDATE cells SET verdict = 'valid', invalid_reason = NULL, "
                    "cell_json = ? WHERE run_id = ? AND cell_id = ?",
                    (json.dumps(cj), run_id, cid))
                changed.append({"cell_id": cid, "invalid_reason": row[1]})
            left = self.conn.execute(
                "SELECT COUNT(*) FROM cells WHERE run_id = ? AND verdict = 'invalid' "
                "AND is_warmup = 0", (run_id,)).fetchone()[0]
            to_verdict = run[0]
            if run[0] == "invalid" and left == 0:
                to_verdict = "valid"
                self.conn.execute("UPDATE runs SET verdict = 'valid' WHERE run_id = ?",
                                  (run_id,))
            self.conn.execute(
                "INSERT INTO overrides (run_id, created_utc, kind, from_verdict, "
                "to_verdict, cells_json, reason, author) VALUES (?,?,?,?,?,?,?,?)",
                (run_id, now, "caveat", run[0], to_verdict, json.dumps(changed),
                 reason, author))
        return {"run_id": run_id, "from": run[0], "to": to_verdict,
                "cells": changed, "still_invalid": left}

    def close(self) -> None:
        self.conn.close()


def open_store(path: str | Path | None = None) -> BenchStore:
    """Open (or create) the benchlib SQLite index, migrating older
    schema versions forward (append-only columns; never destructive)."""
    p = Path(path) if path is not None else Path(default_db_path())
    p.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(p))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=DELETE")   # plain rollback journal (contract)
    conn.execute("PRAGMA synchronous=NORMAL")
    has_meta = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='meta'").fetchone()
    if has_meta is not None:
        existing = conn.execute(
            "SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
        if existing is not None and int(existing["value"]) > SCHEMA_VERSION:
            conn.close()
            raise RuntimeError(
                f"store at {p} has schema_version {existing['value']}, "
                f"newer than expected {SCHEMA_VERSION}")
    with conn:
        conn.executescript(_SCHEMA_SQL)
        _migrate_columns(conn)
        conn.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES ('schema_version', ?)",
            (str(SCHEMA_VERSION),))
    return BenchStore(p, conn)


_RUN_MIGRATIONS = (
    # v2 -> v3: automatic engine/launch-config capture on runs
    ("settings_json", "ALTER TABLE runs ADD COLUMN settings_json TEXT"),
    ("settings_source", "ALTER TABLE runs ADD COLUMN settings_source TEXT"),
)


def _migrate_columns(conn) -> None:
    """Idempotent column migrations (v2 stores gain the v3 settings
    columns; fresh stores already have them via _SCHEMA_SQL)."""
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(runs)")}
    for name, ddl in _RUN_MIGRATIONS:
        if name not in cols:
            conn.execute(ddl)
