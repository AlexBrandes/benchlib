"""benchlib report — the standard serving table for one run.

One row per (cache state, context bucket, concurrency), built from the valid,
non-warmup cells of any run (ladder gives the concurrency-1 rows,
concurrency the full grid). The four standard metrics:

``prefill_tps``
    Prompt tokens processed per second across all streams in a cell: summed
    new-prefill tokens over the UNION of the [request start, first token]
    windows. Includes queueing, so under concurrency it is what the box
    delivered, not a per-kernel rate. Median over cells.
``ttft_p50_ms`` / ``ttft_p95_ms``
    Time to first token, pooled over every request in the row.
``decode_agg_tps``
    Output tokens per second across all streams: summed completion tokens over
    the UNION of the [first token, last token] windows. Prefill never enters
    the denominator (METHODOLOGY timing rule). Median over cells.
``decode_stream_tps``
    Per-stream decode rate (the sample's ``decode_tps``), median over every
    request in the row.

``sparkdash`` runs render instead as the published tables (sparkDash layout,
``benchlib.workloads.sparkdash.render_tables``) under a provenance line.

``cells`` says how many cells contributed; a row whose cells escalation
stopped before dispatch is kept with ``cells == 0`` (rendered "not run").
TTFT includes queueing, so a request that waited out a backend restart shows
up in the p95 — read it next to p50.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from collections import defaultdict

from benchlib.core import stats, timing
from benchlib.workloads.runner import stream_window_ms
import json as _json
from benchlib.core.settings import derive_spec
from benchlib.workloads.sparkdash import render_tables
from benchlib.core.protocol import canonical_workload
from benchlib.cli import _default_db, _jline, _open_store

__all__ = ["serving_rows", "render_markdown", "provenance_line", "main"]

METRICS = ("prefill_tps", "ttft_p50_ms", "ttft_p95_ms",
           "decode_agg_tps", "decode_stream_tps")


def _windows(sample):
    """(start, first_token, end) in epoch ms, or None."""

    class _S:  # stream_window_ms reads attributes
        pass
    s = _S()
    s.client_json = sample.get("client_json") or {}
    s.started_utc = sample.get("started_utc")
    s.total_ms = sample.get("total_ms")
    window = stream_window_ms(s)
    ttft = sample.get("ttft_ms")
    if window is None or ttft is None:
        return None
    start, end = window
    return start, start + float(ttft), end


def _cell_rates(samples):
    windows = [_windows(s) for s in samples]
    if not samples or any(w is None for w in windows):
        return None, None
    prefill_tokens = sum(int(s.get("new_prefill_tokens")
                             if s.get("new_prefill_tokens") is not None
                             else s.get("prompt_tokens") or 0)
                         for s in samples)
    output_tokens = sum(int(s.get("completion_tokens") or 0) for s in samples)
    prefill = timing.aggregate_output_tps(
        prefill_tokens, timing.union_wall_ms([(a, b) for a, b, _ in windows]))
    decode = timing.aggregate_output_tps(
        output_tokens, timing.union_wall_ms([(b, c) for _, b, c in windows]))
    return prefill, decode


def _median(values):
    values = [v for v in values if v is not None]
    return stats.median(values) if values else None


def serving_rows(store, run_id: str) -> list[dict]:
    """Standard rows for one run, sorted by cache, context, concurrency."""
    samples_by_cell = defaultdict(list)
    for s in store.query_samples(run_id):
        samples_by_cell[s["cell_id"]].append(s)
    groups = defaultdict(lambda: {"cells": 0, "prefill": [], "decode": [],
                                  "ttft": [], "stream": [], "prompt": []})
    for cell in store.query_cells(run_id):
        if cell.get("is_warmup"):
            continue
        key = (cell.get("cache_state"), cell.get("context_bucket"),
               int(cell.get("concurrency") or 1))
        g = groups[key]  # a row even when escalation stopped every cell
        samples = samples_by_cell.get(cell["cell_id"], [])
        if cell.get("verdict") != "valid" or not samples:
            continue
        prefill, decode = _cell_rates(samples)
        g["cells"] += 1
        g["prefill"].append(prefill)
        g["decode"].append(decode)
        g["ttft"] += [s["ttft_ms"] for s in samples if s.get("ttft_ms") is not None]
        g["stream"] += [s["decode_tps"] for s in samples
                        if s.get("decode_tps") is not None]
        g["prompt"] += [s["prompt_tokens"] for s in samples
                        if s.get("prompt_tokens") is not None]
    rows = []
    for (cache, ctx, conc), g in groups.items():
        rows.append({
            "cache_state": cache, "context_bucket": ctx, "concurrency": conc,
            "cells": g["cells"], "requests": len(g["ttft"]),
            "prompt_tokens": _median(g["prompt"]),
            "prefill_tps": _median(g["prefill"]),
            "ttft_p50_ms": stats.median(g["ttft"]) if g["ttft"] else None,
            "ttft_p95_ms": stats.p95(g["ttft"]) if g["ttft"] else None,
            "decode_agg_tps": _median(g["decode"]),
            "decode_stream_tps": _median(g["stream"]),
        })
    rows.sort(key=lambda r: (r["cache_state"] or "", _ctx_order(r["context_bucket"]),
                             r["concurrency"]))
    return rows


def _ctx_order(bucket):
    try:
        return int(str(bucket).rstrip("k"))
    except ValueError:
        return 10 ** 9


def _fmt(value, unit):
    if value is None:
        return "—"
    if unit == "ms":
        return f"{value / 1000:.2f} s" if value >= 1000 else f"{value:.0f} ms"
    return f"{value:,.0f}" if value >= 100 else f"{value:.1f}"


def _delta(cand, base):
    if cand is None or base is None or base == 0:
        return ""
    return f" ({(cand - base) / base * 100.0:+.0f}%)"


def render_markdown(rows, baseline=None) -> str:
    """Markdown table; with ``baseline`` rows, each metric carries its change
    vs the matching baseline row (TTFT +% is slower, tok/s +% is faster)."""
    base = {(r["cache_state"], r["context_bucket"], r["concurrency"]): r
            for r in (baseline or [])}
    cols = [("prefill_tps", "Prefill tok/s", "tps"),
            ("ttft_p50_ms", "TTFT p50", "ms"),
            ("ttft_p95_ms", "TTFT p95", "ms"),
            ("decode_agg_tps", "Decode tok/s (all streams)", "tps"),
            ("decode_stream_tps", "Decode tok/s (per stream)", "tps")]
    lines = ["| Cache | Context | Prompt tok | C | Cells | "
             + " | ".join(c[1] for c in cols) + " |",
             "|---|---|---|---|---|" + "---|" * len(cols)]
    for r in rows:
        b = base.get((r["cache_state"], r["context_bucket"], r["concurrency"]))
        if not r["cells"]:
            cells = ["not run"] + [""] * (len(cols) - 1)
        else:
            cells = [_fmt(r[k], unit) + (_delta(r[k], b[k]) if b else "")
                     for k, _, unit in cols]
        prompt = f"{r['prompt_tokens']:,.0f}" if r["prompt_tokens"] else "—"
        lines.append(f"| {r['cache_state']} | {r['context_bucket']} | {prompt} | "
                     f"{r['concurrency']} | {r['cells']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)




def provenance_line(run_row: dict) -> str:
    """Published-table provenance: date, host, engine identity, and the
    serving knobs that decide comparability (KV dtype, sequences, window,
    speculative decoding), from the run's captured launch settings. Facts that
    were not captured are left out rather than printed as unknown."""

    def _obj(value):
        return _json.loads(value) if isinstance(value, str) else (value or {})

    settings = _obj(run_row.get("settings_json"))
    host = _obj(run_row.get("host_json"))
    engine = _obj(run_row.get("engine_json"))
    declared = settings.get("declared") or {}
    args = settings.get("args") or {}
    spec = settings.get("spec") or derive_spec(args)
    drafts = spec.get("num_speculative_tokens")
    if spec.get("method"):
        spec_txt = spec["method"] + (f" {drafts} draft tokens" if drafts else "")
        if not drafts and spec.get("depth"):
            spec_txt += f" ({spec['depth']} depth"
            spec_txt += f" up to {spec['max_depth']})" if spec.get("max_depth") else ")"
    elif spec:
        spec_txt = _json.dumps(spec, sort_keys=True)
    else:
        spec_txt = "off"
    hardware = declared.get("gpus") or host.get("gpu")
    head = (f"Measured with benchlib sparkdash (sparkDash protocol) on "
            f"{run_row.get('host_id')}"
            + (f" ({hardware})" if hardware else "")
            + f", {str(run_row.get('created_utc', ''))[:10]}")
    image = (declared.get("image") or (settings.get("image_digests") or [None])[0]
             or settings.get("container_image"))
    parts = []
    if image:
        parts.append(f"image `{image}`")
    else:
        revision = engine.get("revision") or (settings.get("server") or {}).get("version")
        name = " ".join(str(x) for x in (engine.get("name"), revision) if x)
        if name:
            parts.append(f"engine `{name}`")
    if settings.get("container"):
        parts.append(f"container `{settings['container']}`")
    elif settings.get("service") or settings.get("deployment"):
        parts.append(f"unit `{settings.get('service') or settings.get('deployment')}`")
    parts.append(f"KV {args.get('kv-cache-dtype', 'auto')}")
    seqs = args.get("max-num-seqs", args.get("parallel"))
    if seqs is not None:
        parts.append(f"max sequences {seqs}")
    window = args.get("max-model-len", args.get("ctx-size", args.get("context")))
    if window is not None:
        parts.append(f"a {window}-token window")
    parts.append(f"speculative decoding: {spec_txt}")
    parts.append("greedy, thinking off, direct engine endpoint")
    return head + ": " + ", ".join(parts) + "."


def _public_report(store, run_id: str, fmt: str) -> int:
    rows = store.query("SELECT * FROM runs WHERE run_id = ?", (run_id,))
    if not rows:
        raise SystemExit(f"report: run {run_id} not found")
    row = rows[0]
    receipt = _json.loads(Path(row["receipt_path"]).read_text())
    if fmt == "json":
        print(_json.dumps({"run_id": run_id, "provenance": provenance_line(row),
                           "verdict": receipt.get("verdict"), "cells": receipt.get("cells"),
                           "tables": receipt.get("tables")}, indent=2))
    else:
        print(render_tables(receipt, provenance_line(row)))
    return 0


def _workload_class(store, run_id: str) -> str | None:
    """The run's recorded class id (``canonical_workload`` applies plugin aliases)."""
    rows = store.query("SELECT workload_json FROM runs WHERE run_id=?", [run_id])
    if not rows:
        return None
    try:
        work = _json.loads(rows[0]["workload_json"] or "{}")
    except (TypeError, ValueError):
        return None
    return canonical_workload(work.get("workload_class"))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="benchlib report")
    p.add_argument("run_id", nargs="?", default=None)
    p.add_argument("--last", action="store_true", help="the most recent run")
    p.add_argument("--baseline", default=None,
                   help="run id to show the %% change against")
    p.add_argument("--format", choices=("md", "json"), default="md")
    p.add_argument("--db", default=_default_db())
    args = p.parse_args(argv)
    if bool(args.run_id) == bool(args.last):
        p.error("name one run: a run id or --last")
    store = _open_store(args.db)
    if args.last:
        rows = store.query("SELECT run_id FROM runs ORDER BY created_utc DESC LIMIT 1")
        if not rows:
            if hasattr(store, "close"):
                store.close()
            p.error("the store holds no runs")
        args.run_id = rows[0]["run_id"]
    if _workload_class(store, args.run_id) == "sparkdash":
        try:
            return _public_report(store, args.run_id, args.format)
        finally:
            store.close()
    try:
        rows = serving_rows(store, args.run_id)
        base = serving_rows(store, args.baseline) if args.baseline else None
    finally:
        if hasattr(store, "close"):
            store.close()
    if not rows:
        raise SystemExit(f"report: no valid cells in {args.run_id}")
    if args.format == "json":
        _jline({"run_id": args.run_id, "baseline": args.baseline,
                "rows": rows, "baseline_rows": base})
    else:
        print(render_markdown(rows, base))
    return 0
