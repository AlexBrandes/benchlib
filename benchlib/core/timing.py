"""benchlib core.timing — timing-source plug-ins and aggregate rate math.

Timing sources (keyed by name in ``TIMING_SOURCES``; each parser is a pure
offline function, unit-tested against fixture log lines / payload shapes that
mirror the REAL formats documented in the design doc §2):

``gateway-sqlite``
    One row of ``runtime/performance.sqlite`` ``performance_requests``
    (columns queue_ms/prefill_ms/decode_ms/ttft_ms/tpot_ms/prompt_tokens/
    completion_tokens/cached_tokens/new_prefill_tokens/route/fallback),
    joined by the adapter on (window, requested_model).

``ds4-log``
    ds4-server log lines; decode-only averages:
      * ``chat ctx=0..32768:4096 gen=64 ... decoding 100.0% avg=41.2 t/s``
      * ``prefill chunk 2048 avg=812.44 t/s``
      * ``chat ctx=0..32768:4096 gen=64 finish=stop 2.51s``

``omlx-usage``
    oMLX response ``usage`` object (seconds; oMLX timing extension):
    time_to_first_token, total_time, prompt_eval_duration,
    generation_duration, prompt_tokens_per_second,
    generation_tokens_per_second, prompt_tokens_details.cached_tokens.

``mtplx-stats``
    mtplx serve ``mtplx_stats`` object (authoritative public keys:
    prompt_tokens, completion_tokens, cached_tokens, new_prefill_tokens,
    elapsed_s, prompt_eval_time_s, decode_elapsed_s, cache_restore_time_s,
    tok_s, end_to_end_tok_s).

``mlxserve-timings``
    mlx-serve ``timings`` object (server.zig formatTimingsObject):
    {prompt_n, cached_n, prompt_ms, prompt_per_second, predicted_n,
     predicted_ms, predicted_per_second, tokenize_ms}.

``vllm-metrics``
    vLLM's own Prometheus counters (``GET /metrics``) scraped before and
    after ONE request on a private server, differenced:
    ``time_to_first_token_seconds`` (arrival → first token, the same span
    the gateway records as ``prefill_ms``), ``request_prefill_time_seconds``
    (scheduled → first token, recorded as ``engine_prefill_ms``),
    ``request_queue_time_seconds``, ``request_decode_time_seconds`` and the
    speculative-decoding counters (drafts, draft tokens, accepted tokens).
    Valid only when exactly one request finished between the scrapes —
    the parser fails closed otherwise.

``vllm-request``
    Per-response ``metrics`` from ``--enable-per-request-metrics``. Each HTTP
    request must contain one generation stream (n=1). Queue time is added to
    scheduled-to-first-token time for TTFT; generation_time_ms is decode-only.
    Rates use completion usage, never the API's prefill-inclusive tokens_per_second.
    Missing/nonfinite timings fail closed; overlapping requests need no counter
    attribution and retain independent client windows for aggregate throughput.

``client-mono``
    client monotonic-clock fallback. EXPLORATORY ONLY — never promotion
    (see ``EXPLORATORY_ONLY_SOURCES``).

Aggregate math:
    aggregate_output_tps = total output tokens / union wall time (concurrency
    runs: union of per-request intervals, NEVER the sum of per-stream walls);
    per-request decode rates come from decode_ms only;
    cached_prefill_tps = prompt_tokens / ttft_ms (warm rows);
    cold_prefill_tps = new_prefill_tokens / prefill_ms.

All rate helpers return None when inputs are missing or the denominator is
not positive — importers/parsers never invent measurements (NULL, not zero).
"""
from __future__ import annotations

import math
import re

__all__ = [
    "TIMING_SOURCES", "EXPLORATORY_ONLY_SOURCES",
    "parse_gateway_sqlite_row", "parse_ds4_log", "parse_omlx_usage",
    "parse_mtplx_stats", "parse_mlxserve_timings", "parse_client_mono",
    "parse_prometheus_text", "parse_vllm_metrics_delta", "parse_vllm_request_metrics",
    "aggregate_output_tps", "union_wall_ms",
    "cached_prefill_tps", "cold_prefill_tps", "decode_rate",
]

#: Sources that may never back a promotion claim (design doc §3 principle 1).
EXPLORATORY_ONLY_SOURCES = frozenset({"client-mono", "client-stream"})

# --------------------------------------------------------------------------
# rate math
# --------------------------------------------------------------------------

def _rate(tokens, ms) -> float | None:
    """tokens / wall-seconds for a millisecond denominator; None if unusable."""
    if tokens is None or ms is None:
        return None
    try:
        tokens = float(tokens)
        ms = float(ms)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(tokens) or not math.isfinite(ms) or ms <= 0.0 or tokens <= 0.0:
        return None
    return tokens / (ms / 1000.0)


def aggregate_output_tps(tokens, union_wall_ms) -> float | None:
    """Aggregate throughput: total output tokens over the UNION wall window."""
    return _rate(tokens, union_wall_ms)


def union_wall_ms(intervals) -> float | None:
    """Total length of the union of (start_ms, end_ms) intervals.

    Used for concurrency cells so aggregate t/s is not the inflated sum of
    per-stream durations. Returns None for an empty set.
    """
    spans = []
    for start, end in intervals:
        if start is None or end is None:
            continue
        s, e = float(start), float(end)
        if not (math.isfinite(s) and math.isfinite(e)) or e < s:
            continue
        spans.append((s, e))
    if not spans:
        return None
    spans.sort()
    total = 0.0
    cur_s, cur_e = spans[0]
    for s, e in spans[1:]:
        if s > cur_e:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    return total + (cur_e - cur_s)


def cached_prefill_tps(prompt_tokens, ttft_ms) -> float | None:
    """Effective cached-prefill rate for a warm row: whole prompt over TTFT."""
    return _rate(prompt_tokens, ttft_ms)


def cold_prefill_tps(new_prefill_tokens, prefill_ms) -> float | None:
    """Cold prefill compute rate: only the tokens actually run, over prefill_ms."""
    return _rate(new_prefill_tokens, prefill_ms)


def decode_rate(completion_tokens, decode_ms) -> float | None:
    """Per-request decode rate — decode_ms only (never merged with prefill)."""
    return _rate(completion_tokens, decode_ms)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def _f(value):
    """Coerce to finite float or None."""
    if value is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _i(value):
    f = _f(value)
    return int(f) if f is not None else None


def _pos(value):
    """Coerce to a positive finite float, else None. Used for engine-stored
    rate fields: a stored 0.0 is a fake measurement, not data (NULL not 0)."""
    v = _f(value)
    return v if (v is not None and v > 0.0) else None


# --------------------------------------------------------------------------
# gateway-sqlite
# --------------------------------------------------------------------------

def parse_gateway_sqlite_row(row: dict) -> dict:
    """Map a performance_requests row (snake_case columns) to Sample fields.

    Returns a dict keyed by benchlib Sample field names plus timing_source.
    Derived rates are recomputed from the raw ms/token columns; the stored
    *_tps columns are only used as a fallback when raw inputs are missing.
    """
    g = row.get if isinstance(row, dict) else (
        lambda k, d=None: getattr(row, k, d))
    out = {
        "timing_source": g("timing_source") or "gateway-sqlite",
        "queue_ms": _f(g("queue_ms")),
        "ttft_ms": _f(g("ttft_ms")),
        "prefill_ms": _f(g("prefill_ms")),
        "decode_ms": _f(g("decode_ms")),
        "total_ms": _f(g("total_ms")),
        "tpot_ms": _f(g("tpot_ms")),
        "prompt_tokens": _i(g("prompt_tokens")),
        "completion_tokens": _i(g("completion_tokens")),
        "cached_tokens": _i(g("cached_tokens")),
        "new_prefill_tokens": _i(g("new_prefill_tokens")),
        "decode_tps": decode_rate(g("completion_tokens"), g("decode_ms"))
                      or _pos(g("decode_tps")),
        "status": g("status"),
    }
    cached = out["cached_tokens"] or 0
    prompt = out["prompt_tokens"] or 0
    new_pf = out["new_prefill_tokens"]
    if new_pf is None and prompt:
        new_pf = max(0, prompt - cached)
        out["new_prefill_tokens"] = new_pf
    out["cold_prefill_tps"] = (cold_prefill_tps(new_pf, g("prefill_ms"))
                               or (_pos(g("prefill_tps")) if cached == 0 else None))
    out["cached_prefill_tps"] = cached_prefill_tps(prompt, g("ttft_ms")) \
        if cached > 0 else None
    # identity passthrough for the join/verification step (client_json payload)
    client = {}
    for key in ("route_id", "host_id", "placement_id", "requested_model", "fallback"):
        v = g(key)
        if v is not None:
            client[key] = v
    if client:
        out["client_json"] = client
    return out


# --------------------------------------------------------------------------
# ds4-log
# --------------------------------------------------------------------------

DS4_DECODING_RE = re.compile(
    r"chat ctx=(\d+)\.\.(\d+):(\d+) gen=(\d+).*decoding .*avg=([0-9.]+) t/s")
DS4_FINISH_RE = re.compile(
    r"chat ctx=(\d+)\.\.(\d+):(\d+) gen=(\d+) .*finish=(\S+) ([0-9.]+)s")
DS4_PREFILL_RE = re.compile(r"prefill chunk .*avg=([0-9.]+) t/s")


def parse_ds4_log(lines) -> list[dict]:
    """Parse a ds4-server log into sequential per-request records.

    Decode-only averaging: the last ``decoding ...
    avg=X t/s`` before a ``finish=`` line is that request's decode rate; the
    last ``prefill chunk ... avg=X t/s`` is its prefill rate. Records use
    Sample field names where they exist:
      decode_tps, cold_prefill_tps, completion_tokens, decode_ms, total_ms.
    decode_ms is derived as completion_tokens / decode_tps (decode-only).
    """
    reqs: list[dict] = []
    last_decode = None
    last_prefill = None
    for line in lines:
        if isinstance(line, bytes):
            line = line.decode("utf-8", "replace")
        m = DS4_DECODING_RE.search(line)
        if m:
            last_decode = float(m.group(5))
            continue
        m = DS4_PREFILL_RE.search(line)
        if m:
            last_prefill = float(m.group(1))
            continue
        m = DS4_FINISH_RE.search(line)
        if m:
            gen = int(m.group(4))
            elapsed_ms = float(m.group(6)) * 1000.0
            decode_ms = (gen / last_decode * 1000.0) if last_decode else None
            reqs.append({
                "timing_source": "ds4-log",
                "span_a": int(m.group(1)),
                "span_b": int(m.group(2)),
                "span_n": int(m.group(3)),
                "completion_tokens": gen,
                "finish": m.group(5),
                "decode_tps": last_decode,
                "cold_prefill_tps": last_prefill,
                "decode_ms": decode_ms,
                "total_ms": elapsed_ms,
            })
            last_decode = None
            last_prefill = None
    return reqs


# --------------------------------------------------------------------------
# omlx-usage
# --------------------------------------------------------------------------

def parse_omlx_usage(usage: dict) -> dict:
    """Map an oMLX response ``usage`` object (seconds) to Sample fields."""
    g = usage.get
    ttft_ms = _f(g("time_to_first_token"))
    prefill_ms = _f(g("prompt_eval_duration"))
    decode_ms = _f(g("generation_duration"))
    total_ms = _f(g("total_time"))
    prompt = _i(g("prompt_tokens"))
    completion = _i(g("completion_tokens"))
    details = g("prompt_tokens_details") or {}
    cached = _i(details.get("cached_tokens")) if isinstance(details, dict) else None
    new_pf = None
    if prompt is not None and cached is not None:
        new_pf = max(0, prompt - cached)
    out = {
        "timing_source": "omlx-usage",
        "ttft_ms": ttft_ms * 1000.0 if ttft_ms is not None else None,
        "prefill_ms": prefill_ms * 1000.0 if prefill_ms is not None else None,
        "decode_ms": decode_ms * 1000.0 if decode_ms is not None else None,
        "total_ms": total_ms * 1000.0 if total_ms is not None else None,
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "cached_tokens": cached,
        "new_prefill_tokens": new_pf,
        "decode_tps": _pos(g("generation_tokens_per_second")),
    }
    out["decode_tps"] = decode_rate(completion, out["decode_ms"]) or out["decode_tps"]
    out["cold_prefill_tps"] = cold_prefill_tps(new_pf, out["prefill_ms"])
    out["cached_prefill_tps"] = (cached_prefill_tps(prompt, out["ttft_ms"])
                                 if cached else None)
    return out


# --------------------------------------------------------------------------
# mtplx-stats
# --------------------------------------------------------------------------

def parse_mtplx_stats(stats: dict) -> dict:
    """Map mtplx serve ``mtplx_stats`` (authoritative) to Sample fields.

    Seconds fields: elapsed_s, prompt_eval_time_s, decode_elapsed_s,
    cache_restore_time_s. When decode_elapsed_s is absent, decode time is
    elapsed minus prefill minus cache restore (the engine's own derivation).
    """
    g = stats.get
    prompt = _i(g("prompt_tokens"))
    completion = _i(g("completion_tokens"))
    cached = _i(g("cached_tokens"))
    new_pf = _i(g("new_prefill_tokens"))
    if new_pf is None and prompt is not None and cached is not None:
        new_pf = max(0, prompt - cached)
    prefill_s = _f(g("prompt_eval_time_s"))
    total_s = _f(g("elapsed_s"))
    decode_s = _f(g("decode_elapsed_s"))
    if decode_s is None and total_s is not None and prefill_s is not None:
        restore = max(_f(g("cache_restore_time_s")) or 0.0,
                      _f(g("ssd_restore_s")) or 0.0)
        decode_s = max(0.0, total_s - prefill_s - restore)
    prefill_ms = prefill_s * 1000.0 if prefill_s is not None else None
    decode_ms = decode_s * 1000.0 if decode_s is not None else None
    out = {
        "timing_source": "mtplx-stats",
        "prefill_ms": prefill_ms,
        "decode_ms": decode_ms,
        "total_ms": total_s * 1000.0 if total_s is not None else None,
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "cached_tokens": cached,
        "new_prefill_tokens": new_pf,
        "decode_tps": decode_rate(completion, decode_ms) or _pos(g("tok_s")),
        "end_to_end_tps": _f(g("end_to_end_tok_s")),
    }
    out["cold_prefill_tps"] = cold_prefill_tps(new_pf, prefill_ms)
    out["cached_prefill_tps"] = (cached_prefill_tps(prompt, prefill_ms)
                                 if cached else None)
    return out


# --------------------------------------------------------------------------
# mlxserve-timings
# --------------------------------------------------------------------------

def parse_mlxserve_timings(timings: dict) -> dict:
    """Map the mlx-serve ``timings`` object to Sample fields.

    Object shape (server.zig formatTimingsObject): prompt_n, cached_n,
    prompt_ms, prompt_per_second, predicted_n, predicted_ms,
    predicted_per_second, tokenize_ms. prompt_per_second is the engine's
    compute rate over the tokens actually run (prompt minus cached prefix).
    """
    g = timings.get
    prompt = _i(g("prompt_n"))
    cached = _i(g("cached_n"))
    completion = _i(g("predicted_n"))
    prefill_ms = _f(g("prompt_ms"))
    decode_ms = _f(g("predicted_ms"))
    new_pf = None
    if prompt is not None and cached is not None:
        new_pf = max(0, prompt - cached)
    out = {
        "timing_source": "mlxserve-timings",
        "prefill_ms": prefill_ms,
        "decode_ms": decode_ms,
        "prompt_tokens": prompt,
        "cached_tokens": cached,
        "completion_tokens": completion,
        "new_prefill_tokens": new_pf,
        "decode_tps": decode_rate(completion, decode_ms) or _pos(g("predicted_per_second")),
        "tokenize_ms": _f(g("tokenize_ms")),
    }
    out["cold_prefill_tps"] = (cold_prefill_tps(new_pf, prefill_ms)
                               or _pos(g("prompt_per_second")))
    return out


# --------------------------------------------------------------------------
# client-mono (exploratory fallback)
# --------------------------------------------------------------------------

def parse_client_mono(started_mono, first_token_mono, finished_mono,
                      completion_tokens) -> dict:
    """Client monotonic-clock timings. EXPLORATORY ONLY — never promotion."""
    ttft = total = None
    if started_mono is not None:
        if first_token_mono is not None:
            ttft = (float(first_token_mono) - float(started_mono)) * 1000.0
        if finished_mono is not None:
            total = (float(finished_mono) - float(started_mono)) * 1000.0
    decode_ms = (total - ttft) if (total is not None and ttft is not None) else None
    ttft_ms = ttft if (ttft is not None and ttft >= 0.0) else None
    total_ms = total if (total is not None and total >= 0.0) else None
    decode_ms = decode_ms if (decode_ms is not None and decode_ms >= 0.0) else None
    return {
        "timing_source": "client-mono",
        "exploratory_only": True,
        "ttft_ms": ttft_ms,
        "total_ms": total_ms,
        "decode_ms": decode_ms,
        "completion_tokens": _i(completion_tokens),
        "decode_tps": decode_rate(completion_tokens, decode_ms),
    }


# --------------------------------------------------------------------------
# vllm-metrics (Prometheus counters differenced around one request)
# --------------------------------------------------------------------------

_PROM_LINE = re.compile(
    r'^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([-+0-9.eEinfINFNa]+)\s*$')
_POSITION = re.compile(r'position="(\d+)"')


def cache_hit_unit(labels: str) -> int | None:
    """Prefix-cache hit granularity from ``vllm:cache_config_info`` labels:
    ``cache_hit_alignment_tokens`` when set, else ``effective_attention_block_size``
    (hybrid KV groups with mixed page sizes hit on the larger page; Inkling 2:
    block_size 4, effective 32), else ``block_size``."""
    for key in ("cache_hit_alignment_tokens", "effective_attention_block_size",
                "block_size"):
        m = re.search(r'(?:^|[,{])%s="(\d+)"' % key, labels or "")
        if m and int(m.group(1)) > 0:
            return int(m.group(1))
    return None


def parse_prometheus_text(text: str) -> dict:
    """``{metric_name: value}`` summed over label sets; ``_created`` and
    histogram ``_bucket`` series are skipped. Per-position speculative
    acceptance keeps its position (``name[pos]``). Cache configuration exposes
    the live alignment unit separately from counter values."""
    out: dict = {}
    for line in (text or "").splitlines():
        if not line or line.startswith("#"):
            continue
        m = _PROM_LINE.match(line.strip())
        if not m:
            continue
        name, labels, value = m.group(1), m.group(2) or "", m.group(3)
        if name.endswith("_created") or name.endswith("_bucket"):
            continue
        v = _f(value)
        if v is None:
            continue
        if name == "vllm:cache_config_info":
            unit = cache_hit_unit(labels)
            if unit is not None:
                previous = out.get("resolved_block_size")
                if unit <= 0 or (previous is not None and previous != unit):
                    raise ValueError("invalid or conflicting live cache block sizes")
                out["resolved_block_size"] = unit
        if name.endswith("_per_pos_total"):
            pos = _POSITION.search(labels)
            if pos:
                name = f"{name}[{pos.group(1)}]"
        out[name] = out.get(name, 0.0) + v
    return out


_V = "vllm:"


def _d(before: dict, after: dict, name: str):
    a, b = after.get(_V + name), before.get(_V + name)
    if a is None or b is None:
        return None
    return a - b


def parse_vllm_metrics_delta(before: dict, after: dict) -> dict:
    """Sample fields for ONE request from two ``parse_prometheus_text``
    snapshots. Raises ``ValueError`` unless exactly one request finished
    (and one first token was emitted) between them."""
    finished = _d(before, after, "request_decode_time_seconds_count")
    first = _d(before, after, "time_to_first_token_seconds_count")
    if finished is None or first is None:
        raise ValueError("vllm-metrics: request histograms missing")
    if round(finished) != 1 or round(first) != 1:
        raise ValueError(
            f"vllm-metrics: expected exactly one request between scrapes, "
            f"saw finished={finished:g} first_tokens={first:g}")

    def ms(name):
        v = _d(before, after, name)
        return None if v is None else v * 1000.0

    gen = _d(before, after, "request_generation_tokens_sum")
    prompt = _d(before, after, "request_prompt_tokens_sum")
    computed = _d(before, after, "request_prefill_kv_computed_tokens_sum")
    out = {
        "timing_source": "vllm-metrics",
        "ttft_ms": ms("time_to_first_token_seconds_sum"),
        "queue_ms": ms("request_queue_time_seconds_sum"),
        "engine_prefill_ms": ms("request_prefill_time_seconds_sum"),
        "decode_ms": ms("request_decode_time_seconds_sum"),
        "total_ms": ms("e2e_request_latency_seconds_sum"),
        "completion_tokens": _i(gen),
        "prompt_tokens": _i(prompt),
        "computed_prefill_tokens": _i(computed),
    }
    # prefill_ms keeps the gateway's meaning (arrival → first token), so lab
    # screens and confirm runs report the same prefill span.
    out["prefill_ms"] = out["ttft_ms"]
    out["decode_tps"] = decode_rate(gen, out["decode_ms"])
    drafts = _d(before, after, "spec_decode_num_drafts_total")
    if drafts is not None:
        drafted = _d(before, after, "spec_decode_num_draft_tokens_total")
        accepted = _d(before, after, "spec_decode_num_accepted_tokens_total")
        per_pos = []
        k = 0
        while (_V + f"spec_decode_num_accepted_tokens_per_pos_total[{k}]"
               in after):
            per_pos.append(_i(_d(
                before, after,
                f"spec_decode_num_accepted_tokens_per_pos_total[{k}]")))
            k += 1
        out["spec_decode"] = {
            "drafts": _i(drafts), "draft_tokens": _i(drafted),
            "accepted_tokens": _i(accepted),
            "acceptance_rate": (accepted / drafted
                                if drafted and accepted is not None
                                else None),
            "mean_acceptance_length": (1.0 + accepted / drafts
                                       if drafts and accepted is not None
                                       else None),
            "accepted_per_position": per_pos,
        }
    return out


def parse_vllm_request_metrics(metrics: dict, completion_tokens) -> dict:
    """Request-scoped server timings; safe for overlapping single-stream requests.

    vLLM's time_to_first_token_ms starts at scheduling, excluding queue time.
    Its tokens_per_second includes prefill, so it is not a decode rate.
    """
    if not isinstance(metrics, dict):
        raise ValueError("vllm-request: response metrics missing")
    fields = ("queue_time_ms", "time_to_first_token_ms", "generation_time_ms")
    values = [_f(metrics.get(field)) for field in fields]
    if any(value is None or value < 0 for value in values):
        raise ValueError("vllm-request: finite nonnegative request timings required")
    queue, prefill, decode = values
    generated = _i(completion_tokens)
    if generated is None or generated <= 0:
        raise ValueError("vllm-request: completion token usage missing")
    ttft = queue + prefill
    return {
        "timing_source": "vllm-request",
        "queue_ms": queue, "ttft_ms": ttft, "prefill_ms": ttft,
        "engine_prefill_ms": prefill, "decode_ms": decode,
        "total_ms": ttft + decode, "completion_tokens": generated,
        "decode_tps": decode_rate(generated, decode),
    }


TIMING_SOURCES = {
    "gateway-sqlite": parse_gateway_sqlite_row,
    "ds4-log": parse_ds4_log,
    "omlx-usage": parse_omlx_usage,
    "mtplx-stats": parse_mtplx_stats,
    "mlxserve-timings": parse_mlxserve_timings,
    "client-mono": parse_client_mono,
    "vllm-metrics": parse_vllm_metrics_delta,
    "vllm-request": parse_vllm_request_metrics,
}


def get_timing_source(name: str):
    """Look up a registered timing-source parser by name."""
    try:
        return TIMING_SOURCES[name]
    except KeyError:
        raise KeyError(
            f"unknown timing source {name!r}; known: {sorted(TIMING_SOURCES)}") from None
