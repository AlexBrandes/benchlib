"""sparkdash: the publicly comparable speed tables (sparkDash protocol).

Reproduces sparkDash's decode and prefill benchmarks exactly
(``benchlib.workloads.sparkdash_protocol``, pinned to sparkDash
``3e6d4ef``), so results sit row for row next to tables published with
sparkDash. Requests go straight to the engine's OpenAI endpoint
(``target.engine_url()``), never through a proxy in front of it.

Phases, in order (one run):

1. ``decode`` — per type (structured, prose, code, json): one 32-token
   warm-up, then one wave per concurrency level (1, 2, 4, 8) of N
   simultaneous streams, greedy, thinking off, output forced to 400 tokens.
   Per wave: aggregate decode tok/s (all decode tokens over earliest first
   token -> latest last token), per-stream mean decode tok/s ((completion
   tokens - 1) over first -> last token), mean TTFT.
2. ``prefill`` — warm-ups at 512 and 4096 tokens, overhead calibration (median
   TTFT of three 16-token prompts), then each size (4k..128k) 3/2/1 times by
   size: salted filler prompt, 8 output tokens; the median-rate sample's
   tokens, prefill tok/s (computed tokens over TTFT minus overhead) and TTFT.
3. ``depth-decode`` — OUR addition, not sparkDash's protocol: decode at long
   context. One stream, the prose prompt after salted filler of each size,
   output forced to 400 tokens; same repeats as prefill; median decode tok/s.

Timing source ``client-stream``: SSE arrival times on the client monotonic
clock, exactly as sparkDash measures (it is the published method; it includes
network latency to the server, which the TTFT overhead calibration absorbs for
prefill). Receipt ``tables`` holds the three published tables.
"""
from __future__ import annotations

import json
import secrets
import threading
import time
import urllib.error
import urllib.request
import uuid
from typing import Any

from benchlib.core import protocol as protocol_mod
from benchlib.core.model import Cell, Sample
from benchlib.core.protocol import CellPlan
from benchlib.workloads.runner import (
    begin_run,
    finish_run,
    make_run,
    opt,
)
from benchlib.workloads import sparkdash_protocol as S

WORKLOAD = protocol_mod.WORKLOAD_CLASSES["sparkdash"]
DEFAULT_CONCURRENCY = [1, 2, 4, 8]
DEFAULT_SIZES = [4096, 8192, 16384, 32768, 65536, 131072]
DEPTH_DECODE_TOKENS = S.DEFAULT_MAX_TOKENS

__all__ = ["WORKLOAD", "run", "stream_request", "depth_prompt",
           "render_tables"]


# ---------------------------------------------------------------------------
# streaming client (runStreamingRequest)
# ---------------------------------------------------------------------------

def _delta_pieces(choice: dict) -> tuple[str, str, int]:
    answer, reasoning, chunks = "", "", 0
    delta = (choice or {}).get("delta")
    if isinstance(delta, dict):
        if isinstance(delta.get("content"), str) and delta["content"]:
            answer = delta["content"]
            chunks += S.estimate_token_count(answer)
        if isinstance(delta.get("reasoning"), str) and delta["reasoning"]:
            reasoning = delta["reasoning"]
            chunks += S.estimate_token_count(reasoning)
        elif (isinstance(delta.get("reasoning_content"), str)
              and delta["reasoning_content"]):
            reasoning = delta["reasoning_content"]
            chunks += S.estimate_token_count(reasoning)
    if not answer and not reasoning and isinstance((choice or {}).get("text"), str) \
            and choice["text"]:
        answer = choice["text"]
        chunks += S.estimate_token_count(answer)
    return answer, reasoning, chunks


class _Endpoint(str):
    """The chat URL plus the target's own request headers (e.g. its API key).
    A ``str`` so every helper that takes a URL passes it through unchanged."""

    def __new__(cls, url: str, headers: dict | None = None):
        obj = super().__new__(cls, url)
        obj.headers = {k: v for k, v in (headers or {}).items()
                       if k.lower() not in ("content-type", "accept")}
        return obj


def _stream_once(url: str, body: dict, timeout: float, start=None) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), method="POST",
        headers={**getattr(url, "headers", {}),
                 "Content-Type": "application/json",
                 "Accept": "text/event-stream"})
    if start is not None:
        start.wait()
    t0 = time.perf_counter()
    t_first = t_last = t_first_content = None
    chunk_tokens = 0
    usage_completion = usage_prompt = None
    cached = 0
    server_ms = server_n = None
    error = None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            event: list[str] = []
            for raw in resp:
                line = raw.decode("utf-8", "replace").rstrip("\r\n")
                if line.strip():
                    event.append(line)
                    continue
                for ev_line in event:
                    trimmed = ev_line.strip()
                    if not trimmed.startswith("data:"):
                        continue
                    data = trimmed[5:].strip()
                    if not data or data == "[DONE]":
                        continue
                    try:
                        obj = json.loads(data)
                    except ValueError:
                        continue
                    if obj.get("error"):
                        detail = obj["error"]
                        if isinstance(detail, dict):
                            detail = detail.get("message", detail)
                        error = f"SSE error: {detail}"[:200]
                    usage = obj.get("usage")
                    if isinstance(usage, dict):
                        if usage.get("completion_tokens") is not None:
                            usage_completion = int(usage["completion_tokens"])
                        if usage.get("prompt_tokens") is not None:
                            usage_prompt = int(usage["prompt_tokens"])
                        c = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
                        if isinstance(c, (int, float)) and c > 0:
                            cached = max(cached, int(c))
                    timings = obj.get("timings")
                    if isinstance(timings, dict):
                        ms, n = timings.get("prompt_ms"), timings.get("prompt_n")
                        if isinstance(ms, (int, float)) and ms > 0 \
                                and isinstance(n, (int, float)) and n > 0:
                            server_ms, server_n = float(ms), int(n)
                        cn = timings.get("cache_n")
                        if isinstance(cn, (int, float)) and cn > 0:
                            cached = max(cached, int(cn))
                    choice = (obj.get("choices") or [None])[0]
                    answer, reasoning, chunks = _delta_pieces(choice)
                    if chunks > 0:
                        now = time.perf_counter()
                        if t_first is None:
                            t_first = now
                        t_last = now
                        if not reasoning and t_first_content is None:
                            t_first_content = now
                        chunk_tokens += chunks
                event = []
    except urllib.error.HTTPError as exc:
        error = f"HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')[:200]}"
    except Exception as exc:  # noqa: BLE001 — recorded per stream, like sparkDash
        error = f"{type(exc).__name__}: {exc}"
    ms = lambda t: (t - t0) * 1000.0 if t is not None else None  # noqa: E731
    ttft = ms(t_first) or 0.0
    completion = usage_completion if usage_completion and usage_completion > 0 \
        else chunk_tokens
    decode_tokens = max(0, completion - (1 if completion > 0 else 0))
    decode_ms = (t_last - t_first) * 1000.0 if (t_first is not None and t_last is not None
                                                and t_last > t_first) else 0.0
    text = "".join(m.get("content", "") for m in body.get("messages", [])
                   if isinstance(m.get("content"), str))
    prompt_tokens = usage_prompt if usage_prompt and usage_prompt > 0 \
        else S.estimate_token_count(text)
    return {
        "t0": t0, "t_first": t_first, "t_last": t_last,
        "ttft_ms": ttft, "ttft_content_ms": ms(t_first_content),
        "completion_tokens": completion, "decode_tokens": decode_tokens,
        "decode_ms": decode_ms,
        "decode_tps": decode_tokens / decode_ms * 1000.0 if decode_ms > 0 and decode_tokens > 0 else 0.0,
        "prefill_tokens": prompt_tokens,
        "prefill_tps": prompt_tokens / ttft * 1000.0 if ttft > 0 and prompt_tokens > 0 else 0.0,
        "cached_tokens": cached, "server_prompt_ms": server_ms,
        "server_prompt_n": server_n, "error": error,
        "total_ms": (time.perf_counter() - t0) * 1000.0,
    }


def stream_request(url: str, body: dict, *, timeout: float, start=None) -> dict:
    """runStreamingRequest with retryOnThinking400 (thinking off)."""
    res = _stream_once(url, body, timeout, start)
    if res["error"] and res["error"].startswith("HTTP 400") \
            and "chat_template_kwargs" in body:
        res = _stream_once(url, S.thinking_off_fallback_body(body), timeout)
        res["retried"] = "thinking-off-fallback"
    return res


# ---------------------------------------------------------------------------
# phases
# ---------------------------------------------------------------------------

def _wave(url, model, kind, concurrency, max_tokens):
    prompts = S.decode_prompts(concurrency, kind)
    start = threading.Event()
    results: list[Any] = [None] * concurrency

    def one(i):
        body = S.wave_request_body(model, prompts[i], max_tokens)
        res = stream_request(url, body, timeout=S.PER_REQUEST_TIMEOUT_S, start=start)
        if res["error"] and res["error"].startswith("HTTP 400"):
            res = stream_request(url, S.strip_fill_force_fields(body),
                                 timeout=S.PER_REQUEST_TIMEOUT_S)
            res["retried"] = "fill-force-fields-stripped"
        res["prompt"] = prompts[i]
        results[i] = res

    threads = [threading.Thread(target=one, args=(i,), daemon=True)
               for i in range(concurrency)]
    for t in threads:
        t.start()
    start.set()
    for t in threads:
        t.join(S.WAVE_TIMEOUT_S)
    results = [r if r is not None else {"error": "wave timeout", "decode_tokens": 0,
                                        "decode_tps": 0, "ttft_ms": 0, "t_first": None,
                                        "t_last": None, "t0": None, "prefill_tokens": 0,
                                        "prefill_tps": 0}
               for r in results]
    return results, S.wave_stats(results)


#: Set per run: the target isolates cold requests with vLLM's ``cache_salt``
#: (vLLM targets). A cold prompt's chat-template preamble and nonce marker are
#: identical across requests; an engine with a small prefix-cache unit
#: (Inkling 2: 16 tokens) otherwise serves them from cache.
_COLD_CACHE_SALT = False


def _cold(body: dict) -> dict:
    return {**body, "cache_salt": secrets.token_hex(16)} if _COLD_CACHE_SALT else body


def _prefill_sample(url, model, tokens, salt=None):
    salt = salt or str(uuid.uuid4())
    prompt = S.build_prefill_prompt(tokens, salt)
    res = stream_request(url, _cold(S.prefill_request_body(model, prompt)),
                         timeout=S.timeout_s_for_size(tokens))
    res.update(target_tokens=tokens, prompt_tokens=res["prefill_tokens"],
               prompt_chars=len(prompt))
    has_timing = res["ttft_ms"] > 0 or (res["server_prompt_ms"] or 0) > 0
    if not res["error"] and not has_timing:
        res["error"] = "No first token"
    return res


def _prefill_measured(url, model, tokens, overhead_ms):
    """runPrefillMeasured: repeats by size, stop at the first failure, the
    median-rate sample is the row."""
    repeats = S.repeats_for_size(tokens)
    good, samples, fail = [], [], None
    for _ in range(repeats):
        sample = _prefill_sample(url, model, tokens)
        samples.append(sample)
        if not sample["error"]:
            rate = S.rate_from_sample(sample, overhead_ms)
            if rate["tps"] > 0:
                good.append({"sample": sample, **rate})
                continue
            sample["error"] = rate.get("reason") or "No prefill rate could be computed"
        fail = sample
        break
    row = {"target_tokens": tokens, "samples": len(good),
           "samples_requested": repeats, "overhead_ms": overhead_ms}
    if not good:
        row.update(prefill_tps=0, error=(fail or {}).get("error", "no sample"))
        return row, samples
    pick = S.pick_median_rate(good)
    s = pick["sample"]
    row.update(prompt_tokens=s["prompt_tokens"], prefill_tps=pick["tps"],
               method=pick["method"], cached_tokens=s["cached_tokens"],
               low_confidence=any(g["low_confidence"] for g in good),
               ttft_ms=s["ttft_ms"], error=None)
    if fail:
        row["notice"] = (f"{len(good)} of {repeats} samples succeeded "
                         f"({fail['error']}); later repeats were skipped")
    return row, samples


def depth_prompt(tokens: int, salt: str) -> str:
    """Decode-at-depth prompt (our addition): salted sparkDash filler sized so
    the whole prompt is ~tokens, then the sparkDash prose prompt."""
    header = f"[depth-decode {salt}]\nIgnore the filler below.\n"
    tail = "\n\n" + S.DECODE_PROSE_PROMPT
    fill = max(1, tokens - S.estimate_token_count(header + tail))
    return header + S.filler_text(fill) + tail


def _depth_row(url, model, tokens):
    repeats = S.repeats_for_size(tokens)
    samples = []
    for _ in range(repeats):
        body = _cold(S.wave_request_body(model, depth_prompt(tokens, str(uuid.uuid4())),
                                         DEPTH_DECODE_TOKENS))
        res = stream_request(url, body, timeout=S.timeout_s_for_size(tokens)
                             + S.PER_REQUEST_TIMEOUT_S)
        if not res["error"] and res["completion_tokens"] != DEPTH_DECODE_TOKENS:
            res["error"] = (f"Expected {DEPTH_DECODE_TOKENS} completion tokens, "
                            f"received {res['completion_tokens']}")
        samples.append(res)
        if res["error"] or res["decode_tokens"] <= 0:
            break
    ok = [s for s in samples if not s["error"] and s["decode_tokens"] > 0]
    row = {"target_tokens": tokens, "samples": len(ok), "samples_requested": repeats}
    if ok:
        row.update(prompt_tokens=S._median([s["prefill_tokens"] for s in ok]),
                   decode_tps=S._median([s["decode_tps"] for s in ok]),
                   ttft_ms=S._median([s["ttft_ms"] for s in ok]),
                   cached_tokens=max(s["cached_tokens"] for s in ok), error=None)
        if len(ok) < repeats:
            row["notice"] = (f"{len(ok)} of {repeats} samples succeeded "
                             f"({samples[-1]['error']}); later repeats were skipped")
    else:
        row.update(decode_tps=0, error=(samples[-1]["error"] or "No decoded tokens")
                   if samples else "no sample")
    return row, samples


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------

def _sample_row(cid, idx, res, *, phase):
    keep = {k: v for k, v in res.items() if k not in ("t0", "t_first", "t_last")}
    if res.get("t0") is not None:
        keep["first_token_offset_ms"] = res["ttft_ms"]
        keep["last_token_offset_ms"] = ((res["t_last"] - res["t0"]) * 1000.0
                                        if res.get("t_last") is not None else None)
    keep["phase"] = phase
    return Sample(cell_id=cid, sample_idx=idx,
                  status="error" if res.get("error") else "200",
                  timing_source="client-stream", ttft_ms=res.get("ttft_ms"),
                  decode_ms=res.get("decode_ms"), total_ms=res.get("total_ms"),
                  prompt_tokens=res.get("prefill_tokens"),
                  completion_tokens=res.get("completion_tokens"),
                  cached_tokens=res.get("cached_tokens"),
                  decode_tps=res.get("decode_tps"), client_json=keep,
                  engagement_json={"phase": phase})


def _clear_receipt() -> dict:
    """How sparkdash isolates cold requests, recorded on every cell: no cache
    clear; prefill and depth prompts carry sparkDash's salt (plus vLLM's
    ``cache_salt`` when the target uses one); decode waves send sparkDash's
    fixed prompts, as the protocol does."""
    return {"cleared": False,
            "strategy": "salted prefill/depth prompts (sparkDash protocol)"
                        + (" + vllm cache_salt" if _COLD_CACHE_SALT else ""),
            "decode_prompts": "fixed (sparkDash protocol)"}


def _cell(run_id, cid, *, bucket, conc, problems, rep=0, payload=None, warmup=False):
    plan = CellPlan(cell_id=cid, arm="measure", cache_state="cold",
                    context_bucket=bucket, concurrency=conc, rep_index=rep,
                    is_warmup=warmup)
    return Cell(run_id=run_id, cell_id=cid, arm="measure", cache_state="cold",
                context_bucket=bucket, concurrency=conc, rep_index=rep,
                is_warmup=warmup, verdict="invalid" if problems else "valid",
                invalid_reason="; ".join(problems) or None,
                cell_json={"plan": plan.__dict__, "receipts": {"clear": _clear_receipt()},
                           **(payload or {})})


def _size_label(tokens: int) -> str:
    return f"{tokens // 1024}k" if tokens % 1024 == 0 else str(tokens)


def run(workload, target, store, args) -> Any:
    cls = WORKLOAD
    model = opt(args, "model") or getattr(target, "model", None)
    global _COLD_CACHE_SALT
    _COLD_CACHE_SALT = getattr(target, "_cache_salt", None) is not None
    levels = [int(x) for x in (opt(args, "concurrency") or DEFAULT_CONCURRENCY)]
    sizes = [int(x) for x in (opt(args, "sizes") or DEFAULT_SIZES)]
    kinds = list(opt(args, "decode_types") or S.DECODE_TYPES)
    unknown = [k for k in kinds if k not in S.DECODE_TYPES]
    if unknown:
        raise ValueError(f"sparkdash decode types are {S.DECODE_TYPES}, not {unknown}")
    phases = list(opt(args, "phases") or ["decode", "prefill", "depth-decode"])
    if store is None and not opt(args, "dry_run"):
        raise ValueError("public_v1.run: store required outside dry-run")
    run = make_run(cls, target, args, arms=["measure"], cache_states=["cold"],
                   context_buckets=[_size_label(s) for s in sizes],
                   concurrency=max(levels), temperature=0.0,
                   seed=int(opt(args, "seed", default=0)),
                   corpus_id=f"sparkdash-{S.SPARKDASH_COMMIT}", fixtures_used=[],
                   output_target=S.DEFAULT_MAX_TOKENS)
    if opt(args, "dry_run"):
        print(json.dumps({"dry_run": True, "workload": cls.id,
                          "class_version": cls.version, "run_id": run.run_id,
                          "phases": phases, "decode_types": kinds,
                          "concurrency": levels, "sizes": sizes}, indent=2))
        return run
    engine_url = getattr(target, "engine_url", None)
    if not callable(engine_url):
        raise ValueError("sparkdash measures the engine directly: the target "
                         "needs engine_url() (e.g. --target openai)")
    base = engine_url().rstrip("/")
    headers_fn = getattr(target, "_headers", None)
    url = _Endpoint(base + "/v1/chat/completions",
                    headers_fn() if callable(headers_fn) else None)
    begin_run(cls, run, args, arms=["measure"], plans=[], reps=1, seed=run.workload.seed)
    cells, samples = [], []
    tables: dict[str, Any] = {"decode": {}, "prefill": [], "depth_decode": []}

    if "decode" in phases:
        for kind in kinds:
            warm_prompt = (S.DECODE_CODE_WARMUP_PROMPT if kind == "code"
                           else S.DECODE_PROMPTS[kind])
            warm = stream_request(url, S.decode_request_body(
                model, warm_prompt, S.WARMUP_MAX_TOKENS), timeout=S.PER_REQUEST_TIMEOUT_S)
            wid = f"decode.{kind}.warmup"
            cells.append(_cell(run.run_id, wid, bucket="short", conc=1, problems=[],
                               warmup=True))
            samples.append(_sample_row(wid, 0, warm, phase="decode-warmup"))
            rows = []
            for c in levels:
                results, stats = _wave(url, model, kind, c, S.DEFAULT_MAX_TOKENS)
                cid = f"decode.{kind}.c{c}"
                problems = []
                if stats["streams_failed"]:
                    problems.append(f"{stats['streams_failed']} of {c} streams failed")
                short = [r for r in results if not r.get("error")
                         and r["completion_tokens"] != S.DEFAULT_MAX_TOKENS]
                if short:
                    problems.append(f"{len(short)} streams did not produce exactly "
                                    f"{S.DEFAULT_MAX_TOKENS} tokens")
                cells.append(_cell(run.run_id, cid, bucket="short", conc=c,
                                   problems=problems, payload={"wave": stats}))
                for i, r in enumerate(results):
                    samples.append(_sample_row(cid, i, r, phase="decode"))
                rows.append({"concurrency": c, **stats})
            tables["decode"][kind] = rows

    if "prefill" in phases or "depth-decode" in phases:
        for i, tokens in enumerate((S.WARMUP_TARGET_TOKENS, S.WARMUP_MID_TOKENS)):
            res = _prefill_sample(url, model, tokens)
            wid = f"prefill.warmup{i}"
            cells.append(_cell(run.run_id, wid, bucket=_size_label(tokens), conc=1,
                               problems=[], warmup=True))
            samples.append(_sample_row(wid, 0, res, phase="prefill-warmup"))

    if "prefill" in phases:
        ttfts = []
        for i in range(S.CALIBRATION_SAMPLES):
            res = _prefill_sample(url, model, S.CALIBRATION_TOKENS)
            samples.append(_sample_row("prefill.calibration", i, res,
                                       phase="prefill-calibration"))
            if not res["error"] and res["ttft_ms"] > 0:
                ttfts.append(res["ttft_ms"])
        overhead = S.round2(S._median(ttfts)) if ttfts else 0.0
        cells.append(_cell(run.run_id, "prefill.calibration", bucket="16", conc=1,
                           problems=[], warmup=True, payload={"overhead_ms": overhead}))
        for tokens in sizes:
            row, ss = _prefill_measured(url, model, tokens, overhead)
            cid = f"prefill.{_size_label(tokens)}"
            problems = [row["error"]] if row.get("error") else []
            cells.append(_cell(run.run_id, cid, bucket=_size_label(tokens), conc=1,
                               problems=problems, payload={"row": row}))
            for j, s in enumerate(ss):
                samples.append(_sample_row(cid, j, s, phase="prefill"))
            tables["prefill"].append(row)

    if "depth-decode" in phases:
        for tokens in sizes:
            row, ss = _depth_row(url, model, tokens)
            cid = f"depth-decode.{_size_label(tokens)}"
            problems = [row["error"]] if row.get("error") else []
            if row.get("cached_tokens"):
                problems.append(f"prompt not cold (cached {row['cached_tokens']})")
            cells.append(_cell(run.run_id, cid, bucket=_size_label(tokens), conc=1,
                               problems=problems, payload={"row": row}))
            for j, s in enumerate(ss):
                samples.append(_sample_row(cid, j, s, phase="depth-decode"))
            tables["depth_decode"].append(row)

    return finish_run(store, run, cells, samples, receipt_extras={
        "protocol": {"source": "sparkDash", "commit": S.SPARKDASH_COMMIT,
                     "endpoint": "engine-direct", "decode_max_tokens": S.DEFAULT_MAX_TOKENS,
                     "depth_decode": "benchlib addition, not sparkDash"},
        "tables": tables})


# ---------------------------------------------------------------------------
# rendering (published-table layout)
# ---------------------------------------------------------------------------

def _ttft(ms):
    if not ms:
        return "—"
    return f"{ms / 1000:.2f} s" if ms >= 1000 else f"{ms:.0f} ms"


def render_tables(receipt: dict, provenance_line: str | None = None) -> str:
    """The published tables: decode per type (concurrent requests | aggregate
    | per request | time to first token), prefill (prompt | tokens | prefill
    speed | time to first token), then our decode-at-depth table."""
    tables = receipt.get("tables") or {}
    cells = {c["cell_id"]: c for c in receipt.get("cells", [])}
    out = []
    if provenance_line:
        out += [provenance_line, ""]
    for kind, rows in (tables.get("decode") or {}).items():
        out += [f"**Decode, {kind}** (sparkDash protocol, {S.DEFAULT_MAX_TOKENS} tokens, "
                "end-of-sequence ignored)", "",
                "| Concurrent requests | Aggregate | Per request | Time to first token |",
                "| ---: | ---: | ---: | ---: |"]
        for r in rows:
            cell = cells.get(f"decode.{kind}.c{r['concurrency']}", {})
            if cell.get("verdict") == "invalid":
                out.append(f"| {r['concurrency']} | invalid: "
                           f"{cell.get('invalid_reason') or 'invalid cell'} | | |")
                continue
            if not r.get("streams_ok"):
                out.append(f"| {r['concurrency']} | failed | | |")
                continue
            out.append(f"| {r['concurrency']} | {r['shown_aggregate_tps']:.1f} tok/s | "
                       f"{r['mean_decode_tps']:.1f} tok/s | {_ttft(r['mean_ttft_ms'])} |")
        out.append("")
    if tables.get("prefill"):
        out += ["**Prefill** (sparkDash protocol, one request)", "",
                "| Prompt | Tokens | Prefill speed | Time to first token |",
                "| ---: | ---: | ---: | ---: |"]
        for r in tables["prefill"]:
            if r.get("error"):
                out.append(f"| {_size_label(r['target_tokens'])} | — | failed: "
                           f"{r['error']} | |")
                continue
            flag = " ⚠" if r.get("low_confidence") else ""
            out.append(f"| {_size_label(r['target_tokens'])} | {r['prompt_tokens']:,} | "
                       f"{r['prefill_tps']:,.0f} tok/s{flag} | {_ttft(r['ttft_ms'])} |")
        out.extend(f"\n{_size_label(r['target_tokens'])}: {r['notice']}"
                   for r in tables["prefill"] if r.get("notice"))
        out.append("")
    if tables.get("depth_decode"):
        out += [f"**Decode at depth** (benchlib addition, not sparkDash: one request, "
                f"prose prompt after filler, {DEPTH_DECODE_TOKENS} tokens)", "",
                "| Context | Tokens | Decode | Time to first token |",
                "| ---: | ---: | ---: | ---: |"]
        for r in tables["depth_decode"]:
            error = r.get("error")
            if not error and not r.get("samples"):
                error = "No successful samples"
            if error:
                out.append(f"| {_size_label(r['target_tokens'])} | — | failed: "
                           f"{error} | |")
                continue
            out.append(f"| {_size_label(r['target_tokens'])} | {r['prompt_tokens']:,.0f} | "
                       f"{r['decode_tps']:.1f} tok/s | {_ttft(r['ttft_ms'])} |")
        out.extend(f"\n{_size_label(r['target_tokens'])}: {r['notice']}"
                   for r in tables["depth_decode"] if r.get("notice"))
        out.append("")
    return "\n".join(out).rstrip() + "\n"
