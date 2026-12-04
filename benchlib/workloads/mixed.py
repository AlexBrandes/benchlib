"""mixed: decode streams under a long prefill (mixed prefill/decode contention).

``concurrency`` starts every stream together, so all streams prefill and
then decode in lockstep and the mixed phase is never isolated. This class
measures it: N background streams are decoding steadily when one long, cold
prompt arrives; the cell records what the background streams see while that
prompt prefills, and the arrival's own TTFT.

Per cell (arrival bucket × background streams N × rep). N = 0 is the
reference: the arrival alone, the TTFT the SLO ratio is taken against.

1. N streaming chat requests with long outputs (``max_tokens`` 1536, thinking
   off) start; the arrival waits until each has streamed ``WARM_CHUNKS``
   chunks (steady decode).
2. The arrival — a salted docqa document of the bucket's size plus a short
   question, 64 output tokens, streaming — is sent.
3. Window = [arrival sent, arrival's first token]. For each background stream:
   chunks received in the window (engine steps it advanced), the largest and
   p95 inter-chunk gap inside the window, and its median gap before the
   arrival (steady state).

Timing source: ``client-stream`` — SSE chunk arrival times on the client
monotonic clock. Per-token latency under contention is what users see, but it
is client-observed, so mixed results are screen/exploratory grade;
compare arms within one session. Chunks are engine steps: with speculative
decoding a chunk can carry several tokens.

Summary per (bucket, N): median arrival TTFT, median of background p95 /
max gaps in the window, background steps per window-second, steady gap, and
the background streams' speculative acceptance.

Sampling (v3): ``--temperature`` (default 0) and ``--top-p`` apply to the
background streams and the arrival. ``--structured-outputs`` adds a permissive
``structured_outputs`` regex (matches any text) to every request: the
grammar-constrained path agent traffic takes under strict tool calling, which
can affect speculative drafting differently from unconstrained requests. Run
the class both greedy and at the model's recommended sampling: a collapse of
speculative acceptance when several distinct streams decode together may show
only under sampling. Runs pair in ``compare`` only with the same sampling.

Acceptance (v3): once every background stream is decoding, and before the
arrival is sent, the engine's own speculative counters are scraped across a
``STEADY_WINDOW_S`` window (``target.metrics()``; the CMP gateway target
reads the pinned placement's engine under the run's own lease). The window
holds exactly the N background streams decoding together, so acceptance is
recorded per N. Engines without speculative counters record
``no-spec-counters``; a target that cannot read the engine records
``unmeasured``, and such a run cannot promote.

SLOs (v2, ``WORKLOAD.slos``), judged per (bucket, N >= 1) cell on medians:

- starvation: arrival TTFT <= ``ttft_ratio_max`` x the bucket's N = 0 TTFT;
- smoothness: background p95 gap in the window <= ``stall_p95_max_ms``;
- stream-starved (2026-11-12): no background stream may go through a window
  longer than ``stall_p95_max_ms`` without a single step (median over cells
  of the per-cell count). The smoothness median pools streams, so a fully
  starved stream beside a healthy one only reads as half a stall;
- acceptance (v3): at N >= 2 the background acceptance rate is at least
  ``acceptance_ratio_min`` x the same bucket's N = 1 rate, and an N = 1 cell
  that drafted but accepted nothing is a violation. Across runs ``slo_compare``
  also rejects a candidate whose rate in any cell is below
  ``acceptance_regression_min`` x the baseline's.

Mixed load is a trade-off (a larger prefill share starves running streams,
a smaller one delays the arrival), so a plain "no metric regresses" rule
fails every change. ``compare --gate`` on two mixed runs instead rejects a
candidate that violates an SLO the baseline met in that cell (a stall where the
baseline starved the arrival does not count as met), or that raises the number
of violations (``slo_compare``); it promotes one with fewer and none new.
"""
from __future__ import annotations

import json
import secrets
import statistics
import threading
import time
import urllib.request
import uuid
from typing import Any

from benchlib.core import fixtures as fixtures_mod
from benchlib.core import protocol as protocol_mod
from benchlib.core.model import Cell, Sample
from benchlib.core.protocol import CellPlan
from benchlib.workloads.runner import (
    begin_run,
    bucket_tokens,
    finish_run,
    load_fixtures,
    make_run,
    opt,
    reps_policy,
    run_purpose,
    select_fixture,
)

WORKLOAD = protocol_mod.WORKLOAD_CLASSES["mixed"]
BACKGROUND_PROMPTS = [
    "Write a long, detailed essay on the history of maritime navigation, "
    "from early coastal sailing to satellite positioning.",
    "Explain in depth how a modern CPU executes instructions, covering "
    "pipelining, caches, branch prediction and out-of-order execution.",
    "Write a detailed travel guide to the coastal towns of northern Spain, "
    "with history, food and walking routes.",
    "Describe, step by step and in depth, how a large bridge is designed, "
    "engineered and built.",
]
# Background stream budget: each stream must outlast the arrival's prefill
# window. 1,536 was sized for slower engines; GLM-5.3-Flash at ~110 tok/s per
# stream outlived it on 64k arrivals (raised to 4,096 on 2026-11-14; the value
# is recorded in every receipt).
BACKGROUND_TOKENS = 4096
WARM_CHUNKS = 24
ARRIVAL_TOKENS = 64
DEFAULT_BUCKETS = ["16k", "64k"]
DEFAULT_STREAMS = [0, 1, 2, 4]
DEFAULT_REPS = 3
#: Seconds of steady N-stream decode, before the arrival, over which the
#: engine's speculative counters are differenced.
STEADY_WINDOW_S = 3.0

__all__ = ["WORKLOAD", "run", "stream_chat", "slo_table", "slo_compare",
           "acceptance_regressions", "acceptance_source", "spec_window"]


def stream_chat(url: str, headers: dict, body: dict, *, on_chunk=None,
                stop=None, timeout: float = 1800.0) -> dict:
    """POST a streaming chat completion; return chunk times (monotonic s)."""
    body = dict(body, stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request(
        url + "/v1/chat/completions", data=json.dumps(body).encode(),
        headers={"content-type": "application/json", **(headers or {})},
        method="POST")
    t0 = time.monotonic()
    times, usage, status = [], None, None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        status = resp.status
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except ValueError:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            delta = (choices[0].get("delta") or {}) if choices else {}
            if delta.get("content") or delta.get("reasoning_content") \
                    or delta.get("reasoning"):
                now = time.monotonic()
                times.append(now)
                if on_chunk:
                    on_chunk(now)
            if stop is not None and stop.is_set():
                break
    return {"status": status, "t0": t0, "times": times, "usage": usage}


def _gaps(times):
    return [b - a for a, b in zip(times, times[1:])]


def _p95(values):
    if not values:
        return None
    s = sorted(values)
    return s[min(len(s) - 1, int(round(0.95 * (len(s) - 1))))]


def _sampling_fields(sampling: dict) -> dict:
    """Request fields for the run's sampling (no per-request seed: production
    clients send none, and a seed switches vLLM to per-request generators)."""
    out = {"temperature": float(sampling.get("temperature") or 0.0)}
    if sampling.get("top_p") is not None:
        out["top_p"] = float(sampling["top_p"])
    if sampling.get("structured_outputs") == "permissive-regex":
        # Grammar-constrained decoding that admits any text: exercises the
        # structured-output path (agent tool calls under strict tool calling)
        # without changing what the streams write.
        out["structured_outputs"] = {"regex": PERMISSIVE_REGEX}
    return out


_SPEC = "vllm:spec_decode_"
#: --structured-outputs: a regex that matches any text.
PERMISSIVE_REGEX = "[\\s\\S]*"


def spec_window(before: dict | None, after: dict | None) -> dict | None:
    """Speculative counters differenced over one window, or None when the
    engine exposes none (not a speculative engine)."""
    if not before or not after or _SPEC + "num_drafts_total" not in after:
        return None
    d = lambda k: after.get(_SPEC + k, 0.0) - before.get(_SPEC + k, 0.0)
    return {"drafts": int(round(d("num_drafts_total"))),
            "draft_tokens": int(round(d("num_draft_tokens_total"))),
            "accepted_tokens": int(round(d("num_accepted_tokens_total"))),
            "accepted_pos0": int(round(d(
                "num_accepted_tokens_per_pos_total[0]")))}


def _steady_acceptance(target) -> dict:
    """Scrape the engine's counters across STEADY_WINDOW_S of steady decode."""
    metrics = getattr(target, "metrics", None)
    if not callable(metrics):
        return {"source": "unmeasured: target exposes no engine metrics"}
    try:
        before = metrics()
        time.sleep(STEADY_WINDOW_S)
        after = metrics()
    except Exception as exc:  # noqa: BLE001 — recorded, judged at run level
        return {"source": f"unmeasured: {type(exc).__name__}: {exc}"}
    spec = spec_window(before, after)
    if spec is None:
        return {"source": "no-spec-counters"}
    return {"source": "engine-metrics", "window_s": STEADY_WINDOW_S, **spec}


def _headers(target) -> dict:
    fn = getattr(target, "_headers", None)
    h = fn() if callable(fn) else {}
    h.pop("content-type", None)
    return h


def _cell(target, model, fixture, bucket, n, rep, run_id, sampling=None,
          background_tokens=BACKGROUND_TOKENS):
    sampling_fields = _sampling_fields(sampling or {})
    # A longer background budget (--background-tokens, for fast decoders whose
    # 1,536-token streams finish inside a long arrival's window) also sets
    # ignore_eos, so a stream cannot end early on a natural stop.
    # With such a budget the background streams are also stopped once the
    # arrival has finished (well after its first token), so a long budget
    # costs no extra wall time per cell.
    long_bg = background_tokens != BACKGROUND_TOKENS
    bg_extra = {"ignore_eos": True} if long_bg else {}
    bg_stop = threading.Event() if long_bg else None
    url = target.url.rstrip("/")
    headers = _headers(target)
    warm = threading.Semaphore(0)
    counts = [0] * n
    results = [None] * n
    lock = threading.Lock()

    def bg(i):
        def on_chunk(_t):
            with lock:
                counts[i] += 1
                if counts[i] == WARM_CHUNKS:
                    warm.release()
        body = {"model": model,
                "messages": [{"role": "user", "content":
                              f"[{run_id}:{bucket}:{n}:{rep}:{i}] "
                              + BACKGROUND_PROMPTS[i % len(BACKGROUND_PROMPTS)]}],
                "max_tokens": background_tokens, **sampling_fields, **bg_extra,
                "chat_template_kwargs": {"enable_thinking": False}}
        try:
            results[i] = stream_chat(url, headers, body, on_chunk=on_chunk,
                                     stop=bg_stop)
        except Exception as exc:  # noqa: BLE001
            results[i] = {"error": str(exc), "times": []}
            warm.release()

    threads = [threading.Thread(target=bg, args=(i,), daemon=True)
               for i in range(n)]
    for t in threads:
        t.start()
    for _ in range(n):  # N = 0: the arrival alone (SLO reference)
        warm.acquire(timeout=600)
    # All N streams are now decoding together: the acceptance window.
    steady = _steady_acceptance(target) if n else None
    salt = f"{run_id}:mixed:{bucket}:{n}:{rep}:{uuid.uuid4().hex[:8]}"
    prompt = fixtures_mod.exact_prompt(fixture, bucket_tokens(bucket), salt=salt)
    arrival_body = {"model": model,
                    "messages": [{"role": "user", "content": prompt +
                                  "\n\nIn one sentence: what is this about?"}],
                    "max_tokens": ARRIVAL_TOKENS, **sampling_fields,
                    "chat_template_kwargs": {"enable_thinking": False}}
    if getattr(target, "_cache_salt", None) is not None:
        # vLLM cache_salt: the arrival's template preamble + nonce marker are shared
        # with every other request, and a small prefix-cache unit would serve them.
        arrival_body["cache_salt"] = secrets.token_hex(16)
    arrival = stream_chat(url, headers, arrival_body)
    if bg_stop is not None:
        bg_stop.set()
    for t in threads:
        t.join(timeout=1800)
    a0 = arrival["t0"]
    a1 = arrival["times"][0] if arrival["times"] else None
    per_stream = []
    for r in results:
        times = (r or {}).get("times") or []
        pre = [t for t in times if t < a0]
        inside = [t for t in times if a1 is not None and a0 <= t <= a1]
        # gaps that overlap the window: from the last chunk before it through
        # the first chunk after it
        span = ([pre[-1]] if pre else []) + inside + \
            ([t for t in times if a1 is not None and t > a1][:1])
        wgaps = _gaps(span)
        per_stream.append({
            "chunks_total": len(times),
            "steps_in_window": len(inside),
            "window_max_gap_ms": max(wgaps) * 1000 if wgaps else None,
            "window_p95_gap_ms": (_p95(wgaps) * 1000) if wgaps else None,
            "steady_gap_ms": (statistics.median(_gaps(pre[-WARM_CHUNKS:])) * 1000
                              if len(pre) > 2 else None),
            "finished_before_arrival_ttft": bool(times and a1 and times[-1] < a1),
            "error": (r or {}).get("error"),
        })
    return {
        "arrival_ttft_ms": (a1 - a0) * 1000 if a1 else None,
        "arrival_prompt_tokens": ((arrival.get("usage") or {}).get("prompt_tokens")),
        "arrival_cached_tokens": (((arrival.get("usage") or {}).get(
            "prompt_tokens_details") or {}).get("cached_tokens")),
        "window_s": (a1 - a0) if a1 else None,
        "background": per_stream,
        "steady_spec_decode": steady,
    }


def summarize(rows) -> dict:
    """Medians per ``"16k/n4"`` group over ``(bucket, n, cell result)`` rows.

    Callers pass valid cells only: an invalid cell's numbers (a background
    stream that finished inside the window, a warm arrival) are not a
    measurement of the cell, so a group with no valid cell has no entry."""
    groups: dict = {}
    for bucket, n, res in rows:
        groups.setdefault(f"{bucket}/n{n}", []).append(res)
    med = lambda xs: statistics.median(xs) if xs else None
    summary = {}
    for key, rs in groups.items():
        bgs = [s for r in rs for s in r["background"]]
        summary[key] = {
            "arrival_ttft_ms": med([r["arrival_ttft_ms"] for r in rs
                                    if r["arrival_ttft_ms"]]),
            "bg_window_p95_gap_ms": med([s["window_p95_gap_ms"] for s in bgs
                                         if s["window_p95_gap_ms"]]),
            "bg_window_max_gap_ms": med([s["window_max_gap_ms"] for s in bgs
                                         if s["window_max_gap_ms"]]),
            "bg_steps_per_window_s": med([s["steps_in_window"] / r["window_s"]
                                          for r in rs for s in r["background"]
                                          if r["window_s"]]),
            "bg_steady_gap_ms": med([s["steady_gap_ms"] for s in bgs
                                     if s["steady_gap_ms"]]),
            # Per-stream fairness: the bg_* medians above pool every stream,
            # so one stream that gets no step at all through the arrival's
            # prefill reads as "half a stall" at N = 2 (GLM-5.3 2026-11-12:
            # 16k/n2 p95 9 s = the median of a 17.7 s starved stream and a
            # 0.7 s healthy one). Medians over cells of the worst stream's p95
            # and of the number of streams with no step inside the window.
            "bg_worst_window_p95_gap_ms": med([
                max(gs) for r in rs
                for gs in [[s["window_p95_gap_ms"] for s in r["background"]
                            if s["window_p95_gap_ms"]]] if gs]),
            "bg_starved_streams": med([_starved(r) for r in rs if r["background"]]),
            **_pooled_acceptance(rs),
        }
    return summary


def _starved(res: dict) -> int:
    """Background streams of one cell that advanced no step inside the window
    although it lasted longer than the stall SLO (a short window can hold no
    step without anyone being starved)."""
    limit_s = float(WORKLOAD.slos["stall_p95_max_ms"]) / 1000.0
    if not res.get("window_s") or res["window_s"] <= limit_s:
        return 0
    return sum(1 for s in res["background"]
               if not s.get("error") and s["steps_in_window"] == 0)


def _pooled_acceptance(rs) -> dict:
    """Acceptance pooled over a group's steady windows (token-weighted)."""
    wins = [w for r in rs for w in [r.get("steady_spec_decode")]
            if w and w.get("source") == "engine-metrics"]
    drafted = sum(w["draft_tokens"] for w in wins)
    drafts = sum(w["drafts"] for w in wins)
    return {
        "bg_acceptance_rate": (sum(w["accepted_tokens"] for w in wins) / drafted
                               if drafted else None),
        "bg_first_position_acceptance": (
            sum(w["accepted_pos0"] for w in wins) / drafts if drafts else None),
        "bg_acceptance_drafts": drafts if wins else None,
        # Tokens emitted per verify step (accepted drafts + the bonus token)
        # and drafts proposed per step: what decode speed follows, and the
        # width that makes per-draft acceptance rates comparable or not.
        "bg_tokens_per_step": ((sum(w["accepted_tokens"] for w in wins) + drafts)
                               / drafts if drafts else None),
        "bg_draft_width": drafted / drafts if drafts else None,
    }


def slo_table(summary: dict, slos: dict | None = None) -> dict:
    """Per (bucket, N >= 1) cell: TTFT ratio to the bucket's N = 0 arrival,
    stall p95, and which SLOs it violates. ``summary`` is the receipt's
    ``{"16k/n4": {...}}`` map. A cell whose bucket has no N = 0 reference
    is unmeasured, not a violation, and is left out."""
    slos = slos or WORKLOAD.slos
    ratio_max = float(slos["ttft_ratio_max"])
    stall_max = float(slos["stall_p95_max_ms"])
    acc_min = float(slos.get("acceptance_ratio_min", 0.5))
    out = {}
    for key, cell in summary.items():
        bucket, n = key.split("/n")
        if int(n) == 0:
            continue
        ref = (summary.get(f"{bucket}/n0") or {}).get("arrival_ttft_ms")
        if not ref:
            continue
        ttft = cell.get("arrival_ttft_ms")
        stall = cell.get("bg_window_p95_gap_ms")
        ratio = (ttft / ref) if ttft and ref else None
        violations = []
        if ratio is None or ratio > ratio_max:
            violations.append("starvation")
        if stall is None or stall > stall_max:
            violations.append("stall")
        starved = cell.get("bg_starved_streams")
        if starved:
            # Older receipts have no such field and are not scored on it.
            violations.append("stream-starved")
        acc = cell.get("bg_acceptance_rate")
        acc_ref = (summary.get(f"{bucket}/n1") or {}).get("bg_acceptance_rate")
        acc_ratio = None
        if int(n) == 1:
            # drafted but accepted nothing: a collapse, never a slow config
            if acc == 0 and cell.get("bg_acceptance_drafts"):
                violations.append("acceptance")
        elif acc_ref:
            acc_ratio = (acc / acc_ref) if acc is not None else None
            if acc_ratio is None or acc_ratio < acc_min:
                violations.append("acceptance")
        out[key] = {"ttft_ms": ttft, "ttft_ratio": ratio,
                    "stall_p95_ms": stall,
                    "worst_stream_stall_p95_ms": cell.get("bg_worst_window_p95_gap_ms"),
                    "starved_streams": starved, "acceptance_rate": acc,
                    "acceptance_ratio_to_n1": acc_ratio,
                    "tokens_per_step": cell.get("bg_tokens_per_step"),
                    "draft_width": cell.get("bg_draft_width"),
                    "violations": violations}
    return out


def acceptance_regressions(base: dict, cand: dict,
                           floor: float | None = None) -> list:
    """Cells whose candidate acceptance fell below ``floor`` x the baseline's
    (or went unmeasured where the baseline measured it).

    Per-draft acceptance rates compare only at the same draft width: a
    speculative method that proposes more drafts per step (DFlash2 k=7 vs MTP
    k=4) accepts a smaller share of more drafts. Where the two runs' widths
    differ by half a draft or more, the floor applies to tokens emitted per
    verify step instead (27B engine switch, 2026-11-09: rate 0.21 vs 0.37 at
    3.32 vs 2.68 tokens per step)."""
    floor = float(WORKLOAD.slos["acceptance_regression_min"]
                  if floor is None else floor)
    out = []
    for key in sorted(set(base) & set(cand)):
        bw = (base[key] or {}).get("draft_width")
        cw = (cand[key] or {}).get("draft_width")
        if bw and cw and abs(bw - cw) >= 0.5:
            b = (base[key] or {}).get("tokens_per_step")
            c = (cand[key] or {}).get("tokens_per_step")
            if b and c is not None and c < floor * b:
                out.append(f"{key}:tokens/step {c:.2f} < {floor:g} x baseline "
                           f"{b:.2f} (draft width {cw:.1f} vs {bw:.1f})")
            elif b and c is None:
                out.append(f"{key}:tokens/step unmeasured (baseline {b:.2f})")
            continue
        b = (base[key] or {}).get("acceptance_rate")
        c = (cand[key] or {}).get("acceptance_rate")
        if not b:
            continue
        if c is None:
            out.append(f"{key}:acceptance unmeasured (baseline {b:.3f})")
        elif c < floor * b:
            out.append(f"{key}:acceptance {c:.3f} < {floor:g} x baseline "
                       f"{b:.3f}")
    return out


def slo_compare(base: dict, cand: dict, *, same_model: bool = True,
                models: tuple | None = None) -> dict:
    """Gate a candidate's slo_table against a baseline's (same cells).

    Relative acceptance (``acceptance_regressions``) only compares one target
    model with itself (a version or speculative-method change). Two different
    models (``same_model=False``, e.g. Inkling 2 Mini replacing Qwen3.8-27B on
    a card) have different per-step costs, drafters and tokenizers, so their
    tokens per step say nothing about a regression; it is skipped and recorded.
    The candidate's own collapse check (acceptance at N streams vs N = 1, an
    absolute "acceptance" violation in ``slo_table``) and every absolute SLO
    still apply.

    A violation is *new* where the baseline met that SLO, with one exception:
    the stall SLO is not measurable in a cell where the baseline starved the
    arrival (a starved prompt barely prefills, so the running streams barely
    share steps with it, and the baseline's small stall is an artifact). A
    stall violation there is therefore not new. A starvation violation where
    the baseline only stalled still is. (The plain per-metric rule rejected a
    candidate that fixed a starved cell, 2026-10-16, 64k/n2: baseline 24.4 s
    TTFT / 299 ms stall -> 12.9 s / 449 ms.)"""
    def _is_new(cell_base: dict, slo: str) -> bool:
        had = (cell_base or {}).get("violations", [slo])
        if slo in had:
            return False
        return not (slo == "stall" and "starvation" in had)
    new = sorted(f"{k}:{v}" for k, c in cand.items()
                 for v in c.get("violations", []) if _is_new(base.get(k), v))
    count = lambda t: sum(len(c.get("violations", [])) for c in t.values())
    missing = sorted(set(base) ^ set(cand))
    regressed = acceptance_regressions(base, cand) if same_model else []
    if missing:
        decision, why = "reject", f"cells differ between runs: {missing}"
    elif regressed:
        decision, why = "reject", f"acceptance regressions: {regressed}"
    elif new:
        decision, why = "reject", f"new SLO violations: {new}"
    elif count(cand) > count(base):
        decision, why = "reject", "more SLO violations than the baseline"
    elif count(cand) < count(base):
        decision, why = "promote", (f"SLO violations {count(base)} -> "
                                    f"{count(cand)}, none new")
    else:
        decision, why = "hold", f"same SLO violations ({count(cand)})"
    # The gate is relative, so a baseline that fails an SLO everywhere lets
    # every candidate that fails it too pass ("hold" / "promote"). GLM-5.3
    # failed starvation and stall in every cell from 11-02 on, unnoticed. The
    # candidate's absolute failures are therefore always listed, and named in
    # the reason whenever the decision is not a reject.
    absolute = sorted(f"{k}:{v}" for k, c in cand.items() for v in c.get("violations", []))
    if absolute and decision != "reject":
        why += (f"; ABSOLUTE SLO FAILURES remain ({len(absolute)}): "
                + ", ".join(absolute))
    if not same_model:
        why += ("; relative acceptance not compared: different target models"
                + (f" ({models[0]} vs {models[1]})" if models else ""))
    return {"decision": decision, "reason": why,
            "acceptance_compared": same_model,
            "absolute_violations": absolute,
            "violations_baseline": count(base),
            "violations_candidate": count(cand), "new_violations": new,
            "acceptance_regressions": regressed}


def run(workload, target, store, args) -> Any:
    cls = WORKLOAD
    model = opt(args, "model") or getattr(target, "model", None)
    buckets = list(opt(args, "contexts") or DEFAULT_BUCKETS)
    streams = [int(x) for x in (opt(args, "concurrency") or DEFAULT_STREAMS)]
    purpose = run_purpose(args)
    reps = int(opt(args, "reps") or DEFAULT_REPS)
    # mixed builds its own plan, so the purpose-aware minimum is enforced
    # here (screen/exploratory may run thin; confirm purposes may not)
    protocol_mod.validate_reps(cls, reps, purpose)
    if store is None and not opt(args, "dry_run"):
        raise ValueError("mixed.run: store required outside dry-run")
    if not getattr(target, "url", None):
        raise ValueError("mixed needs an HTTP target (e.g. --target openai)")
    temperature = float(opt(args, "temperature", default=0.0))
    background_tokens = int(opt(args, "background_tokens") or BACKGROUND_TOKENS)
    top_p = opt(args, "top_p")
    sampling = {"temperature": temperature,
                "top_p": None if top_p is None else float(top_p)}
    if opt(args, "structured_outputs"):
        sampling["structured_outputs"] = "permissive-regex"
    fixtures = load_fixtures("default", store)
    used = [select_fixture(fixtures, b, "docqa") for b in buckets]
    run = make_run(cls, target, args, arms=["measure"], cache_states=["cold"],
                   context_buckets=buckets, concurrency=max(streams),
                   temperature=temperature,
                   seed=int(opt(args, "seed", default=20260923)),
                   corpus_id="default", fixtures_used=used,
                   output_target=None, purpose=purpose)
    plan = [(b, n, r) for b in buckets for n in streams for r in range(reps)]
    if opt(args, "dry_run"):
        print(json.dumps({"dry_run": True, "workload": cls.id,
                          "class_version": cls.version, "run_id": run.run_id,
                          "purpose": run.purpose,
                          "buckets": buckets, "background_streams": streams,
                          "sampling": sampling,
                          "reps": reps,
                          "reps_policy": reps_policy(cls, run.purpose, reps),
                          "cells": len(plan)}, indent=2))
        return run
    begin_run(cls, run, args, arms=["measure"], plans=[], reps=reps,
              seed=run.workload.seed)
    cells, samples, rows = [], [], []
    for (bucket, n, rep), fixture in ((p, used[buckets.index(p[0])]) for p in plan):
        cid = f"mixed.{bucket}.n{n}.r{rep}"
        res = _cell(target, model, fixture, bucket, n, rep, run.run_id,
                    sampling, background_tokens)
        bg = res["background"]
        problems = []
        if res["arrival_ttft_ms"] is None:
            problems.append("arrival produced no tokens")
        if res["arrival_cached_tokens"]:
            problems.append(f"arrival not cold (cached {res['arrival_cached_tokens']})")
        if any(b["error"] for b in bg):
            problems.append("background stream error")
        if any(b["finished_before_arrival_ttft"] for b in bg):
            problems.append("a background stream finished inside the window")
        plan_obj = CellPlan(cell_id=cid, arm="measure", cache_state="cold",
                            context_bucket=bucket, concurrency=n, rep_index=rep)
        cells.append(Cell(run_id=run.run_id, cell_id=cid, arm="measure",
                          cache_state="cold", context_bucket=bucket,
                          concurrency=n, rep_index=rep, is_warmup=False,
                          verdict="invalid" if problems else "valid",
                          invalid_reason="; ".join(problems) or None,
                          cell_json={"plan": plan_obj.__dict__, **res}))
        samples.append(Sample(
            cell_id=cid, sample_idx=0, status="200",
            timing_source="client-stream", ttft_ms=res["arrival_ttft_ms"],
            prompt_tokens=res["arrival_prompt_tokens"],
            cached_tokens=res["arrival_cached_tokens"],
            client_json=res, engagement_json={"target": getattr(target, "name", "?")}))
        if not problems:
            rows.append((bucket, n, res))
    summary = summarize(rows)
    sources = sorted({(r.get("steady_spec_decode") or {}).get("source")
                      for _, n, r in rows if n} - {None})
    return finish_run(store, run, cells, samples,
                      receipt_extras={"summary": summary,
                                      "slo": slo_table(summary),
                                      "sampling": sampling,
                                      "background_tokens": background_tokens,
                                      "acceptance_source": acceptance_source(
                                          sources),
                                      "reps": reps,
                                      "reps_policy": reps_policy(
                                          cls, run.purpose, reps)})


def acceptance_source(sources: list) -> str:
    """One run-level acceptance source from the cells' steady windows:
    ``engine-metrics`` only when every measured window read the engine."""
    if not sources:
        return "unmeasured: no background windows"
    if sources == ["engine-metrics"] or sources == ["no-spec-counters"]:
        return sources[0]
    bad = [s for s in sources if s.startswith("unmeasured")]
    return bad[0] if bad else "mixed: " + ",".join(sources)
