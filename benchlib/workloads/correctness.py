"""correctness: the correctness gates (METHODOLOGY §6.4) as a workload class.

Runs against a target with direct engine access (``raw_post`` and ``timed``,
e.g. ``--target openai`` on a vLLM server). Every probe is one cell; a failed probe makes its cell
invalid and therefore the run invalid (fail-closed). Phases:

``short-prompt``
    Token-id prompts of 2–16, 24, 32 and 64 tokens at two offsets of a fixed
    English paragraph (tokenized by the server): a greedy 24-token generation
    and a ``prompt_logprobs`` request whose logprobs must all be finite. This
    is the probe that caught FULL-graph short-prefill corruption on the 27B
    stack (NaN / HTTP 400 at 6–9 tokens). Since v4 the values must also agree
    with the longest probe at the same offset (the probes are prefixes of one
    token sequence): mean |delta| <= 1.0 and max <= 3.0 nats. This caught the
    27B stack returning finite but wrong prompt logprobs for every prompt
    served from a CUDA graph (2026-10-17).
``agreement``
    Eight fixed chat probes across content kinds (code, JSON, prose,
    explanation), greedy, thinking-off requested, 192 tokens, timed through
    engine counters. Models may ignore thinking-off: v5 compares reasoning
    and answer channels independently and rejects empty generations. This
    is generated-output equivalence, not completed-answer quality. Against
    ``--reference-run`` (the session control's correctness
    run): output agreement per probe, and speculative acceptance of the first
    draft position (independent of draft depth) must stay ≥ 80% of the
    control's. Without a reference the run *is* a reference: agreement is
    recorded, not judged, but a speculative config with zero accepted tokens
    still fails.
``long-prompt`` (``--long-prompt N``)
    One request of about N prompt tokens (a docqa document grown to size, a
    short question, 32 output tokens): generation (answer or reasoning) must
    succeed. It does not require a completed answer. A memory regression
    check for changes to chunk size, workspaces, allocator caps and KV dtype.
    The screen runs it on every arm (production has served prompts up to
    225K tokens).
``leak`` (``--leak-check``)
    Request-state leakage: each of several short probes is sent after filler
    request A and after a different filler B, alternating for
    ``LEAK_ROUNDS`` rounds (greedy, same container). A probe *leaks* when its
    output follows the filler: every after-A output agrees, every after-B
    output agrees, and the two differ. A probe that looks like that gets
    ``LEAK_ROUNDS`` more rounds and fails only if the pattern holds across all
    of them. Any other difference is run-to-run noise (vLLM output at
    temperature 0 is not bit-exact; on Flash-Next prompts of 16+ tokens it
    varies between identical isolated requests), recorded as ``noisy`` and not
    judged. This catches per-slot state (n-gram context, Mamba state) that a
    new request inherits from the previous occupant of its slot.
``residue`` (``--residue-sweep N``)
    N observed consecutive prompt lengths of a verbatim-copy task over a docqa
    document, each sent twice; the self-hit is judged by visible-answer coverage.
    An explicit reasoning policy supplies its normal reasoning/answer budget and
    bounds the requested copy to 64 words. Reasoning-only or budget-exhausted
    output never substitutes for the copy. Actual prompt lengths establish the
    coverage; the resolved cache block, when available, establishes whether the
    sweep covered every residue. No prefix-cache self-hit fails closed.

Divergence policy: the production configuration is not bitwise
deterministic across restarts (6-14% of short probes diverge within 16
characters control-vs-control, measured 2026-10-15), and kernel changes
legitimately reorder floating-point sums (a fused-kernel PR: 22-31%). Real
corruption measured 81-100% (wrong PLE ids, garbage output). A probe phase
fails when more than half of its probes diverge within their first 16
characters (class version 2; version 1 used a quarter and failed numerics-only
changes); every divergence is recorded either way.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from typing import Any

from benchlib.core import protocol as protocol_mod
from benchlib.core.model import Cell, Sample
from benchlib.core.protocol import CellPlan
from benchlib.workloads.runner import (
    begin_run,
    finish_run,
    load_fixtures,
    make_run,
    opt,
    select_fixture,
)
from benchlib.core.fixtures import fixture_text
from benchlib.core import verbatim
from benchlib.core.settings import harvest_settings
from benchlib.core.fixtures import exact_prompt

WORKLOAD = protocol_mod.WORKLOAD_CLASSES["correctness"]

PARAGRAPH = (
    "The river town woke slowly that spring. Fishermen checked their nets "
    "along the eastern bank while the baker on Mill Street pulled the first "
    "loaves from an oven older than anyone could remember. Children walked "
    "to the school by the bridge, arguing about whether the ice had really "
    "gone for good this year, and the ferry captain wrote the morning's "
    "water level in a notebook he had kept for thirty-one years. Nobody in "
    "town expected the letter that arrived at noon, addressed to a family "
    "that had left four decades earlier and never written back.")
SHORT_LENGTHS = list(range(2, 17)) + [24, 32, 64]
SHORT_OFFSETS = (0, 40)
EARLY_CHARS = 16
AGREEMENT_PROBES = [
    ("code", "Write a Python function `merge_intervals(intervals)` that merges "
             "overlapping closed intervals and returns them sorted. Include a "
             "docstring and two doctest examples."),
    ("code", "Write a bash script that finds the five largest files under a "
             "directory given as the first argument and prints their sizes in "
             "human-readable form."),
    ("structured", "Return only JSON: an array of four objects describing "
                   "planets with keys name, mass_kg, moons and has_rings."),
    ("structured", "Convert this to a JSON object with keys city, date, "
                   "attendees (array of names) and budget_usd: 'The offsite "
                   "is in Lisbon on 2026-11-03 with Ana, Bo, Chen and Dara; "
                   "budget twelve thousand dollars.'"),
    ("prose", "Write a short paragraph describing an autumn morning in a "
              "small harbour town."),
    ("prose", "Summarize in four sentences why pipeline parallelism adds "
              "latency to single-stream decoding."),
    ("reasoning", "A train leaves at 09:40 and arrives at 13:05 after two "
                  "stops of 7 minutes each. How long was it moving? Explain "
                  "step by step."),
    ("reasoning", "Explain step by step how to compute the greatest common "
                  "divisor of 1071 and 462 with the Euclidean algorithm."),
]
AGREEMENT_TOKENS = 192
RESIDUE_DOC_CHARS = 60000
RESIDUE_TASK = ("\n\nCopy the beginning of the document above verbatim, "
                "starting from its first word. No commentary, only the text.")

__all__ = ["WORKLOAD", "run"]


def _sha(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def _diverge_at(a: str, b: str) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n if (n < len(a) or n < len(b)) else -1   # -1 = identical


def _reference(store, run_id):
    if not run_id:
        return None
    rows = store.query(
        "SELECT cell_id, correctness_json, client_json FROM samples "
        "WHERE run_id=?", [run_id])
    if not rows:
        raise ValueError(f"correctness: reference run {run_id!r} has no "
                         "samples")
    def _obj(value):
        if isinstance(value, str):
            try:
                return json.loads(value)
            except ValueError:
                return {}
        return value or {}
    return {r["cell_id"]: {"correctness": _obj(r.get("correctness_json")),
                           "client": _obj(r.get("client_json"))}
            for r in rows}


def _sample(cell_id, *, status, text, correctness, client, engagement,
            timing=None) -> Sample:
    s = Sample(cell_id=cell_id, sample_idx=0, status=str(status),
               output_sha256=_sha(text), correctness_json=correctness,
               client_json=client, engagement_json=engagement,
               timing_source=(timing or {}).get("timing_source"))
    if timing:
        for f in ("ttft_ms", "decode_ms", "decode_tps"):
            setattr(s, f, timing.get(f))
        s.completion_tokens = timing.get("completion_tokens")
    return s


def _cell(run, plan_id, phase, verdict_reason, extra) -> Cell:
    plan = CellPlan(cell_id=plan_id, arm="measure", cache_state="unknown",
                    context_bucket=None, rep_index=0)
    return Cell(run_id=run.run_id, cell_id=plan_id, arm="measure",
                cache_state="unknown", context_bucket=None, output_target=None,
                concurrency=1, rep_index=0, is_warmup=False,
                verdict="invalid" if verdict_reason else "valid",
                invalid_reason=verdict_reason,
                cell_json={"plan": plan.__dict__, "phase": phase, **extra})


def _engagement(target) -> dict:
    fn = getattr(target, "engagement_receipt", None)
    return fn({}) if callable(fn) else {"target": getattr(target, "name", "?")}


def _contention(target):
    fn = getattr(target, "contention_receipt", None)
    receipt = fn() if callable(fn) else None
    ok, reason = protocol_mod.gate_contention(receipt, WORKLOAD)
    return ok, reason, (receipt.to_dict() if hasattr(receipt, "to_dict")
                        else receipt)


def _prefix_consistency(logprobs: dict) -> dict:
    """Prompt logprobs of a short probe against the longest probe at the same
    offset: the probes are prefixes of one token sequence, so (causal model)
    position i has the same logprob in both, up to kernel/batch-shape noise.
    A probe served from a CUDA graph whose hidden states were overwritten
    before the prompt-logprob read gives finite but different values
    (27B, 2026-10-17), which the finiteness check cannot see. Recorded per
    probe: mean and max absolute difference (nats), judged against the
    class SLOs (v4)."""
    out = {"reference": {}, "probes": {}}
    for off in sorted({o for o, _ in logprobs}):
        lens = sorted(n for o, n in logprobs if o == off)
        if not lens:
            continue
        ref_n = lens[-1]
        ref = logprobs[(off, ref_n)]
        out["reference"][str(off)] = ref_n
        for n in lens[:-1]:
            vals = logprobs[(off, n)]
            pairs = [(a, b) for a, b in zip(vals, ref)
                     if isinstance(a, (int, float)) and math.isfinite(a)
                     and isinstance(b, (int, float)) and math.isfinite(b)]
            if not pairs:
                out["probes"][f"short.{n}@{off}"] = None
                continue
            diffs = [abs(a - b) for a, b in pairs]
            out["probes"][f"short.{n}@{off}"] = {
                "mad": round(sum(diffs) / len(diffs), 4),
                "max": round(max(diffs), 4), "positions": len(diffs)}
    valid = [v for v in out["probes"].values() if v]
    out["worst_mad"] = max((v["mad"] for v in valid), default=None)
    out["worst_max"] = max((v["max"] for v in valid), default=None)
    return out


def _short_prompt(run, target, model, ref, cells, samples, summary,
                  weights_change=False, report_only=()):
    status, tok = target.raw_post("/tokenize", {"model": model,
                                                "prompt": PARAGRAPH})
    if status != 200 or not isinstance(tok, dict) or not tok.get("tokens"):
        raise RuntimeError(f"correctness: /tokenize failed: HTTP {status}")
    ids = list(tok["tokens"])
    probes = []
    for off in SHORT_OFFSETS:
        for n in SHORT_LENGTHS:
            if off + n <= len(ids):
                probes.append((n, off, ids[off:off + n]))
    early = []
    logprobs: dict = {}
    for n, off, prompt in probes:
        cid = f"short.{n}@{off}"
        problems = []
        c1, o1 = target.raw_post("/v1/completions", {
            "model": model, "prompt": prompt, "max_tokens": 24,
            "temperature": 0})
        gen = (o1["choices"][0].get("text") or "") if c1 == 200 else ""
        if c1 != 200:
            problems.append(f"generation HTTP {c1}")
        c2, o2 = target.raw_post("/v1/completions", {
            "model": model, "prompt": prompt, "max_tokens": 1,
            "temperature": 0, "prompt_logprobs": 0})
        plp = "ok"
        values = None
        if c2 != 200:
            plp = f"HTTP {c2}"
        else:
            entries = (o2["choices"][0].get("prompt_logprobs") or [])[1:]
            values = [list(e.values())[0].get("logprob") for e in entries if e]
            logprobs[(off, n)] = values
            if len(values) != len(prompt) - 1:
                plp = f"{len(values)} logprobs for {len(prompt) - 1} positions"
            elif not all(isinstance(v, (int, float)) and math.isfinite(v)
                         for v in values):
                plp = "non-finite prompt logprob"
        if plp != "ok":
            problems.append(f"prompt_logprobs {plp}")
        div = None
        if ref is not None and cid in ref:
            want = (ref[cid]["correctness"] or {}).get("generation", "")
            div = _diverge_at(gen, want)
            if 0 <= div < EARLY_CHARS:
                early.append(cid)
        correctness = {"generation": gen, "prompt_logprobs": plp,
                       "prompt_logprob_values": values,
                       "diverge_at_char": div}
        samples.append(_sample(cid, status=c1, text=gen,
                               correctness=correctness,
                               client={"prompt_tokens": n, "offset": off},
                               engagement=_engagement(target)))
        cells.append(_cell(run, cid, "short-prompt",
                           "; ".join(problems) or None,
                           {"prompt_tokens": n, "offset": off}))
    frac = len(early) / len(probes) if probes else 0.0
    prefix = _prefix_consistency(logprobs)
    summary["prompt_logprob_prefix"] = prefix
    mean_max = WORKLOAD.slos["prompt_logprob_prefix_mean_max_nats"]
    abs_max = WORKLOAD.slos["prompt_logprob_prefix_abs_max_nats"]
    by_id = {c.cell_id: c for c in cells}
    exceeded = []
    for cid, metric in (prefix.get("probes") or {}).items():
        cell = by_id.get(cid)
        if not metric or cell is None or cell.verdict == "invalid":
            continue
        if metric["mad"] > mean_max or metric["max"] > abs_max:
            exceeded.append({"cell": cid, "mad": metric["mad"], "max": metric["max"]})
            if "prefix-consistency" in report_only:
                continue
            cell.verdict = "invalid"
            cell.invalid_reason = (
                f"prompt logprobs disagree with the longest probe at the same "
                f"offset: mean {metric['mad']:.2f} / max {metric['max']:.2f} "
                f"nats (limits {mean_max} / {abs_max})")
    if "prefix-consistency" in report_only:
        prefix["report_only"] = True
        prefix["exceeded"] = exceeded
    summary["short_prompt"] = {
        "probes": len(probes),
        "failed": [c.cell_id for c in cells
                   if c.cell_json.get("phase") == "short-prompt"
                   and c.verdict == "invalid"],
        "early_divergence": early, "early_divergence_fraction": frac}
    if weights_change:
        # A requantized model: agreement is reported above; the gate is the
        # paragraph NLL against the control (longest probe per offset).
        _nll_gate(ref, logprobs, cells, summary,
                  report_only="weights-change-nll" in report_only)
        return
    if frac > WORKLOAD.slos["early_divergence_max_fraction"]:
        for c in cells:
            if c.cell_id in early:
                c.verdict = "invalid"
                c.invalid_reason = (
                    f"diverges from the reference within {EARLY_CHARS} chars "
                    f"on {len(early)}/{len(probes)} short probes")


def _nll_gate(ref, logprobs, cells, summary, report_only=False):
    """--weights-change: mean NLL of the short-probe paragraph, longest probe
    per offset, against the reference run's prompt logprobs. ``report_only``
    (``--report-only weights-change-nll``): measured and recorded, not gated —
    for a requantization whose quality a fidelity-v1 receipt judges instead."""
    mine = theirs = 0.0
    count = 0
    probes = []
    if ref:
        longest = {}
        for (off, n), values in logprobs.items():
            if values and (off not in longest or n > longest[off][0]):
                longest[off] = (n, values)
        for off, (n, values) in sorted(longest.items()):
            cid = f"short.{n}@{off}"
            want = ((ref.get(cid) or {}).get("correctness") or {}).get(
                "prompt_logprob_values")
            if not want or len(want) != len(values):
                continue
            mine -= sum(values)
            theirs -= sum(want)
            count += len(values)
            probes.append(cid)
    limit = WORKLOAD.slos["weights_change_nll_max_ratio"]
    ratio = (mine / theirs) if count and theirs > 0 else None
    summary["short_prompt"]["weights_change"] = {
        "probes": probes, "tokens": count,
        "nll_per_token": mine / count if count else None,
        "reference_nll_per_token": theirs / count if count else None,
        "nll_ratio": ratio, "max_ratio": limit}
    if report_only and ratio is not None:   # no reference: still fails closed below
        summary["short_prompt"]["weights_change"]["report_only"] = True
        summary["short_prompt"]["weights_change"]["exceeded"] = bool(
            ratio is not None and ratio > limit)
        return
    if ratio is None:
        reason = ("--weights-change needs a reference run with prompt logprobs "
                  "for the short-probe paragraph")
    elif ratio > limit:
        reason = (f"paragraph NLL {mine / count:.3f} nats/token is "
                  f"{ratio:.3f}x the control's {theirs / count:.3f} "
                  f"(limit {limit}x)")
    else:
        return
    for c in cells:
        if c.cell_json.get("phase") == "short-prompt" and c.verdict == "valid":
            c.verdict, c.invalid_reason = "invalid", reason


def _chat_output(out):
    message = out["choices"][0].get("message") or {}
    text = message.get("content") or ""
    reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
    return str(text), str(reasoning)


def _agreement(run, target, model, ref, cells, samples, summary,
               weights_change=False):
    drafts = pos0 = accepted = 0
    early, rows = [], []
    for i, (kind, prompt) in enumerate(AGREEMENT_PROBES):
        cid = f"agree.{i}.{kind}"
        body = {"model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": AGREEMENT_TOKENS, "temperature": 0,
                "chat_template_kwargs": {"enable_thinking": False}}
        (status, out), timing = target.timed(
            lambda: target.raw_post("/v1/chat/completions", body))
        text, reasoning = "", ""
        finish_reason = None
        if status == 200:
            text, reasoning = _chat_output(out)
            finish_reason = out["choices"][0].get("finish_reason")
        spec = timing.get("spec_decode") or {}
        if spec:
            drafts += spec.get("drafts") or 0
            accepted += spec.get("accepted_tokens") or 0
            per = spec.get("accepted_per_position") or []
            pos0 += per[0] if per else 0
        div = None
        if ref is not None and cid in ref:
            want = ref[cid]["correctness"] or {}
            differences = (
                _diverge_at(text, want.get("text", "")),
                _diverge_at(reasoning, want.get("reasoning", "")))
            div = min((d for d in differences if d >= 0), default=-1)
            if 0 <= div < EARLY_CHARS:
                early.append(cid)
        rows.append({"cell": cid, "diverge_at_char": div,
                     "answer_chars": len(text), "reasoning_chars": len(reasoning),
                     "finish_reason": finish_reason})
        problem = (f"HTTP {status}" if status != 200 else
                   "empty generated output" if not (text.strip() or reasoning.strip())
                   else None)
        generated = json.dumps({"text": text, "reasoning": reasoning},
                               sort_keys=True, ensure_ascii=False)
        samples.append(_sample(cid, status=status, text=generated,
                               correctness={"text": text, "reasoning": reasoning,
                                            "finish_reason": finish_reason,
                                            "diverge_at_char": div},
                               client={"kind": kind, "spec_decode": spec},
                               engagement=_engagement(target), timing=timing))
        cells.append(_cell(run, cid, "agreement",
                           problem,
                           {"kind": kind}))
    rate0 = pos0 / drafts if drafts else None
    result = {"probes": len(AGREEMENT_PROBES), "drafts": drafts,
              "accepted_tokens": accepted, "first_position_acceptance": rate0,
              "mean_acceptance_length": (1 + accepted / drafts) if drafts
              else None, "divergence": rows, "early_divergence": early}
    acc_problem = None
    if drafts and accepted == 0:
        acc_problem = "speculative acceptance collapsed to 0"
    if ref is not None and rate0 is not None:
        ref_d = ref_p0 = 0
        for cid, r in ref.items():
            if cid.startswith("agree."):
                spec = (r["client"] or {}).get("spec_decode") or {}
                ref_d += spec.get("drafts") or 0
                per = spec.get("accepted_per_position") or []
                ref_p0 += per[0] if per else 0
        ref_rate = ref_p0 / ref_d if ref_d else None
        result["reference_first_position_acceptance"] = ref_rate
        if ref_rate:
            ratio = rate0 / ref_rate
            result["first_position_acceptance_ratio"] = ratio
            if ratio < WORKLOAD.slos["first_position_acceptance_min_ratio"]:
                acc_problem = (f"first-position acceptance {rate0:.2f} is "
                               f"{ratio:.0%} of the control's {ref_rate:.2f}")
    frac = len(early) / len(AGREEMENT_PROBES)
    for c in cells:
        if c.cell_json.get("phase") != "agreement":
            continue
        if acc_problem:
            c.verdict, c.invalid_reason = "invalid", acc_problem
        elif (not weights_change
              and frac > WORKLOAD.slos["early_divergence_max_fraction"]
              and c.cell_id in early):
            c.verdict = "invalid"
            c.invalid_reason = (f"diverges from the reference within "
                                f"{EARLY_CHARS} chars on {len(early)}/"
                                f"{len(AGREEMENT_PROBES)} probes")
    result["acceptance_problem"] = acc_problem
    summary["agreement"] = result


def _residue(run, target, model, store, count, cells, samples, summary,
             policy=None):
    fixture = select_fixture(load_fixtures("default", store), "32k", "docqa")
    doc = fixture_text(fixture)[:RESIDUE_DOC_CHARS]
    thinking = bool(policy and policy.get("thinking"))
    max_tokens = 300
    task = RESIDUE_TASK
    if policy:
        max_tokens = max(max_tokens,
                         int(policy.get("answer_reserve_tokens") or 0)
                         + (int(policy.get("thinking_budget") or 0)
                            if thinking else 0))
    if thinking:
        task += " Stop after the first 64 words."
    settings, _source = harvest_settings(target)  # never raises; None when absent
    unit = (settings or {}).get("resolved_block_size")
    if not unit and callable(getattr(target, "metrics", None)):
        unit = target.metrics().get("resolved_block_size")
    unit = int(unit) if unit else None
    rows, hits = [], 0
    for pad in range(count):
        content = "Document:\n\n" + doc + task + " x" * pad
        body = {"model": model,
                "messages": [{"role": "user", "content": content}],
                "max_tokens": max_tokens, "temperature": 0,
                "chat_template_kwargs": {"enable_thinking": thinking}}
        prime_status, _ = target.raw_post("/v1/chat/completions", body)
        (status, out), timing = target.timed(
            lambda: target.raw_post("/v1/chat/completions", body))
        ans, reasoning, prompt, cached, finish = "", "", None, None, None
        if status == 200:
            ans, reasoning = _chat_output(out)
            finish = out["choices"][0].get("finish_reason")
            usage = out.get("usage") or {}
            prompt = usage.get("prompt_tokens")
            cached = (usage.get("prompt_tokens_details") or {}).get(
                "cached_tokens")
        hits += 1 if cached else 0
        rows.append({"pad": pad, "status": status, "prime_status": prime_status,
                     "prompt_tokens": prompt, "cached_tokens": cached,
                     "ans": ans, "reasoning_chars": len(reasoning),
                     "finish_reason": finish, "timing": timing})
    lengths = [r["prompt_tokens"] for r in rows]
    observed = {n for n in lengths if isinstance(n, int) and n > 0}
    consecutive = (len(observed) == count
                   and max(observed) - min(observed) + 1 == count)
    coverage = {"observed_lengths": len(observed),
                "first": min(observed) if observed else None,
                "last": max(observed) if observed else None,
                "consecutive": consecutive, "resolved_block_size": unit,
                "full_block": bool(unit and consecutive and count >= unit)}
    ref_cov = verbatim.median([verbatim.coverage(r["ans"], doc) for r in rows])
    broken = []
    for r in rows:
        flag, cov, why = verbatim.classify(r["ans"], doc, ref=ref_cov)
        if r["prime_status"] != 200:
            flag, why = "BROKEN", f"priming HTTP {r['prime_status']}"
        elif r["status"] != 200:
            flag, why = "BROKEN", f"HTTP {r['status']}"
        elif thinking and (r["finish_reason"] == "length" or not r["ans"].strip()):
            flag, why = "BROKEN", "reasoning budget exhausted or final answer missing"
        elif bool(r["reasoning_chars"]) != thinking:
            flag, why = "BROKEN", "requested thinking mode not observed in response channels"
        cid = f"residue.{r['pad']}"
        reason = None
        if flag != "ok":
            reason = f"verbatim copy broken ({why})"
            broken.append({"pad": r["pad"], "prompt_tokens": r["prompt_tokens"],
                           "why": why})
        elif not r["cached_tokens"]:
            reason = "no prefix-cache self-hit (condition not exercised)"
        elif not consecutive:
            reason = "observed prompt lengths do not cover the requested consecutive sweep"
        samples.append(_sample(cid, status=r["status"], text=r["ans"],
                               correctness={"coverage": cov, "flag": flag,
                                            "why": why},
                               client={"prompt_tokens": r["prompt_tokens"],
                                       "cached_tokens": r["cached_tokens"],
                                       "reasoning_chars": r["reasoning_chars"],
                                       "finish_reason": r["finish_reason"],
                                       "thinking_policy": policy},
                               engagement=_engagement(target),
                               timing=r["timing"]))
        cells.append(_cell(run, cid, "residue", reason,
                           {"prompt_tokens": r["prompt_tokens"]}))
    summary["residue"] = {"lengths": count, "self_hits": hits,
                          "median_coverage": ref_cov, "broken": broken,
                          "prompt_coverage": coverage,
                          "thinking_policy": policy, "max_tokens": max_tokens}


def _long_prompt(run, target, model, store, tokens, cells, samples, summary):
    fixture = select_fixture(load_fixtures("default", store), "128k", "docqa")
    doc = exact_prompt(fixture, int(tokens * 0.97), salt=f"{run.run_id}:long")
    body = {"model": model,
            "messages": [{"role": "user", "content":
                          doc + "\n\nIn one sentence: what is this document "
                                "about?"}],
            "max_tokens": 32, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}}
    cid = f"long.{tokens}"
    try:
        (status, out), timing = target.timed(
            lambda: target.raw_post("/v1/chat/completions", body,
                                    timeout=1800))
    except Exception as exc:  # noqa: BLE001 — a crashed server is the finding
        status, out, timing = f"error: {exc}", None, {}
    text, reasoning, prompt = "", "", None
    if status == 200:
        text, reasoning = _chat_output(out)
        prompt = (out.get("usage") or {}).get("prompt_tokens")
    reason = None
    if status != 200:
        reason = f"long prompt failed: {status}"
    elif not (text.strip() or reasoning.strip()):
        reason = "long prompt returned no generated output"
    generated = json.dumps({"text": text, "reasoning": reasoning},
                           sort_keys=True, ensure_ascii=False)
    samples.append(_sample(cid, status=status, text=generated,
                           correctness={"text": text, "reasoning": reasoning},
                           client={"prompt_tokens": prompt},
                           engagement=_engagement(target), timing=timing))
    cells.append(_cell(run, cid, "long-prompt", reason,
                       {"prompt_tokens": prompt}))
    summary["long_prompt"] = {"target_tokens": tokens, "prompt_tokens": prompt,
                              "ok": reason is None, "reason": reason,
                              "answer_chars": len(text),
                              "reasoning_chars": len(reasoning),
                              "ttft_ms": timing.get("ttft_ms")}


LEAK_FILLERS = (
    "List twelve prime numbers greater than one thousand, separated by commas.",
    "Translate into French: the train to the coast leaves at seven in the morning.",
)
LEAK_PROBES = [(n, off) for off in SHORT_OFFSETS for n in (3, 5, 8, 16, 32)]
# v3: with two outputs (one per filler) noise that flips between two answers
# looks filler-dependent 1 time in 8; 3 rounds plus 3 confirm rounds put a
# false leak near 2/4096 per noisy probe.
LEAK_ROUNDS = 3


def _leak_pattern(after_a, after_b):
    """'clean' | 'leak' (output follows the filler) | 'noisy'."""
    if len(set(after_a + after_b)) == 1:
        return "clean"
    if len(set(after_a)) == 1 and len(set(after_b)) == 1:
        return "leak"
    return "noisy"


def _leak(run, target, model, cells, samples, summary):
    status, tok = target.raw_post("/tokenize", {"model": model,
                                                "prompt": PARAGRAPH})
    ids = list(tok["tokens"]) if status == 200 and isinstance(tok, dict) else []

    def gen(prompt):
        c, o = target.raw_post("/v1/completions", {
            "model": model, "prompt": prompt, "max_tokens": 24,
            "temperature": 0})
        return (o["choices"][0].get("text") or "") if c == 200 else f"HTTP {c}"

    def filler(text):
        target.raw_post("/v1/chat/completions", {
            "model": model, "messages": [{"role": "user", "content": text}],
            "max_tokens": 48, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}})

    def rounds(prompt, after_a, after_b):
        for _ in range(LEAK_ROUNDS):
            for f, outs in zip(LEAK_FILLERS, (after_a, after_b)):
                filler(f)
                outs.append(gen(prompt))

    leaks, noisy = [], []
    for n, off in LEAK_PROBES:
        prompt = ids[off:off + n]
        after_a, after_b = [], []
        rounds(prompt, after_a, after_b)
        pattern = _leak_pattern(after_a, after_b)
        if pattern == "leak":
            rounds(prompt, after_a, after_b)
            pattern = _leak_pattern(after_a, after_b)
        cid = f"leak.{n}@{off}"
        div = _diverge_at(after_a[0], after_b[0])
        reason = None
        if pattern == "leak":
            reason = (f"output depends on the previous request (diverges at "
                      f"char {div}, consistent over {len(after_a)} rounds)")
            leaks.append(cid)
        elif pattern == "noisy":
            noisy.append(cid)
        samples.append(_sample(cid, status=200, text=after_a[0],
                               correctness={"after_a": after_a,
                                            "after_b": after_b,
                                            "pattern": pattern,
                                            "diverge_at_char": div},
                               client={"prompt_tokens": n, "offset": off},
                               engagement=_engagement(target)))
        cells.append(_cell(run, cid, "leak", reason,
                           {"prompt_tokens": n, "offset": off,
                            "pattern": pattern}))
    summary["leak"] = {"probes": len(LEAK_PROBES), "rounds": LEAK_ROUNDS,
                       "leaking": leaks, "noisy": noisy}


def run(workload, target, store, args) -> Any:
    cls = WORKLOAD
    model = (opt(args, "model") or getattr(target, "model", None))
    if store is None and not opt(args, "dry_run"):
        raise ValueError("correctness_v1.run: store required outside dry-run")
    if not callable(getattr(target, "raw_post", None)) or not callable(
            getattr(target, "timed", None)):
        raise ValueError("correctness needs direct engine access "
                         "(e.g. --target openai on vLLM)")
    run = make_run(cls, target, args, arms=["measure"],
                   cache_states=["unknown"], context_buckets=[],
                   concurrency=1, temperature=0.0,
                   seed=int(opt(args, "seed", default=20260923)),
                   corpus_id="correctness", fixtures_used=[],
                   output_target=None)
    residue = int(opt(args, "residue_sweep", default=0) or 0)
    long_tokens = int(opt(args, "long_prompt", default=0) or 0)
    residue_policy = opt(args, "thinking_policy")
    if residue and residue_policy:
        run.notes.append("residue-thinking-policy:" + json.dumps(
            residue_policy, sort_keys=True))
    plan = {"phases": ["short-prompt", "agreement"]
            + (["leak"] if opt(args, "leak_check") else [])
            + (["long-prompt"] if long_tokens else [])
            + (["residue"] if residue else []),
            "long_prompt_tokens": long_tokens,
            "short_probes": len(SHORT_LENGTHS) * len(SHORT_OFFSETS),
            "agreement_probes": len(AGREEMENT_PROBES),
            "residue_lengths": residue,
            "residue_thinking_policy": residue_policy if residue else None,
            "reference_run": opt(args, "reference_run"),
            "weights_change": bool(opt(args, "weights_change")),
            "report_only": opt(args, "report_only") or None}
    if opt(args, "dry_run"):
        print(json.dumps({"dry_run": True, "workload": cls.id,
                          "class_version": cls.version, "run_id": run.run_id,
                          **plan}, indent=2, sort_keys=True))
        return run
    begin_run(cls, run, args, arms=["measure"], plans=[], reps=1,
              seed=run.workload.seed)
    ref = _reference(store, opt(args, "reference_run"))
    cells, samples, summary = [], [], {"plan": plan}
    ok, reason, receipt = _contention(target)
    summary["contention_start"] = receipt
    t0 = time.monotonic()
    weights_change = bool(opt(args, "weights_change"))
    report_only = tuple(x for x in (opt(args, "report_only") or "").split(",") if x)
    unknown = set(report_only) - {"prefix-consistency", "weights-change-nll"}
    if unknown:
        raise ValueError(f"correctness: unknown --report-only checks {sorted(unknown)}")
    if "weights-change-nll" in report_only and not weights_change:
        raise ValueError("correctness: --report-only weights-change-nll needs --weights-change")
    for x in report_only:
        run.notes.append(f"report-only:{x}")
    if weights_change:
        run.notes.append("weights-change:agreement-reported-nll-gated")
    _short_prompt(run, target, model, ref, cells, samples, summary,
                  weights_change=weights_change, report_only=report_only)
    _agreement(run, target, model, ref, cells, samples, summary,
               weights_change=weights_change)
    if opt(args, "leak_check"):
        _leak(run, target, model, cells, samples, summary)
    if long_tokens:
        _long_prompt(run, target, model, store, long_tokens, cells, samples,
                     summary)
    if residue:
        _residue(run, target, model, store, residue, cells, samples, summary,
                 policy=opt(args, "thinking_policy"))
    ok_end, reason_end, receipt_end = _contention(target)
    summary["contention_end"] = receipt_end
    summary["elapsed_s"] = round(time.monotonic() - t0, 1)
    if not (ok and ok_end):
        for c in cells:
            if c.verdict == "valid":
                c.verdict = "invalid"
                c.invalid_reason = f"contention: {reason if not ok else reason_end}"
    summary["invalid_cells"] = [{"cell": c.cell_id, "reason": c.invalid_reason}
                                for c in cells if c.verdict == "invalid"]
    return finish_run(store, run, cells, samples,
                      receipt_extras={"summary": summary})
