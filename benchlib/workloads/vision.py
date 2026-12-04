"""vision: the standard image/video probe for multimodal models.

Seven pinned cases from the ``vision`` media corpus
(``benchlib.corpus.vision``): a text control, three single images (1024x768
PNG, 4000x3000 JPEG, 64x64 PNG), two images in one message, and two 4 s
H.264 videos. Each case is one OpenAI chat request whose content parts carry
the media as ``image_url`` / ``video_url`` data URLs, greedy, 300 tokens,
``chat_template_kwargs {"enable_thinking": false}``; a template that rejects
the thinking switch (HTTP 400) is retried once with the sparkdash thinking-off
fallback body, recorded per case. A case passes when the visible reply
(``message.content``) contains every expected string, case-insensitive, with
underscores, hyphens and whitespace runs read as single spaces.

Fail-closed like correctness: every case is one cell; a failed request, an
empty reply or a missing expected string makes the cell invalid and therefore
the run invalid. Records are written either way. The corpus is verified
against the pinned hashes before anything is planned or sent; a mismatch
refuses to run. The receipt names which modalities (text, image, multi-image,
video) failed: a missing modality fails the gate.

Targets: engine-direct ``raw_post`` (``--target openai`` and lab targets) or a
proxy target's ``post_chat`` (requests carry the proxy's own headers). Latency is client wall time per request: this class is
pass/fail evidence, never a speed number. Media bytes are never persisted;
the receipt binds the run to the corpus manifest and media sha256.

Modality profile. A model whose serving stack declares no input of some
modality (DeepSeek-V4.1: vLLM's processor takes images only, so every video
request is HTTP 400 "At most 0 video(s)") would otherwise fail the gate on a
capability it does not have. Such a model has a reviewed entry in
``MODEL_PROFILES`` (served-id substring, the modalities it serves, why); its
runs plan only those cases. There is still no way to drop a case a model
serves: ``--vision-modalities`` may only add modalities to the profile (e.g.
to check that a new stack now serves video), never remove one. The text
control is always kept. Excluded modalities are recorded in the receipt
(``summary.profile``: probed, excluded, source, reason) and are never counted
as passed: the run is evidence for the probed modalities only.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from typing import Any

from benchlib.core import protocol as protocol_mod
from benchlib.core.model import Cell, Fixture, Sample
from benchlib.core.protocol import CellPlan
from benchlib.corpus import vision as vision_corpus
from benchlib.workloads.runner import (
    OptionsBase,
    begin_run,
    finish_run,
    make_run,
    opt,
)
from benchlib.workloads import sparkdash_protocol as S

WORKLOAD = protocol_mod.WORKLOAD_CLASSES["vision"]
REPLY_CHARS = 400
ERROR_CHARS = 600
TIMEOUT_S = 900.0

MODALITIES = ("text", "image", "multi-image", "video")
# Models whose serving stack declares no input of some modality: (substring of
# the served model id, case-insensitive; modalities probed; why). Explicit
# --vision-modalities overrides.
MODEL_PROFILES = (
    ("deepseek-v4.1", ("text", "image", "multi-image"),
     "image-only: vLLM's DeepSeek-V4.1 processor declares {'image': None} "
     "(deepseek_v41/common/mm_preprocess.py); video requests are HTTP 400 "
     "'At most 0 video(s)'"),
    ("inkling-2-mini", ("text", "image", "multi-image"),
     "image-only: Thinking Machines' model card lists text and image input only "
     "(Inkling2Processor has no video path); video requests are HTTP 400"),
)


def resolve_modalities(model, requested=None) -> dict:
    """The run's modality profile: the model's ``MODEL_PROFILES`` entry, else
    every modality; ``requested`` (list or comma string) may add modalities to
    it but never drop one the profile includes (ValueError), so a candidate
    cannot pass the gate by not asking. The text control is always included."""
    mods, source, reason = set(MODALITIES), "default", None
    for pattern, allowed, why in MODEL_PROFILES:
        if model and pattern in str(model).lower():
            mods, source, reason = set(allowed), f"model-profile:{pattern}", why
            break
    if isinstance(requested, str):
        requested = [x.strip() for x in requested.split(",") if x.strip()]
    if requested:
        bad = sorted(set(requested) - set(MODALITIES))
        if bad:
            raise ValueError(f"vision: unknown modalities {bad}; "
                             f"choose from {','.join(MODALITIES)}")
        dropped = sorted((mods - {"text"}) - set(requested))
        if dropped:
            raise ValueError(f"vision: --vision-modalities cannot drop {dropped}, "
                             f"which {model!r} serves ({source}); a missing modality "
                             f"fails the gate. An image-only model needs a reviewed "
                             f"MODEL_PROFILES entry instead")
        added = set(requested) - mods
        if added:
            mods |= added
            source, reason = f"{source}+option", f"{reason or 'all'}; added {sorted(added)}"
    mods.add("text")
    probed = [m for m in MODALITIES if m in mods]
    return {"probed": probed,
            "excluded": [m for m in MODALITIES if m not in mods],
            "source": source, "reason": reason}


@dataclass
class Options(OptionsBase):
    reps: int = 1
    vision_modalities: str = ""
    corpus_id: str = vision_corpus.CORPUS_ID
    timeout_s: float = TIMEOUT_S
    dry_run: bool = False


def _sha(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def case_body(model, case, corpus) -> dict:
    """The chat request for one case (the campaign protocol, pinned in the
    corpus manifest)."""
    proto = corpus.manifest["protocol"]
    body = {"messages": [{"role": "user",
                          "content": vision_corpus.content_parts(case, corpus)}],
            "max_tokens": proto["max_tokens"],
            "temperature": proto["temperature"],
            "chat_template_kwargs": dict(proto["chat_template_kwargs"])}
    if model:
        body = {"model": model, **body}
    return body


def _norm(text: str) -> str:
    # case-insensitive; "_" and "-" read as spaces, so an identifier-style
    # reply ("LEFT_TO_RIGHT", seen from Qwen3.8-27B greedy 2026-11-09) counts
    return " ".join((text or "").lower().replace("_", " ").replace("-", " ").split())


def judge(reply: str, expect) -> list:
    """Expected entries missing from ``reply`` (case-insensitive; underscores,
    hyphens and runs of whitespace are read as single spaces). An entry that is
    a list is satisfied by any one of its strings and reported as "a|b"."""
    text = _norm(reply)
    missing = []
    for e in expect:
        options = e if isinstance(e, (list, tuple)) else [e]
        if not any(_norm(str(o)) in text for o in options):
            missing.append("|".join(str(o) for o in options))
    return missing


def _poster(target, timeout):
    raw = getattr(target, "raw_post", None)
    if callable(raw):
        return "raw_post", lambda body: raw("/v1/chat/completions", body,
                                            timeout=timeout)
    chat = getattr(target, "post_chat", None)
    if callable(chat):
        return "post_chat", lambda body: chat(body, timeout=timeout)
    raise ValueError("vision needs a target with raw_post (engine-direct, "
                     "e.g. --target openai) or post_chat (a proxy target)")


def _send(post, body):
    """One case request with the thinking-off fallback; never raises."""
    retried = None
    t0 = time.monotonic()
    try:
        status, out = post(body)
        if status == 400 and "chat_template_kwargs" in body:
            status, out = post(S.thinking_off_fallback_body(body))
            retried = "thinking-off-fallback"
    except Exception as exc:  # noqa: BLE001 — a crashed server is the finding
        status, out = f"error: {type(exc).__name__}: {exc}", None
    return status, out, round(time.monotonic() - t0, 3), retried


def _message(out):
    try:
        choice = out["choices"][0]
        message = choice.get("message") or {}
    except (KeyError, IndexError, TypeError):
        return "", "", None
    text = message.get("content") or ""
    reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
    return (text if isinstance(text, str) else json.dumps(text),
            reasoning if isinstance(reasoning, str) else str(reasoning),
            choice.get("finish_reason"))


def _engagement(target) -> dict:
    fn = getattr(target, "engagement_receipt", None)
    return fn({}) if callable(fn) else {"target": getattr(target, "name", "?")}


def _contention(target):
    fn = getattr(target, "contention_receipt", None)
    receipt = fn() if callable(fn) else None
    ok, reason = protocol_mod.gate_contention(receipt, WORKLOAD)
    return ok, reason, (receipt.to_dict() if hasattr(receipt, "to_dict")
                        else receipt)


def _plan(case) -> CellPlan:
    return CellPlan(cell_id=case["id"], arm="measure", cache_state="unknown",
                    context_bucket=None, rep_index=0)


def _probe(run, target, post, model, case, corpus):
    body = case_body(model, case, corpus)
    status, out, latency, retried = _send(post, body)
    reply, reasoning, finish = _message(out) if status == 200 else ("", "", None)
    usage = (out.get("usage") if status == 200 and isinstance(out, dict)
             else None) or {}
    missing = judge(reply, case["expect"]) if status == 200 else list(case["expect"])
    if status != 200:
        problem = f"HTTP {status}" if isinstance(status, int) else str(status)
    elif not reply.strip():
        problem = "empty visible reply" + (" (reasoning only)" if reasoning else "")
    elif missing:
        problem = f"reply missing expected {missing}"
    else:
        problem = None
    error = None
    if status != 200:
        error = (json.dumps(out, ensure_ascii=False) if isinstance(out, (dict, list))
                 else str(out if out is not None else status))[:ERROR_CHARS]
    media = [{"kind": kind, "name": name,
              "sha256": vision_corpus.MEDIA[name]["sha256"],
              "mime": vision_corpus.MEDIA[name]["mime"]}
             for kind, name in vision_corpus.case_modalities(case)]
    correctness = {"ok": problem is None, "pass": problem is None,
                   "case": case["id"], "modality": case["modality"],
                   "expected": list(case["expect"]), "missing": missing,
                   "status": status, "latency_s": latency,
                   "reply": reply[:REPLY_CHARS], "reply_chars": len(reply),
                   "reasoning_chars": len(reasoning), "finish_reason": finish,
                   "usage": usage or None, "retried": retried, "error": error}
    details = usage.get("prompt_tokens_details") or {}
    sample = Sample(cell_id=case["id"], sample_idx=0, status=str(status),
                    total_ms=round(latency * 1000.0, 3),
                    prompt_tokens=usage.get("prompt_tokens"),
                    completion_tokens=usage.get("completion_tokens"),
                    cached_tokens=details.get("cached_tokens"),
                    output_sha256=_sha(reply), correctness_json=correctness,
                    client_json={"case": case["id"], "media": media,
                                 "client_wall_s": latency,
                                 "multimodal_tokens": details.get(
                                     "multimodal_tokens"),
                                 "retried": retried},
                    engagement_json=_engagement(target))
    cell = Cell(run_id=run.run_id, cell_id=case["id"], arm="measure",
                cache_state="unknown", context_bucket=None, output_target=None,
                concurrency=1, rep_index=0, is_warmup=False,
                verdict="invalid" if problem else "valid",
                invalid_reason=problem,
                cell_json={"plan": _plan(case).__dict__, "phase": "probe",
                           "modality": case["modality"], "media": media})
    return cell, sample


def run(workload, target, store, args) -> Any:
    cls = WORKLOAD
    model = opt(args, "model") or getattr(target, "model", None)
    if store is None and not opt(args, "dry_run"):
        raise ValueError("vision_v1.run: store required outside dry-run")
    # Fail closed before anything is planned, sent or written.
    corpus = vision_corpus.load(opt(args, "runtime_dir"))
    timeout = float(opt(args, "timeout_s", default=TIMEOUT_S))
    mode, post = _poster(target, timeout)
    fixtures = [Fixture(corpus_id=vision_corpus.CORPUS_ID, fixture_id=name,
                        sha256=spec["sha256"], tier="vision")
                for name, spec in sorted(vision_corpus.MEDIA.items())]
    fixtures.append(Fixture(corpus_id=vision_corpus.CORPUS_ID,
                            fixture_id="manifest.json",
                            sha256=corpus.manifest_sha256, tier="vision"))
    run = make_run(cls, target, args, arms=["measure"],
                   cache_states=["unknown"], context_buckets=[],
                   concurrency=1, temperature=0.0,
                   seed=int(opt(args, "seed", default=20260923)),
                   corpus_id=vision_corpus.CORPUS_ID, fixtures_used=fixtures,
                   output_target=corpus.manifest["protocol"]["max_tokens"])
    profile = resolve_modalities(model, opt(args, "vision_modalities"))
    cases = [c for c in corpus.cases if c["modality"] in profile["probed"]]
    plan = {"phases": list(cls.phases), "request_path": mode,
            "profile": profile,
            "corpus": corpus.receipt(),
            "protocol": corpus.manifest["protocol"],
            "cases": [{"id": c["id"], "modality": c["modality"],
                       "media": [n for _, n in vision_corpus.case_modalities(c)],
                       "expect": c["expect"]} for c in cases]}
    if opt(args, "dry_run"):
        print(json.dumps({"dry_run": True, "workload": cls.id,
                          "class_version": cls.version, "run_id": run.run_id,
                          **plan}, indent=2, sort_keys=True))
        return run
    begin_run(cls, run, args, arms=["measure"],
              plans=[_plan(c) for c in cases], reps=1, seed=run.workload.seed)
    cells, samples = [], []
    summary = {"plan": plan, "profile": profile}
    ok, reason, receipt = _contention(target)
    summary["contention_start"] = receipt
    t0 = time.monotonic()
    for case in cases:
        cell, sample = _probe(run, target, post, model, case, corpus)
        cells.append(cell)
        samples.append(sample)
    ok_end, reason_end, receipt_end = _contention(target)
    summary["contention_end"] = receipt_end
    summary["elapsed_s"] = round(time.monotonic() - t0, 1)
    if not (ok and ok_end):
        for c in cells:
            if c.verdict == "valid":
                c.verdict = "invalid"
                c.invalid_reason = f"contention: {reason if not ok else reason_end}"
    by_modality: dict = {}
    for c, s in zip(cells, samples):
        by_modality.setdefault(c.cell_json["modality"], []).append(
            bool(s.correctness_json["pass"]))
    summary["cases"] = [{"case": s.cell_id, "pass": s.correctness_json["pass"],
                         "status": s.correctness_json["status"],
                         "latency_s": s.correctness_json["latency_s"],
                         "prompt_tokens": s.prompt_tokens,
                         "missing": s.correctness_json["missing"]}
                        for s in samples]
    summary["passed"] = sum(1 for s in samples if s.correctness_json["pass"])
    summary["total"] = len(samples)
    summary["modalities"] = {m: all(v) for m, v in sorted(by_modality.items())}
    summary["missing_modalities"] = sorted(m for m, v in by_modality.items()
                                           if not all(v))
    summary["invalid_cells"] = [{"cell": c.cell_id, "reason": c.invalid_reason}
                                for c in cells if c.verdict == "invalid"]
    return finish_run(store, run, cells, samples,
                      receipt_extras={"summary": summary})
