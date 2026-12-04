"""benchlib.adapters.llamacpp — semantic-control llama-server target.

Direct OpenAI-compatible chat (``/v1/chat/completions``) against a local
llama.cpp server, intended for CORRECTNESS / semantic checks (output
sha, refusal checks, consistency), not promotion-grade timing.

Timing honesty (contract §3 principle 1): timing_source is always
``client-mono``, which ``benchlib.core.timing.EXPLORATORY_ONLY_SOURCES``
marks exploratory. This adapter NEVER claims server-authoritative
timing: even if the response body carries server-side timing fields,
they are ignored, and every engagement receipt says
``server_timing_claimed: False``. There is no cache-clear endpoint and
no KV-dir trick claimed: ``clear_cache()`` returns an honest
``cleared: False`` receipt; cold state is the caller's responsibility
(fresh server or salted prompts).
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import uuid

from benchlib.core.model import EngineIdentity, Sample
from benchlib.core.timing import parse_client_mono

from benchlib.adapters.base import HttpTarget, now_utc as _now_utc
from benchlib.adapters.chat import usage_counts
from benchlib.adapters.http import TargetError, _attr

__all__ = [
    "LlamaCppTarget",
    "LlamaCppError",
    "ENV_URL",
    "DEFAULT_URL",
    "open_target",
]

ENV_URL = "BENCHLIB_LLAMACPP_URL"
DEFAULT_URL = "http://127.0.0.1:8080"

CHAT_SUFFIX = "/v1/chat/completions"


class LlamaCppError(TargetError):
    """Direct llama-server request failure."""


class LlamaCppTarget(HttpTarget):
    """Semantic-only llama.cpp chat target; client-monotonic timing."""

    name = "llamacpp"
    semantic_only = True
    claims_server_timing = False

    ENV_URL, DEFAULT_URL = ENV_URL, DEFAULT_URL
    error = LlamaCppError

    def __init__(self, *, url=None, model=None, transport=None,
                 timeout_s=600.0, env=None):
        super().__init__(url=url, model=model, transport=transport,
                         timeout_s=timeout_s, env=env)
        self.engine = EngineIdentity(
            name="llama.cpp", timing_source="client-mono",
            flags={"semantic_only": "true"})

    # -- request path ---------------------------------------------------------

    def send(self, cell, sample_plan) -> Sample:
        """One non-streaming chat request; client-monotonic timing only.

        Server-side timing fields in the response (if any) are ignored —
        token counts from ``usage`` are recorded, timings are not.
        """
        messages = _attr(sample_plan, "messages")
        if not messages:
            prompt = _attr(sample_plan, "prompt")
            if prompt is None:
                raise LlamaCppError(
                    "sample_plan carries neither messages nor prompt")
            messages = [{"role": "user", "content": prompt}]
        body = {
            "model": self.model or _attr(sample_plan, "model") or "default",
            "messages": messages,
            "max_tokens": _attr(sample_plan, "max_tokens", 128),
            "temperature": _attr(sample_plan, "temperature", 0.0),
            "stream": False,
        }
        seed = _attr(sample_plan, "seed")
        if seed is not None:
            body["seed"] = seed

        started_mono = time.monotonic()
        window_start_ms = int(time.time() * 1000)
        resp = self.transport.request(
            "POST", self.url + CHAT_SUFFIX,
            {"content-type": "application/json"},
            json.dumps(body).encode("utf-8"), self.timeout_s)
        finished_mono = time.monotonic()
        window_end_ms = int(time.time() * 1000)
        if resp.status != 200:
            raise LlamaCppError(f"llama-server chat failed: HTTP {resp.status} "
                                f"{resp.text()[:200]}")
        payload = resp.json()
        choice = (payload.get("choices") or [{}])[0]
        content = ((choice.get("message") or {}).get("content")) or ""
        counts = usage_counts(payload.get("usage"))

        mono = parse_client_mono(started_mono, None, finished_mono,
                                 counts["completion_tokens"])
        request_id = f"benchlib-{uuid.uuid4().hex[:12]}"
        engagement = {
            "target": self.name,
            "url": self.url,
            "requested_model": self.model,
            "semantic_control_only": True,
            "server_timing_claimed": False,
            "exploratory_only": True,
            "timing_source": "client-mono",
            "cell_id": _attr(cell, "cell_id"),
            "arm": _attr(cell, "arm"),
        }
        client_json = {
            "request_id": request_id,
            "exploratory_only": True,
            "client_total_ms": mono.get("total_ms"),
            "window_start_ms": window_start_ms,
            "window_end_ms": window_end_ms,
            "cache_state": _attr(cell, "cache_state"),
            "arm_mode": _attr(cell, "arm_mode"),
        }
        return Sample(
            cell_id=_attr(cell, "cell_id"),
            sample_idx=_attr(sample_plan, "sample_idx", 0),
            request_key=request_id,
            started_utc=_now_utc(),
            status=str(resp.status),
            timing_source="client-mono",
            ttft_ms=mono.get("ttft_ms"),
            total_ms=mono.get("total_ms"),
            decode_ms=mono.get("decode_ms"),
            decode_tps=mono.get("decode_tps"),
            **counts,
            engagement_json=engagement,
            output_sha256=hashlib.sha256(content.encode("utf-8")).hexdigest(),
            client_json=client_json,
        )

    # -- cache / engagement / lifecycle -----------------------------------------

    def clear_cache(self) -> dict:
        return {"cleared": False,
                "strategy": "none",
                "note": "llamacpp adapter is semantic-control only; cold "
                        "cells MUST use salt nonces or a fresh server and "
                        "assert cached_tokens==0"}

    def engagement_receipt(self, cell) -> dict:
        return {"target": self.name, "url": self.url,
                "requested_model": self.model,
                "engine": "llama.cpp",
                "semantic_control_only": True,
                "server_timing_claimed": False,
                "timing_source": "client-mono",
                "cell_id": _attr(cell, "cell_id"),
                "arm": _attr(cell, "arm")}

    def settings_receipt(self) -> tuple[dict | None, str]:
        """Automatic config capture: llama-server ``GET /props`` (server
        params + default generation settings). Unavailable ⇒ recorded as
        provenance debt, never fatal."""
        try:
            resp = self.transport.request(
                "GET", self.url + "/props", {}, b"", self.timeout_s)
            if resp.status != 200:
                return None, f"llama.cpp /props: HTTP {resp.status}"
            return {"props": resp.json()}, "llama.cpp /props"
        except Exception as exc:  # noqa: BLE001 — capture never blocks a run
            return None, f"error: {type(exc).__name__}: {exc}"

    def close(self) -> dict:
        return {"closed": True}


def open_target(*, model=None, host=None, lease_token=None, url=None,
                out_dir=None, **_):
    """CLI factory (benchlib.cli --target llamacpp)."""
    return LlamaCppTarget(url=url, model=model)
