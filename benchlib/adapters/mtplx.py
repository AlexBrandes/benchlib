"""benchlib.adapters.mtplx — direct mtplx serve benchmark target.

Talks to a running ``mtplx serve`` directly (no gateway, no lease):

* **Timing authority**: the ``mtplx_stats`` extension block on every
  response (the engine's own authoritative per-request stats), mapped
  through the core ``mtplx-stats`` parser. A response without
  ``mtplx_stats`` is a hard failure — this adapter has NO client-side
  timing fallback.
* **Cache clear**: ``POST {base}/admin/cache/clear`` (quiesce + clear all
  sessions + MLX buffer cleanup + peak-memory reset, engine receipt
  returned verbatim).
* **Engagement receipts**: built from the server's own stats (generation
  mode, MTP depth/acceptance, cache provenance, scheduler lane) — NEVER
  from launch env or request-side assumptions. Absent stats ⇒ the receipt
  says "unverified", it never guesses.

Injectable transport and the duck-typed Target/CacheController interfaces
mirror ``benchlib.adapters.openai``.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import time
import uuid

from benchlib.adapters.base import SAMPLE_TIMING_KEYS as _SAMPLE_KEYS
from benchlib.adapters.base import HttpTarget
from benchlib.adapters.http import TargetError, _attr
from benchlib.core.model import EngineIdentity, Sample
from benchlib.core.timing import parse_mtplx_stats

__all__ = [
    "MtplxError",
    "MtplxTarget",
    "DEFAULT_URL",
    "ENV_URL",
    "ENV_API_KEY",
    "CACHE_CLEAR_PATH",
    "ENGAGEMENT_STAT_KEYS",
    "open_target",
]

ENV_URL = "MTPLX_URL"
ENV_API_KEY = "MTPLX_API_KEY"
DEFAULT_URL = "http://127.0.0.1:8000"

#: Authoritative cache-clear endpoint (mtplx/server/openai.py
#: ``@app.post("/admin/cache/clear")``).
CACHE_CLEAR_PATH = "/admin/cache/clear"

#: mtplx_stats keys that constitute engagement evidence (server-reported).
#: Mode/spec engagement, cache provenance, scheduler lane, engine seed.
ENGAGEMENT_STAT_KEYS = (
    "generation_mode", "mode", "mtp_depth", "requested_mtp_depth",
    "speculative_depth", "requested_speculative_depth",
    "accepted_by_depth", "drafted_by_depth", "verify_calls",
    "mtp_disabled_reason", "session_cache_hit", "cache_source",
    "ssd_cache_hit", "ssd_cached_tokens", "cache_miss_reason",
    "session_restore_mode", "scheduler_lane", "scheduler_mode",
    "request_id", "server_seed",
)

class MtplxError(TargetError):
    """Any mtplx serve request failure. Messages are always redacted."""


class MtplxTarget(HttpTarget):
    """Direct mtplx serve target (Target + CacheController duck types)."""

    name = "mtplx"
    ENV_URL, ENV_API_KEY, DEFAULT_URL = ENV_URL, ENV_API_KEY, DEFAULT_URL
    error = MtplxError

    def __init__(self, *, url: str | None = None, api_key: str | None = None,
                 model: str | None = None, host_id: str | None = None,
                 engine: EngineIdentity | None = None, transport=None,
                 timeout_s: float = 600.0, env: dict | None = None):
        super().__init__(url=url, api_key=api_key, model=model, host_id=host_id,
                         transport=transport, timeout_s=timeout_s, env=env)
        self.engine = engine or EngineIdentity(
            name="mtplx", timing_source="mtplx-stats")
        # Authoritative mtplx_stats of the last send (server-side truth for
        # engagement receipts).
        self._last_stats: dict | None = None

    # -- Target interface -------------------------------------------------------

    def send(self, cell, sample_plan) -> Sample:
        """One workload request. Timings come EXCLUSIVELY from the response's
        authoritative ``mtplx_stats``; a response without them fails closed
        (no client-timing fallback exists on this adapter)."""
        prompt = _attr(sample_plan, "prompt", _attr(cell, "prompt"))
        messages = _attr(sample_plan, "messages")
        if prompt is not None:
            messages = [{"role": "user", "content": prompt}]
        if not messages:
            raise ValueError("send: sample_plan/cell must carry prompt or messages")
        model = _attr(sample_plan, "model", self.model)
        if not model:
            raise ValueError("send: model required (target.model or sample_plan.model)")
        body = {
            "model": model,
            "messages": messages,
            "max_tokens": _attr(sample_plan, "max_tokens",
                                _attr(cell, "output_target", 128)),
            "temperature": _attr(sample_plan, "temperature",
                                 _attr(cell, "temperature", 0)) or 0,
            "stream": False,
        }
        seed = _attr(sample_plan, "seed", _attr(cell, "seed"))
        if seed is not None:
            body["seed"] = seed
        cell_id = _attr(cell, "cell_id")
        idx = _attr(sample_plan, "sample_idx", 0)
        run_id = _attr(cell, "run_id", _attr(sample_plan, "run_id"))
        request_id = f"benchlib-{cell_id or 'cell'}-{idx}-{uuid.uuid4().hex[:12]}"
        started = _dt.datetime.now(_dt.timezone.utc)
        mono0 = time.monotonic()
        resp = self.transport.request(
            "POST", self.url + "/v1/chat/completions",
            self._headers({"x-request-id": request_id}),
            json.dumps(body).encode(), self.timeout_s)
        wall_ms = (time.monotonic() - mono0) * 1000.0
        if resp.status != 200:
            raise MtplxError(self._redact(
                f"workload request failed: HTTP {resp.status} {resp.text()}"),
                status=resp.status, body=self._redact(resp.text()))
        payload = self._json(resp)
        stats = payload.get("mtplx_stats")
        if not isinstance(stats, dict) or not stats:
            raise MtplxError(
                "response carries no mtplx_stats block — the mtplx adapter "
                "is authoritative-stats-only (fail-closed; no client-timing "
                "fallback)", status=resp.status)
        self._last_stats = stats
        t = parse_mtplx_stats(stats)
        kwargs = {k: t[k] for k in _SAMPLE_KEYS if k in t}
        # Server-observed queueing is its own authoritative field (seconds).
        queue_s = stats.get("queue_wait_s")
        if queue_s is not None:
            try:
                kwargs["queue_ms"] = max(0.0, float(queue_s)) * 1000.0
            except (TypeError, ValueError):
                pass
        extras = {k: v for k, v in t.items()
                  if k not in _SAMPLE_KEYS and v is not None}
        try:
            content = payload["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError):
            content = ""
        content = content if isinstance(content, str) else str(content)
        engagement = {
            "target": self.name,
            "requested_model": model,
            "source": "mtplx_stats (server-reported; never launch env)",
        }
        engagement.update({k: stats[k] for k in ENGAGEMENT_STAT_KEYS
                           if k in stats})
        client_json = {
            "request_id": request_id,
            "client_total_ms": round(wall_ms, 3),
            "answer_text": content,
            "cell_arm": _attr(cell, "arm"),
            "cache_state": _attr(cell, "cache_state"),
            "context_bucket": _attr(cell, "context_bucket"),
        }
        client_json.update(extras)
        return Sample(
            run_id=run_id, cell_id=cell_id, sample_idx=idx,
            request_key=str(stats.get("request_id") or request_id),
            started_utc=started.strftime("%Y-%m-%dT%H:%M:%SZ"),
            status=str(resp.status),
            engagement_json=engagement,
            output_sha256=hashlib.sha256(content.encode("utf-8")).hexdigest(),
            client_json=client_json,
            **kwargs,
        )

    # -- CacheController ---------------------------------------------------------

    def clear_cache(self) -> dict:
        """POST /admin/cache/clear (quiesce + clear all sessions + MLX buffer
        cleanup + peak-memory reset). Engine receipt passes through — it is
        the live proof the boundary was established."""
        receipt = self._json(self._request("POST", CACHE_CLEAR_PATH, b"{}"))
        return {"cleared": True, "endpoint": CACHE_CLEAR_PATH,
                "engine_receipt": receipt}

    def seed(self, cell) -> dict:
        """Send one minimal request carrying the (already salted) fixture so
        the prefix lands in the session cache; receipt out."""
        sample = self.send(cell, {"sample_idx": _attr(cell, "rep_index", 0),
                                  "max_tokens": 1})
        return {"seeded": True,
                "cached_tokens": sample.cached_tokens,
                "session_cache_hit": bool((self._last_stats or {})
                                          .get("session_cache_hit")),
                "cache_source": (self._last_stats or {}).get("cache_source"),
                "request_key": sample.request_key}

    # -- receipts / lifecycle ------------------------------------------------------

    def engagement_receipt(self, cell) -> dict:
        """Engagement evidence from the SERVER's stats of the last completed
        request (mode/MTP/cache/scheduler fields). Before any request the
        receipt says unverified — engagement is never assumed."""
        stats = self._last_stats
        receipt = {
            "target": self.name,
            "engine_url": self.url,
            "requested_model": self.model,
            "timing_source": "mtplx-stats",
            "cell_id": _attr(cell, "cell_id"),
            "arm": _attr(cell, "arm"),
            "source": "mtplx_stats (server-reported; never launch env)",
        }
        if not stats:
            receipt["verified"] = False
            receipt["note"] = ("no completed request yet — engagement "
                               "unverified (fail-closed)")
            return receipt
        receipt["verified"] = True
        receipt["stats"] = {k: stats[k] for k in ENGAGEMENT_STAT_KEYS
                            if k in stats}
        return receipt

    def close(self) -> dict:
        self._last_stats = None
        return {"closed": True}


def open_target(*, model=None, host=None, lease_token=None, url=None,
                out_dir=None, api_key=None, env=None, **_):
    """CLI factory (benchlib.cli --target mtplx).

    ``lease_token`` is accepted for interface parity but unused: direct
    engine targets have no gateway lease.
    """
    return MtplxTarget(url=url, api_key=api_key, model=model, host_id=host,
                       env=env)
