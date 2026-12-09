"""benchlib.adapters.omlx — direct oMLX benchmark target.

Talks to a running oMLX server directly (no gateway, no lease):

* **Timing authority**: the ``usage`` object of oMLX's own
  ``/v1/chat/completions`` responses (seconds-based fields), mapped through
  the core ``omlx-usage`` parser — never client-side timing.
* **Cache clears**: the documented admin API, same call pattern as
  ``bench/qwen27b_bench/bench.py`` ``admin_post`` — POST
  ``{base}/admin/api/hot-cache/clear`` and POST
  ``{base}/admin/api/ssd-cache/clear`` with a ``Bearer`` admin key.
* **Model settings**: ``PUT {base}/admin/api/models/{model_id}/settings``
  (partial update — oMLX distinguishes "sent" from "not sent" keys), plus a
  read-back via ``GET {base}/admin/api/models`` (the list embeds per-model
  ``settings``).

Injectable transport and the duck-typed Target/CacheController interfaces
mirror ``benchlib.adapters.openai``. Offline-testable: everything HTTP goes
through ``self.transport``.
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
from benchlib.core.timing import parse_omlx_usage

__all__ = [
    "OmlxError",
    "OmlxTarget",
    "DEFAULT_URL",
    "ENV_URL",
    "ENV_API_KEY",
    "ADMIN_PREFIX",
    "HOT_CACHE_CLEAR",
    "SSD_CACHE_CLEAR",
    "open_target",
]

ENV_URL = "OMLX_URL"
ENV_API_KEY = "OMLX_API_KEY"
DEFAULT_URL = "http://127.0.0.1:8000"

#: Admin API prefix (bench.py: ADMIN = "http://localhost:8000/admin/api").
ADMIN_PREFIX = "/admin/api"
#: Cache-clear endpoints per bench/qwen27b_bench/bench.py admin_post pattern
#: (hot-cache/clear, ssd-cache/clear).
HOT_CACHE_CLEAR = ADMIN_PREFIX + "/hot-cache/clear"
SSD_CACHE_CLEAR = ADMIN_PREFIX + "/ssd-cache/clear"

class OmlxError(TargetError):
    """Any oMLX request failure. Messages are always redacted."""


def omlx_spec(settings: dict) -> dict:
    """The ``spec`` block (same shape as ``derive_spec``) for one model's oMLX
    settings. oMLX sets speculative decoding per model, not by launch flag:
    ``dflash_enabled`` (a DFlash draft model), ``vlm_mtp_enabled`` (an external
    MTP draft model) or ``mtp_enabled`` (the checkpoint's own MTP head; depth
    fixed by ``mtp_fixed_depth``, otherwise adaptive). Empty when off."""
    s = settings or {}
    if s.get("dflash_enabled"):
        spec = {"method": "dflash"}
        if s.get("dflash_draft_model"):
            spec["model"] = s["dflash_draft_model"]
        if s.get("dflash_block_size"):
            spec["block_size"] = s["dflash_block_size"]
        return spec
    if s.get("vlm_mtp_enabled"):
        spec = {"method": "mtp"}
        if s.get("vlm_mtp_draft_model"):
            spec["model"] = s["vlm_mtp_draft_model"]
        if s.get("vlm_mtp_draft_block_size"):
            spec["num_speculative_tokens"] = s["vlm_mtp_draft_block_size"]
        return spec
    if s.get("mtp_enabled"):
        spec = {"method": "mtp"}
        if s.get("mtp_fixed_depth"):
            spec["num_speculative_tokens"] = s["mtp_fixed_depth"]
        else:
            spec["depth"] = "adaptive"
            if s.get("mtp_adaptive_max_depth"):
                spec["max_depth"] = s["mtp_adaptive_max_depth"]
        return spec
    return {}


class OmlxTarget(HttpTarget):
    """Direct oMLX target (Target + CacheController duck types)."""

    name = "omlx"
    ENV_URL, ENV_API_KEY, DEFAULT_URL = ENV_URL, ENV_API_KEY, DEFAULT_URL
    error = OmlxError

    def __init__(self, *, url: str | None = None, api_key: str | None = None,
                 model: str | None = None, host_id: str | None = None,
                 engine: EngineIdentity | None = None, transport=None,
                 timeout_s: float = 600.0, env: dict | None = None):
        super().__init__(url=url, api_key=api_key, model=model, host_id=host_id,
                         transport=transport, timeout_s=timeout_s, env=env)
        self.engine = engine or EngineIdentity(
            name="omlx", timing_source="omlx-usage")
        # Server-echoed usage object of the last send (engine-side truth for
        # receipts). Contains no secrets — the key never enters responses.
        self._last_usage: dict | None = None

    # -- Target interface ----------------------------------------------------

    def send(self, cell, sample_plan) -> Sample:
        """One workload request. Timings come exclusively from the oMLX
        response ``usage`` object (``omlx-usage`` parser); the client wall
        window is recorded separately and never substituted for them."""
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
            raise OmlxError(self._redact(
                f"workload request failed: HTTP {resp.status} {resp.text()}"),
                status=resp.status, body=self._redact(resp.text()))
        payload = self._json(resp)
        usage = payload.get("usage")
        if not isinstance(usage, dict):
            raise OmlxError("oMLX response carries no usage object — "
                            "omlx-usage timing source unverifiable (fail-closed)")
        self._last_usage = usage
        t = parse_omlx_usage(usage)
        kwargs = {k: t[k] for k in _SAMPLE_KEYS if k in t}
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
            "usage_echo_seen": True,
        }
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
            request_key=str(payload.get("id") or request_id),
            started_utc=started.strftime("%Y-%m-%dT%H:%M:%SZ"),
            status=str(resp.status),
            engagement_json=engagement,
            output_sha256=hashlib.sha256(content.encode("utf-8")).hexdigest(),
            client_json=client_json,
            **kwargs,
        )

    # -- CacheController ------------------------------------------------------

    def clear_cache(self) -> dict:
        """Clear BOTH documented oMLX caches (hot in-memory + SSD), one POST
        each, fail-closed on any non-2xx. Engine receipts pass through."""
        hot = self._json(self._request("POST", HOT_CACHE_CLEAR, b"{}"))
        ssd = self._json(self._request("POST", SSD_CACHE_CLEAR, b"{}"))
        return {"cleared": True,
                "endpoints": [HOT_CACHE_CLEAR, SSD_CACHE_CLEAR],
                "engine_receipt": {"hot": hot, "ssd": ssd}}

    # -- model settings --------------------------------------------------------

    def list_models(self) -> list:
        """GET /admin/api/models — the engine's model list."""
        resp = self._request("GET", ADMIN_PREFIX + "/models")
        payload = self._json(resp)
        if isinstance(payload, dict):
            return payload.get("models") or []
        return payload

    def get_model_settings(self, model_id: str) -> dict:
        """Current settings for one model, read back from the engine's model
        list (the settings live inside each ``/admin/api/models`` entry)."""
        for entry in self.list_models():
            if not isinstance(entry, dict):
                continue
            if entry.get("model_id") == model_id or entry.get("id") == model_id:
                return dict(entry.get("settings") or {})
        raise OmlxError(f"model not found in engine model list: {model_id!r}")

    def set_model_settings(self, model_id: str, settings: dict) -> dict:
        """PUT /admin/api/models/{model_id}/settings — partial update (only
        keys present in ``settings`` are touched by the engine)."""
        if not settings:
            raise ValueError("set_model_settings: settings must be non-empty")
        resp = self._request(
            "PUT", f"{ADMIN_PREFIX}/models/{model_id}/settings",
            json.dumps(settings).encode())
        return {"updated": True, "model_id": model_id,
                "settings_sent": dict(settings),
                "engine_receipt": self._json(resp)}

    def toggle_model_setting(self, model_id: str, key: str, value) -> dict:
        """Settings toggle helper: flip one named setting on one model."""
        if not key:
            raise ValueError("toggle_model_setting: key is required")
        return self.set_model_settings(model_id, {key: value})

    # -- receipts / lifecycle ---------------------------------------------------

    def engagement_receipt(self, cell) -> dict:
        """Engagement evidence: engine URL, requested model, and the last
        server-echoed usage object (engine-side truth). Never contains the
        API key."""
        return {
            "target": self.name,
            "engine_url": self.url,
            "requested_model": self.model,
            "timing_source": "omlx-usage",
            "last_usage": self._last_usage,
            "cell_id": _attr(cell, "cell_id"),
            "arm": _attr(cell, "arm"),
        }

    def settings_receipt(self) -> tuple[dict | None, str]:
        """Automatic config capture: the engine's model-settings read-back
        (``/admin/api/models`` entries' ``settings``) — sampling defaults,
        spec/paged-KV knobs as the ENGINE itself reports them — plus the
        ``spec`` block derived from them and the server version from
        ``/api/status``. Unavailable (model not loaded, engine down) ⇒
        provenance debt, never fatal."""
        try:
            settings = self.get_model_settings(self.model)
        except Exception as exc:  # noqa: BLE001 — capture never blocks a run
            return None, f"omlx model settings unavailable: {type(exc).__name__}: {exc}"
        spec = omlx_spec(settings)
        receipt = {"model_settings": settings, "spec": spec,
                   "spec_arms": [spec["method"]] if spec else []}
        try:
            status = self._json(self._request("GET", "/api/status"))
            if isinstance(status, dict) and status.get("version"):
                receipt["server"] = {"version": str(status["version"])}
        except Exception:  # noqa: BLE001 — the version is optional provenance
            pass
        return receipt, "omlx-model-settings"

    def engine_url(self) -> str:
        """The oMLX OpenAI endpoint itself (sparkdash measures the engine
        directly; the caller holds the Mac exclusive lease)."""
        return self.url

    def close(self) -> dict:
        self._last_usage = None
        return {"closed": True}


def open_target(*, model=None, host=None, lease_token=None, url=None,
                out_dir=None, api_key=None, env=None, **_):
    """CLI factory (benchlib.cli --target omlx).

    ``lease_token`` is accepted for interface parity but unused: direct
    engine targets have no gateway lease.
    """
    return OmlxTarget(url=url, api_key=api_key, model=model, host_id=host,
                      env=env)
