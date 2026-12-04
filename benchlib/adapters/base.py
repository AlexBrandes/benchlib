"""benchlib.adapters.base — the target interface and shared adapter plumbing.

``Target`` is what every workload needs from an adapter; ``DirectEngineTarget``
adds direct engine access for the classes that bypass the request path
(``correctness``, the eval scorers, ``sparkdash``). Both are
``typing.Protocol`` classes: adapters satisfy them structurally, without
inheriting from them.

``HttpTarget`` is the common base for adapters that talk to one HTTP engine:
URL and API-key resolution from arguments or environment, an injectable
transport, secret redaction, JSON helpers and the cache-controller aliases.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
from typing import Any, Protocol, runtime_checkable

from benchlib.adapters.http import (TargetError, TransportResponse,
                                    UrllibTransport, _attr, redact)
from benchlib.core.model import EngineIdentity, Sample

__all__ = ["Target", "DirectEngineTarget", "HttpTarget", "SAMPLE_TIMING_KEYS",
           "now_utc"]

#: Sample fields a timing-source parse result may fill directly; any other
#: parsed value goes to ``Sample.client_json`` rather than being dropped.
SAMPLE_TIMING_KEYS = ("timing_source", "ttft_ms", "prefill_ms", "decode_ms",
                      "total_ms", "tpot_ms", "prompt_tokens", "completion_tokens",
                      "cached_tokens", "new_prefill_tokens", "cold_prefill_tps",
                      "cached_prefill_tps", "decode_tps")


def now_utc() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


@runtime_checkable
class Target(Protocol):
    """What a workload needs from a target.

    Optional members, used when present: ``acquire()``, ``settings_receipt()
    -> (dict | None, source)``, ``contention_receipt()``, ``cache_state_slack``
    (int), ``model_identity`` / ``host_identity``, ``check_concurrency(levels)``.
    """

    name: str
    host_id: str | None
    engine: EngineIdentity

    def send(self, cell: Any, sample_plan: Any) -> Sample: ...

    def clear_cache(self) -> dict: ...

    def engagement_receipt(self, cell: Any) -> dict: ...

    def close(self) -> dict: ...


@runtime_checkable
class DirectEngineTarget(Target, Protocol):
    """A target that can also reach the engine's own HTTP server."""

    def engine_url(self) -> str: ...

    def raw_post(self, path: str, body: dict,
                 timeout: float | None = None) -> tuple[int, Any]: ...

    def timed(self, fn) -> tuple[Any, dict]: ...


class HttpTarget:
    """Shared plumbing for single-engine HTTP adapters.

    Subclasses set ``name``, ``ENV_URL`` / ``DEFAULT_URL`` (and ``ENV_API_KEY``
    when the engine takes a key) and ``error`` (their exception class).
    """

    name = "http"
    ENV_URL: str | None = None
    ENV_API_KEY: str | None = None
    DEFAULT_URL: str | None = None
    error: type[TargetError] = TargetError

    def __init__(self, *, url: str | None = None, api_key: str | None = None,
                 model: str | None = None, host_id: str | None = None,
                 engine: EngineIdentity | None = None, transport=None,
                 timeout_s: float = 600.0, env: dict | None = None):
        env = os.environ if env is None else env
        url = url or (env.get(self.ENV_URL) if self.ENV_URL else None) or self.DEFAULT_URL
        if not url:
            raise ValueError(f"--target {self.name} needs --url")
        self.url = url.rstrip("/")
        self._api_key = api_key or (env.get(self.ENV_API_KEY) if self.ENV_API_KEY
                                    else None) or None
        self.model = model
        self.host_id = host_id
        self.transport = transport if transport is not None else UrllibTransport()
        self.timeout_s = float(timeout_s)
        if engine is not None:
            self.engine = engine

    # -- context manager / repr -----------------------------------------------

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __repr__(self) -> str:  # never shows the API key
        return (f"<{type(self).__name__} url={self.url!r} model={self.model!r} "
                f"key={'set' if self._api_key else 'unset'}>")

    # -- HTTP -------------------------------------------------------------------

    def _redact(self, text) -> str:
        return redact(text, self._api_key)

    def _headers(self, extra: dict | None = None) -> dict:
        headers = {"content-type": "application/json"}
        if self._api_key:
            headers["authorization"] = f"Bearer {self._api_key}"
        headers.update(extra or {})
        return headers

    def _request(self, method: str, path: str,
                 body: bytes | None = None) -> TransportResponse:
        """One request; any status other than 200/201 raises ``self.error``."""
        resp = self.transport.request(method, self.url + path, self._headers(),
                                      body, self.timeout_s)
        if resp.status not in (200, 201):
            raise self.error(
                self._redact(f"{method} {path} failed: HTTP {resp.status} {resp.text()}"),
                status=resp.status, body=self._redact(resp.text()))
        return resp

    def _json(self, resp: TransportResponse) -> dict:
        try:
            return resp.json()
        except (json.JSONDecodeError, ValueError):
            return {"raw": self._redact(resp.text())}

    # -- cache-controller aliases -----------------------------------------------

    def clear(self) -> dict:
        return self.clear_cache()

    def seed(self, cell) -> dict:
        """Send one minimal request carrying the (already salted) fixture so its
        prefix lands in the cache."""
        sample = self.send(cell, {"sample_idx": _attr(cell, "rep_index", 0),
                                  "max_tokens": 1})
        return {"seeded": True, "cached_tokens": sample.cached_tokens,
                "request_key": sample.request_key}

    def verify(self, sample) -> dict:
        """Cache receipt for one measured sample (engine-reported fields)."""
        return {"cached_tokens": _attr(sample, "cached_tokens"),
                "prompt_tokens": _attr(sample, "prompt_tokens"),
                "timing_source": _attr(sample, "timing_source")}

    def close(self) -> dict:
        return {"closed": True}
