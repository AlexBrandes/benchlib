"""benchlib.adapters.mlxserve — direct mlx-serve benchmark target.

Talks to a running mlx-serve (Ollama-compatible HTTP) directly:

* **Timing authority**: the ``timings`` object the server attaches to its
  completion responses (``prompt_n``/``cached_n``/``prompt_ms``/
  ``predicted_n``/``predicted_ms``/…, measured around the forward passes —
  never the HTTP round-trip, which folds
  in queueing and transport). Mapped through the core
  ``mlxserve-timings`` parser. A response without ``timings`` fails closed.
* **Cold cache**: mlx-serve exposes no cache-clear endpoint, so cold cells
  carry a UNIQUE NONCE per request (the nonce
  leads the user content so the prompt can never hit a prefix cache
  entry); the ``cached_tokens == 0`` boundary is enforced by
  ``protocol.gate_cache_boundary`` on the resulting Sample.
* **Spec-mode receipts**: the engaged mode is read from the SERVER's own
  log lines — the per-request ``  pld=enabled (…)`` / ``  drafter=enabled
  (…)`` / ``  mtp=enabled (…)`` reports (and ``disabled``/``off`` forms),
  falling back to the boot-default ``… speculative decoding: ENABLED`` /
  ``MTP: forced ON`` lines — NEVER from launch env. No line ⇒ unverifiable.

``log_source`` (any callable returning the server log lines) is injectable
for offline tests. Transport/Target/CacheController duck types mirror
``benchlib.adapters.openai``.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import re
import time
import uuid

from benchlib.adapters.base import SAMPLE_TIMING_KEYS as _SAMPLE_KEYS
from benchlib.adapters.base import HttpTarget
from benchlib.adapters.http import TargetError, _attr
from benchlib.core.cache_state import salt_prefix, SALT_MARKER
from benchlib.core.model import EngineIdentity, Sample
from benchlib.core.timing import parse_mlxserve_timings

__all__ = [
    "MlxServeError",
    "MlxServeTarget",
    "parse_spec_log",
    "engagement_from_log",
    "DEFAULT_URL",
    "ENV_URL",
    "CACHE_CLEAR_PATH",
    "SPEC_REQUEST_FLAGS",
    "open_target",
]

ENV_URL = "MLX_SERVE_URL"
DEFAULT_URL = "http://127.0.0.1:11434"

#: mlx-serve's route table has no admin cache endpoint; the clear is probed
#: honestly and the receipt tells the caller cold relies on the nonce.
CACHE_CLEAR_PATH = "/admin/cache/clear"

#: Per-request spec engagement lines the server actually emits
#: (src/server.zig): "  pld=enabled (draft_len=8, key_len=64)",
#: "  drafter=disabled (logprobs requested)", "  mtp=off (ctx 131072 >
#: --max-mtp-ctx 8192)", "  mtp=enabled (streaming, depth=2)", …
SPEC_REQUEST_RE = re.compile(
    r"^\s*(?P<mode>pld|drafter|dflash|mtp)=(?P<state>enabled|disabled|off)\b"
    r"(?:\s*\((?P<detail>[^)]*)\))?")

#: Boot-default lines (col 0): "PLD speculative decoding: ENABLED (…;
#: default for new requests)" and "MTP: forced ON for MoE targets (…)".
SPEC_BOOT_RE = re.compile(
    r"^(?P<mode>PLD|Drafter|DFlash) speculative decoding:\s*ENABLED"
    r"(?:\s*\((?P<detail>[^)]*)\))?")
SPEC_BOOT_MTP_RE = re.compile(
    r"^MTP:\s*forced ON\b[^\n(]*(?:\((?P<detail>[^)]*)\))?")

#: Per-request body flags selecting the mode (all three are sent explicitly
#: per request). DFlash is boot-selected, not per-request.
SPEC_REQUEST_FLAGS = {"pld": "enable_pld", "drafter": "enable_drafter",
                      "mtp": "enable_mtp"}
#: Arm labels accepted on a cell for request-side spec selection.
SPEC_ARM_MODES = frozenset({"serial", "pld", "drafter", "mtp", "dflash"})

class MlxServeError(TargetError):
    """Any mlx-serve request failure. Messages are always redacted."""


# ---------------------------------------------------------------------------
# spec-mode log receipts (never launch env)
# ---------------------------------------------------------------------------

def parse_spec_log(lines) -> list:
    """Extract spec-decode engagement events from mlx-serve server log
    lines, in order. Each event: ``{mode, state, detail, scope, line_no}``
    with ``scope`` "request" (per-request report) or "boot" (default at
    boot). Lines matching nothing are ignored."""
    events = []
    for i, raw in enumerate(lines or ()):
        line = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else str(raw)
        m = SPEC_REQUEST_RE.match(line)
        if m:
            events.append({"mode": m.group("mode"),
                           "state": m.group("state"),
                           "detail": m.group("detail"),
                           "scope": "request", "line_no": i})
            continue
        m = SPEC_BOOT_RE.match(line)
        if m:
            events.append({"mode": m.group("mode").lower(),
                           "state": "enabled", "detail": m.group("detail"),
                           "scope": "boot", "line_no": i})
            continue
        m = SPEC_BOOT_MTP_RE.match(line)
        if m:
            events.append({"mode": "mtp", "state": "enabled",
                           "detail": m.group("detail"),
                           "scope": "boot", "line_no": i})
    return events


def engagement_from_log(lines) -> dict:
    """Spec-mode engagement receipt from server log lines.

    Precedence (fail-closed, never assumed):
    1. the LAST per-request report wins — ``X=enabled`` ⇒ that mode,
       ``X=disabled``/``X=off`` ⇒ serial for that request;
    2. else boot defaults (a boot line states the default for new
       requests; drafter outranks pld, matching the server's own
       "drafter takes priority" rule);
    3. else unverifiable: ``spec_mode=None, verified=False``.
    """
    events = parse_spec_log(lines)
    receipt = {"source": "server-log", "events": len(events)}
    for e in reversed(events):
        if e["scope"] == "request":
            if e["state"] == "enabled":
                receipt.update({"verified": True, "engaged": True,
                                "spec_mode": e["mode"],
                                "detail": e["detail"]})
            else:
                receipt.update({"verified": True, "engaged": False,
                                "spec_mode": "serial",
                                "reason": f"{e['mode']}={e['state']}"
                                          + (f" ({e['detail']})"
                                             if e["detail"] else "")})
            return receipt
    boot = [e for e in events if e["scope"] == "boot"]
    if boot:
        modes = [e["mode"] for e in boot]
        chosen = "drafter" if "drafter" in modes else modes[-1]
        receipt.update({"verified": True, "engaged": True,
                        "spec_mode": chosen, "spec_modes": modes,
                        "detail": "boot default (no per-request line)"})
        return receipt
    receipt.update({"verified": False, "engaged": None, "spec_mode": None,
                    "note": "no spec-mode line in server log — engagement "
                            "unverifiable (fail-closed)"})
    return receipt


# ---------------------------------------------------------------------------
# target
# ---------------------------------------------------------------------------

class MlxServeTarget(HttpTarget):
    """Direct mlx-serve target (Target + CacheController duck types)."""

    name = "mlxserve"
    ENV_URL, DEFAULT_URL = ENV_URL, DEFAULT_URL
    error = MlxServeError

    def __init__(self, *, url: str | None = None, model: str | None = None,
                 host_id: str | None = None, engine: EngineIdentity | None = None,
                 transport=None, timeout_s: float = 600.0,
                 log_source=None, log_path: str | None = None,
                 env: dict | None = None):
        super().__init__(url=url, model=model, host_id=host_id,
                         transport=transport, timeout_s=timeout_s, env=env)
        env = os.environ if env is None else env
        self.engine = engine or EngineIdentity(
            name="mlx-serve", timing_source="mlxserve-timings")
        # Server log access for spec receipts: explicit callable wins, then
        # a path read fresh per access, then no source (unverifiable).
        self._log_source = log_source
        self._log_path = log_path or env.get("MLX_SERVE_LOG_PATH") or None

    def __repr__(self) -> str:
        return (f"<{type(self).__name__} url={self.url!r} model={self.model!r} "
                f"log_source={'set' if (self._log_source or self._log_path) else 'none'}>")

    # -- server log access ----------------------------------------------------------

    def log_lines(self) -> list | None:
        """Current server log lines, or None when no log source is wired."""
        if self._log_source is not None:
            lines = self._log_source()
            return list(lines) if lines is not None else None
        if self._log_path:
            try:
                with open(self._log_path, "r", errors="replace") as fh:
                    return fh.read().splitlines()
            except OSError:
                return None
        return None

    # -- Target interface -----------------------------------------------------------

    def send(self, cell, sample_plan) -> Sample:
        """One workload request. Timings come EXCLUSIVELY from the server's
        ``timings`` object (fail-closed without it). Cold cells get a unique
        nonce prefix so the prefix cache cannot
        serve the prefill; the nonce is recorded for the receipt trail."""
        prompt = _attr(sample_plan, "prompt", _attr(cell, "prompt"))
        messages = _attr(sample_plan, "messages")
        if prompt is not None:
            messages = [{"role": "user", "content": prompt}]
        if not messages:
            raise ValueError("send: sample_plan/cell must carry prompt or messages")
        model = _attr(sample_plan, "model", self.model)
        if not model:
            raise ValueError("send: model required (target.model or sample_plan.model)")
        cache_state = _attr(cell, "cache_state")
        # Cold ⇒ unique nonce. A fixture the workload already salted
        # (SALT_MARKER present) is left byte-identical.
        nonce = None
        if cache_state == "cold":
            existing = _attr(sample_plan, "nonce", _attr(sample_plan, "salt"))
            if SALT_MARKER in messages[0].get("content", ""):
                nonce = "caller-salted"
            else:
                nonce = existing or uuid.uuid4().hex
                messages[0]["content"] = salt_prefix(
                    messages[0]["content"], nonce)
        body = {
            "model": model,
            "messages": messages,
            "max_tokens": _attr(sample_plan, "max_tokens",
                                _attr(cell, "output_target", 128)),
            "temperature": _attr(sample_plan, "temperature",
                                 _attr(cell, "temperature", 0)) or 0,
            "stream": False,
        }
        arm_mode = _attr(cell, "arm_mode")
        if arm_mode is not None:
            if arm_mode not in SPEC_ARM_MODES:
                raise ValueError(f"send: unknown arm_mode {arm_mode!r} "
                                 f"(known: {sorted(SPEC_ARM_MODES)})")
            if arm_mode == "serial":
                # Serial cell: speculative modes explicitly off.
                for flag in SPEC_REQUEST_FLAGS.values():
                    body[flag] = False
            elif arm_mode in SPEC_REQUEST_FLAGS:
                for mode, flag in SPEC_REQUEST_FLAGS.items():
                    body[flag] = (mode == arm_mode)
            # dflash is boot-selected — no per-request flag; the log
            # receipt is what verifies it.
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
            raise MlxServeError(
                self._redact(f"workload request failed: HTTP {resp.status} {resp.text()}"),
                status=resp.status, body=self._redact(resp.text()))
        payload = self._json(resp)
        timings = payload.get("timings")
        if not isinstance(timings, dict) or not timings:
            raise MlxServeError(
                "response carries no timings object — the mlx-serve adapter "
                "is server-timings-only (fail-closed; HTTP round-trip timing "
                "is never a substitute)", status=resp.status)
        t = parse_mlxserve_timings(timings)
        kwargs = {k: t[k] for k in _SAMPLE_KEYS if k in t}
        extras = {k: v for k, v in t.items()
                  if k not in _SAMPLE_KEYS and v is not None}
        try:
            content = payload["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError):
            content = ""
        content = content if isinstance(content, str) else str(content)
        lines = self.log_lines()
        spec = (engagement_from_log(lines) if lines is not None
                else {"source": "server-log", "verified": False,
                      "engaged": None, "spec_mode": None,
                      "note": "no server log source wired"})
        engagement = {
            "target": self.name,
            "requested_model": model,
            "cold_nonce": nonce,
            "spec": spec,
        }
        client_json = {
            "request_id": request_id,
            "client_total_ms": round(wall_ms, 3),
            "answer_text": content,
            "cell_arm": _attr(cell, "arm"),
            "cache_state": cache_state,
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

    # -- CacheController -----------------------------------------------------------

    def clear_cache(self) -> dict:
        """Probe the (documented-absent) clear endpoint honestly: mlx-serve
        serves no admin cache route, so cold cells MUST rely on the unique
        per-request nonce plus the cached_tokens==0 gate. If a future server
        adds the endpoint, its receipt passes through."""
        resp = self.transport.request(
            "POST", self.url + CACHE_CLEAR_PATH, self._headers(), b"{}",
            self.timeout_s)
        if resp.status in (404, 405):
            return {"cleared": False, "endpoint": CACHE_CLEAR_PATH,
                    "status": resp.status,
                    "strategy": "nonce",
                    "note": "mlx-serve exposes no cache-clear; cold cells "
                            "MUST carry a unique nonce per request and gate "
                            "cached_tokens==0"}
        if resp.status != 200:
            raise MlxServeError(
                self._redact(f"cache clear failed: HTTP {resp.status} {resp.text()}"),
                status=resp.status, body=self._redact(resp.text()))
        return {"cleared": True, "endpoint": CACHE_CLEAR_PATH,
                "engine_receipt": self._json(resp)}

    # -- receipts / lifecycle ----------------------------------------------------------

    def health(self) -> dict:
        """GET /health — engine-side model/state identity."""
        return self._json(self._request("GET", "/health"))

    def engagement_receipt(self, cell) -> dict:
        """Spec-mode engagement from the SERVER's log lines right now
        (per-request report preferred, boot default next, unverifiable
        otherwise). Never launch env."""
        lines = self.log_lines()
        return {
            "target": self.name,
            "engine_url": self.url,
            "requested_model": self.model,
            "timing_source": "mlxserve-timings",
            "cell_id": _attr(cell, "cell_id"),
            "arm": _attr(cell, "arm"),
            "spec": (engagement_from_log(lines) if lines is not None
                     else {"source": "server-log", "verified": False,
                           "engaged": None, "spec_mode": None,
                           "note": "no server log source wired"}),
        }

    def settings_receipt(self) -> tuple[dict | None, str]:
        """Automatic config capture: ``GET /health`` — engine-side model
        and state identity as mlx-serve itself reports it."""
        try:
            return {"health": self.health()}, "mlx-serve /health"
        except Exception as exc:  # noqa: BLE001 — capture never blocks a run
            return None, f"mlx-serve /health unavailable: {type(exc).__name__}: {exc}"



def open_target(*, model=None, host=None, lease_token=None, url=None,
                out_dir=None, log_source=None, log_path=None, env=None, **_):
    """CLI factory (benchlib.cli --target mlxserve).

    ``lease_token`` is accepted for interface parity but unused: direct
    engine targets have no gateway lease.
    """
    return MlxServeTarget(url=url, model=model, host_id=host,
                          log_source=log_source, log_path=log_path, env=env)
