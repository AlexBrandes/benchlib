"""benchlib.adapters.openai — any OpenAI-compatible chat server.

``--target openai`` benchmarks a server that speaks ``/v1/chat/completions``
(vLLM, SGLang, llama.cpp's server, TensorRT-LLM, a hosted endpoint, ...):

    python -m benchlib.cli run --target openai --url http://127.0.0.1:8000 \
        --model <served model id> --class sparkdash

Options (CLI flag / keyword / environment):

* ``--url`` / ``url`` / ``BENCHLIB_URL`` — the server's base URL (required).
* ``api_key`` / ``BENCHLIB_API_KEY`` — sent as ``Authorization: Bearer``;
  never written to a receipt or error message.
* ``--timing-mode`` / ``timing_mode`` — where per-request timings come from:

  ``auto`` (default)  ``vllm-metrics`` when the server exposes vLLM's
                      Prometheus counters, else ``client-mono``.
  ``vllm-metrics``    vLLM's own counters scraped before and after each
                      request; server-authoritative, serial requests only.
  ``vllm-request``    request-scoped timings returned in each response's
                      ``metrics`` object; works with concurrent requests.
  ``client-mono``     client wall time only (no TTFT). Labeled exploratory:
                      fine for quality scorers, never for speed claims.

  ``sparkdash`` ignores this: it streams and times every request itself,
  exactly as the sparkDash protocol does, so it works with any server.
* ``--server-settings`` / ``settings_path`` / ``BENCHLIB_SERVER_SETTINGS`` —
  an optional JSON file describing how the server was launched, recorded
  verbatim in every receipt: ``{"command": [argv...] | "cmd line",
  "image": ..., "gpus": ..., "notes": ...}``. Without it the receipt holds only
  what the server reports (``/v1/models``, ``/version``) and ``doctor`` flags
  the missing launch settings.
* ``--contention`` / ``contention`` / ``BENCHLIB_CONTENTION`` — how the
  contention gate is satisfied: ``local`` samples this machine's processes for
  other model servers (default for a loopback URL); ``attested`` records the
  operator's statement that nothing else used the hardware (the receipt says
  so); unset for a remote URL leaves the gate failing closed.

Cold-cache cells on vLLM are isolated with a fresh ``cache_salt`` per cold
cell; other servers rely on the salted prompts the workloads already send.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import ipaddress
import json
import os
import secrets
import time
import urllib.parse
import uuid

from benchlib.adapters.base import HttpTarget
from benchlib.adapters.chat import (REQUEST_OPTION_KEYS, Reply,  # noqa: F401
                                    chat_request_body, parse_reply,
                                    thinking_engagement, usage_counts)
from benchlib.adapters.engine_direct import EngineDirect
from benchlib.adapters.http import (REDACTED, TargetError, UrllibTransport,
                                    _attr, redact, url_without_secrets)
from benchlib.core.contention import (ContentionReceipt, local_detector,
                                      serving_stack_pids)
from benchlib.core.model import EngineIdentity, ModelIdentity, Sample
from benchlib.core.profile import DEFAULT_OUTPUT_TARGET
from benchlib.core.timing import parse_client_mono, parse_vllm_request_metrics
from benchlib.corpus.specmix import classify_output
from benchlib.core.timing import parse_prometheus_text
from benchlib.core.settings import _split_args, derive_spec, parse_launch_args, spec_arms_from

__all__ = ["OpenAIChatTarget", "OpenAITarget", "REQUEST_OPTION_KEYS",
           "TIMING_MODES", "open_target"]

ENV_URL = "BENCHLIB_URL"
ENV_API_KEY = "BENCHLIB_API_KEY"
ENV_SETTINGS = "BENCHLIB_SERVER_SETTINGS"
ENV_CONTENTION = "BENCHLIB_CONTENTION"
TIMING_MODES = ("auto", "vllm-metrics", "vllm-request", "client-mono")
CONTENTION_MODES = ("local", "attested")


#: vLLM's default KV block size: the warm-prefix slack falls back to it when
#: neither the launch settings nor ``vllm:cache_config_info`` name one.
VLLM_DEFAULT_BLOCK_SIZE = 16
#: Speculative methods whose drafter drops one replay unit of the prefix cache.
_REPLAY_UNIT_METHODS = ("eagle", "eagle3", "mtp", "dflash", "dspark")


class OpenAIChatTarget(HttpTarget):
    """Chat-completions request path shared by OpenAI-compatible targets.

    Subclasses add their timing source and may override the hooks
    ``_headers``, ``_observe`` (routing evidence of one response),
    ``_engagement`` and ``_client_extras``.
    """

    name = "openai"

    def __init__(self, *, url: str, api_key: str | None = None,
                 model: str | None = None, host_id: str | None = None,
                 engine: EngineIdentity | None = None, transport=None,
                 timeout_s: float = 600.0):
        super().__init__(url=url, api_key=api_key, model=model, host_id=host_id,
                         transport=transport, timeout_s=timeout_s, env={})
        self.engine = engine or EngineIdentity(name="openai-compatible",
                                               timing_source="client-mono")

    # -- hooks (a proxy target overrides these) -----------------------------------

    def _observe(self, resp) -> dict:
        """Routing evidence of one response (a proxy's headers); none here."""
        return {}

    def _engagement(self, observed: dict) -> dict:
        return {"target": self.name}

    def _client_extras(self, resp, observed: dict) -> dict:
        return {}

    # -- request path -------------------------------------------------------------

    def send(self, cell, sample_plan) -> Sample:
        """Send one benchmark request; return a Sample filled with what the
        client can observe (identity headers, usage, output hash, client
        wall window). The client wall time is provisional: subclasses attach
        their timing source (server counters, request metrics, a store join).
        Thread-safe: all per-request state is local to the call."""
        body = chat_request_body(cell, sample_plan, self.model)
        cell_id = _attr(cell, "cell_id")
        idx = _attr(sample_plan, "sample_idx", 0)
        request_id = f"benchlib-{cell_id or 'cell'}-{idx}-{uuid.uuid4().hex[:12]}"
        started = _dt.datetime.now(_dt.timezone.utc)
        mono0 = time.monotonic()
        resp = self.transport.request(
            "POST", self.url + "/v1/chat/completions",
            self._headers({"x-request-id": request_id}),
            json.dumps(body).encode(), self.timeout_s)
        wall_ms = (time.monotonic() - mono0) * 1000.0
        if resp.status != 200:
            raise TargetError(self._redact(
                f"workload request failed: HTTP {resp.status} {resp.text()}"),
                status=resp.status, body=self._redact(resp.text()))
        payload = resp.json() or {}
        observed = self._observe(resp)
        reply = parse_reply(payload)
        engagement = self._sample_engagement(cell, observed, reply)
        output_kind, output_chars = classify_output(reply.content, reply.reasoning,
                                                    reply.tool_calls)
        start_ms = int(started.timestamp() * 1000)
        client_json = {
            "request_id": request_id,
            "output_kind": output_kind,
            "output_chars": output_chars,
            **self._client_extras(resp, observed),
            "client_total_ms": round(wall_ms, 3),
            "answer_text": reply.content,
            "window_start_ms": start_ms,
            "window_end_ms": int(start_ms + wall_ms),
            "cell_arm": _attr(cell, "arm"),
            "cache_state": _attr(cell, "cache_state"),
            "context_bucket": _attr(cell, "context_bucket"),
        }
        if isinstance(payload.get("metrics"), dict):
            client_json["engine_metrics"] = payload["metrics"]
        return Sample(
            run_id=_attr(cell, "run_id", _attr(sample_plan, "run_id")),
            cell_id=cell_id, sample_idx=idx,
            request_key=request_id,
            started_utc=started.strftime("%Y-%m-%dT%H:%M:%SZ"),
            status=str(resp.status),
            timing_source=None,           # set by the subclass's timing source
            total_ms=round(wall_ms, 3),   # provisional client wall time
            **usage_counts(payload.get("usage")),
            engagement_json=engagement,
            output_sha256=reply.output_sha256(),
            client_json=client_json,
        )

    def _sample_engagement(self, cell, observed: dict, reply: Reply) -> dict:
        engagement = self._engagement(observed)
        arm_mode = _attr(cell, "arm_mode")
        if arm_mode is not None:
            # Echo the arm label (``serial`` engages nothing). Engagement itself
            # is never claimed here: this request path cannot see the engine's
            # speculative-decoding counters.
            engagement["spec_mode"] = "none" if arm_mode == "serial" else arm_mode
        policy = _attr(cell, "thinking_policy")
        if isinstance(policy, dict) and "thinking" in policy:
            engagement.update(thinking_engagement(policy, reply.reasoning))
        return engagement

    def post_chat(self, body: dict, timeout: float | None = None):
        """One caller-built chat request with this target's headers:
        ``(status, json|text)``. For pass/fail probe classes
        (vision) that send their own message parts; a non-200 is returned,
        not raised."""
        request_id = f"benchlib-probe-{uuid.uuid4().hex[:12]}"
        resp = self.transport.request(
            "POST", self.url + "/v1/chat/completions",
            self._headers({"x-request-id": request_id}),
            json.dumps(body).encode(), timeout or self.timeout_s)
        if resp.status == 200:
            self._observe(resp)
        try:
            return resp.status, resp.json()
        except (json.JSONDecodeError, ValueError):
            return resp.status, self._redact(resp.text())



def _is_loopback(url: str) -> bool:
    host = urllib.parse.urlsplit(url).hostname or ""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class OpenAITarget(EngineDirect, OpenAIChatTarget):
    """An OpenAI-compatible server reached directly (``--target openai``)."""

    name = "openai"

    def __init__(self, *, url: str | None = None, api_key: str | None = None,
                 model: str | None = None, host_id: str | None = None,
                 timing_mode: str | None = None, settings_path: str | None = None,
                 contention: str | None = None, transport=None,
                 timeout_s: float = 600.0, env: dict | None = None):
        env = os.environ if env is None else env
        url = url or env.get(ENV_URL)
        if not url:
            raise ValueError("--target openai needs --url (or BENCHLIB_URL): "
                             "the server's base URL, e.g. http://127.0.0.1:8000")
        timing_mode = timing_mode or "auto"
        if timing_mode not in TIMING_MODES:
            raise ValueError(f"timing_mode must be one of {TIMING_MODES}, "
                             f"got {timing_mode!r}")
        contention = contention or env.get(ENV_CONTENTION) or None
        if contention is not None and contention not in CONTENTION_MODES:
            raise ValueError(f"contention must be one of {CONTENTION_MODES}, "
                             f"got {contention!r}")
        super().__init__(url=url, api_key=api_key or env.get(ENV_API_KEY),
                         model=model, host_id=host_id, transport=transport,
                         timeout_s=timeout_s)
        self.timing_mode = timing_mode
        self.settings_path = settings_path or env.get(ENV_SETTINGS) or None
        self.contention = contention or ("local" if _is_loopback(self.url) else None)
        self._requested_model = model
        self.model_identity: ModelIdentity | None = None
        self.is_vllm: bool | None = None
        self._cache_salt: str | None = None
        self._server_info: dict = {}
        self._settings: tuple | None = None

    def __repr__(self) -> str:  # never leaks the API key
        return (f"<{type(self).__name__} url={url_without_secrets(self.url)!r} "
                f"model={self.model!r} timing={self.timing_mode!r}>")

    # -- lifecycle ----------------------------------------------------------------

    def _get_json(self, path: str):
        resp = self.transport.request("GET", self.url + path, self._headers(),
                                      timeout=30)
        if resp.status != 200:
            return None
        try:
            return resp.json()
        except ValueError:
            return None

    def acquire(self) -> dict:
        """Probe the server: served models, vLLM counters, version.

        Resolves ``--model`` (the only served model when omitted; a model the
        server does not list is an error) and the ``auto`` timing mode."""
        listing = self._get_json("/v1/models")
        if not isinstance(listing, dict) or not isinstance(listing.get("data"), list):
            raise TargetError(self._redact(
                f"{url_without_secrets(self.url)}/v1/models did not answer with a "
                "model list; is this an OpenAI-compatible server?"))
        served = [m.get("id") for m in listing["data"] if isinstance(m, dict)]
        if self.model is None:
            if len(served) != 1:
                raise TargetError(f"--model required: the server lists {served}")
            self.model = served[0]
        elif self.model not in served:
            raise TargetError(f"model {self.model!r} is not served here; "
                              f"the server lists {served}")
        entry = next(m for m in listing["data"] if m.get("id") == self.model)
        try:
            counters = self.metrics()
        except TargetError:
            counters = {}
        self.is_vllm = any(str(k).startswith("vllm:") for k in counters)
        if self.timing_mode == "auto":
            self.timing_mode = "vllm-metrics" if self.is_vllm else "client-mono"
        if self.timing_mode == "vllm-metrics" and not self.is_vllm:
            raise TargetError("timing_mode vllm-metrics needs vLLM's /metrics "
                              "counters, which this server does not expose")
        if self.is_vllm:
            self._cache_salt = secrets.token_hex(32)
        version = self._get_json("/version")
        self._server_info = {
            "model_entry": entry,
            "version": version if isinstance(version, dict) else None,
            "vllm_metrics": bool(self.is_vllm),
            "resolved_block_size": counters.get("resolved_block_size"),
        }
        name = "vllm" if self.is_vllm else "openai-compatible"
        settings, _ = self.settings_receipt()
        declared = (settings or {}).get("declared") or {}
        config_sha = None
        if declared:
            config_sha = hashlib.sha256(json.dumps(
                declared, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        self.engine = EngineIdentity(
            name=name, timing_source=self.timing_mode,
            revision=(self._server_info["version"] or {}).get("version"),
            config_sha256=config_sha)
        self.model_identity = ModelIdentity(
            requested_id=self._requested_model or self.model,
            resolved_id=self.model,
            sha256=declared.get("model_sha256"),
            revision=declared.get("model_revision"),
            path=declared.get("model_path"),
            quantization=declared.get("quantization"))
        if self.timing_mode == "vllm-request":
            self._check_request_metrics()
        return {"model": self.model, "timing_mode": self.timing_mode,
                "engine": name}

    @property
    def model_id(self) -> str | None:
        return self.model

    def _check_request_metrics(self) -> None:
        """``vllm-request`` needs timings in every response: one tiny request
        proves the server returns them before a run depends on it."""
        status, payload = self.raw_post("/v1/chat/completions", {
            "model": self.model, "max_tokens": 1, "temperature": 0,
            "messages": [{"role": "user", "content": "ok"}]}, timeout=120)
        metrics = payload.get("metrics") if isinstance(payload, dict) else None
        if status != 200 or not isinstance(metrics, dict) or \
                "time_to_first_token_ms" not in metrics:
            raise TargetError(
                "timing_mode vllm-request needs per-request timings in each "
                "response: start vLLM with --enable-per-request-metrics "
                f"(probe: HTTP {status}, metrics {'present' if metrics else 'absent'})")

    def check_concurrency(self, levels) -> None:
        """Fail before a run starts when its plan sends concurrent requests that
        this timing mode cannot time."""
        if self.timing_mode == "vllm-metrics" and any(int(c) > 1 for c in levels):
            raise TargetError(
                "this run sends concurrent requests, which vLLM's global counters "
                "(timing mode vllm-metrics) cannot attribute per request. Start "
                "vLLM with --enable-per-request-metrics and pass --timing-mode "
                "vllm-request, or --timing-mode client-mono (exploratory timing).")

    def close(self) -> dict:
        return {}

    # -- direct engine ------------------------------------------------------------

    def engine_url(self) -> str:
        return self.url

    def _direct_url(self) -> str:
        return self.url

    def metrics(self) -> dict:
        resp = self.transport.request("GET", self.url + "/metrics",
                                      self._headers(), timeout=30)
        if resp.status != 200:
            raise TargetError(f"engine /metrics: HTTP {resp.status}")
        return parse_prometheus_text(resp.text())

    def raw_post(self, path: str, body: dict, timeout: float | None = None):
        if self._cache_salt and path in ("/v1/chat/completions", "/v1/completions"):
            body = {**body, "cache_salt": self._cache_salt}
        resp = self.transport.request("POST", self.url + path, self._headers(),
                                      json.dumps(body).encode(),
                                      timeout or self.timeout_s)
        try:
            return resp.status, resp.json()
        except ValueError:
            return resp.status, self._redact(resp.text())

    # -- measurement ---------------------------------------------------------------

    def send(self, cell, sample_plan) -> Sample:
        if self._cache_salt:
            cell = dict(cell or {})
            options = cell.get("request_options")
            salt = self._cache_salt
            if cell.get("cache_state") == "cold" and int(cell.get("concurrency") or 1) > 1:
                # Concurrent cold streams need distinct namespaces, or a lane
                # queued behind another hits the prefix it just cached.
                salt = f"{salt}:s{cell.get('stream_index', 0)}"
            cell["request_options"] = {
                **(options if isinstance(options, dict) else {}),
                "cache_salt": salt,
            }
        if self.timing_mode == "client-mono":
            t0 = time.monotonic()
            sample = OpenAIChatTarget.send(self, cell, sample_plan)
            delta = parse_client_mono(t0, None, time.monotonic(),
                                      sample.completion_tokens)
        elif self.timing_mode == "vllm-request":
            sample = OpenAIChatTarget.send(self, cell, sample_plan)
            delta = parse_vllm_request_metrics(
                (sample.client_json or {}).get("engine_metrics"),
                sample.completion_tokens)
        else:
            if int((cell or {}).get("concurrency") or 1) > 1:
                raise TargetError("timing_mode vllm-metrics measures serial requests "
                                  "only; use vllm-request for concurrency")
            sample, delta = self.timed(
                lambda: OpenAIChatTarget.send(self, cell, sample_plan))
        for field in ("ttft_ms", "queue_ms", "prefill_ms", "decode_ms",
                      "total_ms", "decode_tps"):
            setattr(sample, field, delta.get(field))
        sample.timing_source = self.timing_mode
        if delta.get("completion_tokens") is not None:
            sample.completion_tokens = delta["completion_tokens"]
        return sample

    def clear_cache(self) -> dict:
        if self._cache_salt:
            self._cache_salt = secrets.token_hex(32)
            return {"cleared": False, "isolated": True,
                    "strategy": "vllm-cache-salt"}
        return {"cleared": False, "strategy": "salted-prompts"}

    def engagement_receipt(self, cell) -> dict:
        return {"target": self.name, "url": url_without_secrets(self.url),
                "timing_source": self.timing_mode,
                "cell_id": _attr(cell, "cell_id")}

    # -- settings ------------------------------------------------------------------

    def settings_receipt(self) -> tuple[dict | None, str]:
        """Launch settings from the operator's file plus what the server reports."""
        if self._settings is not None:
            return self._settings
        settings: dict = {"server": dict(self._server_info)}
        source = f"server:{url_without_secrets(self.url)}"
        if self.settings_path:
            with open(self.settings_path) as fh:
                declared = json.load(fh)
            if not isinstance(declared, dict):
                raise ValueError(f"{self.settings_path}: settings must be a JSON object")
            settings["declared"] = declared
            command = declared.get("command")
            argv = (_split_args(command) if isinstance(command, str)
                    else list(command) if isinstance(command, list) else None)
            if argv:
                args = parse_launch_args(argv)
                settings["command"] = argv
                settings["args"] = args
                settings["spec"] = derive_spec(args)
                settings["spec_arms"] = spec_arms_from(
                    args, engine="vllm" if self.is_vllm else None)
            source = f"declared:{os.path.basename(self.settings_path)}+{source}"
        self._settings = (settings, source)
        return self._settings

    @property
    def cache_state_slack(self) -> int:
        """Largest uncached tail a full warm-prefix hit may leave.

        A block-aligned prefix cache recomputes the final partial block, so the
        warm gate allows one block (two when a drafter drops a replay unit).
        """
        if not self.is_vllm:
            return 0
        settings, _ = self.settings_receipt()
        args = (settings or {}).get("args") or {}
        raw = args.get("prefix-match-unit", args.get(
            "block-size", self._server_info.get("resolved_block_size")))
        try:
            unit = int(raw)
        except (TypeError, ValueError):
            unit = VLLM_DEFAULT_BLOCK_SIZE
        spec = (settings or {}).get("spec") or {}
        replay = (spec.get("method") in _REPLAY_UNIT_METHODS
                  and not spec.get("disable_eagle_block_drop", False))
        return max(0, unit * (2 if replay else 1) - 1)

    def contention_receipt(self, window_s: float = 1.0):
        if self.contention == "local":
            return local_detector(
                window_s=window_s,
                exempt=lambda: serving_stack_pids([self.url]))
        if self.contention == "attested":
            return ContentionReceipt(
                peer_processes=[], quiet=True, source="operator-attested",
                window_s=None,
                extra={"note": "the operator stated that nothing else used the "
                               "server's hardware; not measured"})
        return None


def open_target(*, model=None, host=None, lease_token=None, url=None,
                out_dir=None, timing_mode=None, server_settings=None,
                contention=None, **_):
    """CLI factory (``--target openai``)."""
    return OpenAITarget(url=url, model=model, host_id=host,
                        timing_mode=timing_mode, settings_path=server_settings,
                        contention=contention)
