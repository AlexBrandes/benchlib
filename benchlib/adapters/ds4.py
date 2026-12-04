"""benchlib.adapters.ds4 — direct ds4-server HTTP chat target.

Bypasses the gateway and talks to a locally running ``ds4-server``
(OpenAI-compatible ``/v1/chat/completions``).

Timing authority: ``ds4-log``. The server log carries decode-only
per-request averages (``chat ctx=... gen=N ... decoding X% avg=T t/s``
plus a ``finish=stop S.s`` line); samples join those records by log
order through ``benchlib.core.timing.TIMING_SOURCES['ds4-log']`` —
never by client arithmetic. The join is fail-closed: with a log
configured, a send that yields no new complete record, or a record
whose ``gen`` disagrees with the response ``usage.completion_tokens``,
raises ``Ds4TimingError`` instead of shipping a client estimate.

Cold cache state: ds4-server exposes no cache-clear endpoint, so cold
is established per *arm*: the adapter allocates a unique KV directory
under an env-configurable root (``BENCHLIB_DS4_KV_ROOT``) at open time
and exposes it via ``server_flags()`` — the launcher must start the
server with ``--kv-disk-dir <kv_dir>``.
``clear_cache()`` rotates the directory; the receipt honestly reports
``cleared: False`` plus the strategy, because the *gate*
(cached_tokens == 0) is asserted downstream by protocol.py boundary
checks, not here.

Never logs prompts or completions; records only ``output_sha256``.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import tempfile
import time
import urllib.error
import urllib.request
import uuid

from benchlib.adapters.base import HttpTarget, now_utc as _now_utc
from benchlib.adapters.http import TargetError, TransportResponse, _attr
from benchlib.core.model import EngineIdentity, Sample
from benchlib.core.timing import get_timing_source


from benchlib.core.settings import process_args_for_url

__all__ = [
    "Ds4Target",
    "Ds4Error",
    "Ds4TimingError",
    "ENV_URL",
    "ENV_LOG",
    "ENV_KV_ROOT",
    "DEFAULT_URL",
    "DEFAULT_KV_ROOT",
    "open_target",
]

ENV_URL = "BENCHLIB_DS4_URL"
ENV_LOG = "BENCHLIB_DS4_LOG"
ENV_KV_ROOT = "BENCHLIB_DS4_KV_ROOT"
DEFAULT_URL = "http://127.0.0.1:8095"

CHAT_SUFFIX = "/v1/chat/completions"


def _default_kv_root() -> str:
    return os.path.join(tempfile.gettempdir(), "benchlib-ds4-kv")


DEFAULT_KV_ROOT = _default_kv_root()


class Ds4Error(TargetError):
    """Direct ds4-server target failure."""


class Ds4TimingError(Ds4Error):
    """Authoritative ds4-log join failed (missing record or gen mismatch)."""


class Ds4Target(HttpTarget):
    """Direct ds4-server chat target with ``ds4-log`` timing authority."""

    name = "ds4"
    ENV_URL, DEFAULT_URL = ENV_URL, DEFAULT_URL
    error = Ds4Error

    def __init__(self, *, url=None, model=None, log_path=None, kv_root=None,
                 kv_dir=None, arm=None, transport=None, timeout_s=600.0,
                 log_grace_s=2.0, require_log=None, env=None,
                 process_runner=None):
        super().__init__(url=url, model=model, transport=transport,
                         timeout_s=timeout_s, env=env)
        env = os.environ if env is None else env
        self.log_path = log_path or env.get(ENV_LOG) or None
        self.kv_root = kv_root or env.get(ENV_KV_ROOT) or DEFAULT_KV_ROOT
        self.arm = arm
        self.log_grace_s = float(log_grace_s)
        # Fail-closed by default whenever a log path is configured.
        self.require_log = (self.log_path is not None) if require_log is None \
            else bool(require_log)
        self.kv_dir = kv_dir or self._fresh_kv_dir()
        self._log_offset = 0
        self._log_offset = self._log_size()
        self._process_runner = process_runner
        self.engine = EngineIdentity(
            name="ds4-server", timing_source="ds4-log",
            flags={"kv_dir": self.kv_dir,
                   "log_path": self.log_path or ""})

    # -- engine access -----------------------------------------------------

    def engine_url(self) -> str:
        """The ds4-server OpenAI endpoint itself (sparkdash measures the
        engine directly; the caller holds the Mac exclusive lease)."""
        return self.url

    # -- cold-cache KV directory ------------------------------------------

    def _fresh_kv_dir(self) -> str:
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        leaf = f"{self.arm or 'arm'}-{stamp}-{uuid.uuid4().hex[:8]}"
        path = os.path.join(self.kv_root, leaf)
        os.makedirs(path, exist_ok=False)
        return path

    def server_flags(self) -> list:
        """CLI flags the launcher must pass to ds4-server for this arm."""
        return ["--kv-disk-dir", self.kv_dir]

    def clear_cache(self) -> dict:
        """Rotate to a fresh KV directory (cold state for the next run).

        Honest receipt: nothing on the live server is cleared — cold is
        re-established by launching the server against the new directory.
        """
        previous = self.kv_dir
        self.kv_dir = self._fresh_kv_dir()
        self.engine.flags["kv_dir"] = self.kv_dir
        return {"cleared": False,
                "strategy": "fresh-kv-dir-per-arm",
                "kv_dir": self.kv_dir,
                "previous_kv_dir": previous,
                "note": "start ds4-server with --kv-disk-dir "
                        f"{self.kv_dir} to establish cold state"}

    # -- log tail (authoritative ds4-log join) ----------------------------

    def _log_size(self) -> int:
        if not self.log_path:
            return 0
        try:
            return os.path.getsize(self.log_path)
        except OSError:
            return self._log_offset

    def _parse_new_records(self, text):
        parser = get_timing_source("ds4-log")
        return parser(text.splitlines())

    def _await_log_record(self, scan_from: int):
        """First complete ds4-log record after ``scan_from``, or None.

        Polls until ``log_grace_s`` elapses (server flushes the finish
        line at request end, which can trail the HTTP response). Advances
        the consumed offset past the scanned region once a record lands.
        """
        if not self.log_path:
            return None
        deadline = time.monotonic() + self.log_grace_s
        while True:
            try:
                with open(self.log_path, "rb") as fh:
                    fh.seek(scan_from)
                    chunk = fh.read().decode("utf-8", "replace")
                    end = fh.tell()
            except OSError:
                chunk, end = "", scan_from
            records = self._parse_new_records(chunk) if chunk else []
            if records:
                self._log_offset = end
                return records[0]
            if time.monotonic() >= deadline:
                return None
            time.sleep(0.05)

    # -- request path ---------------------------------------------------------

    def _post_chat(self, body: dict) -> TransportResponse:
        return self.transport.request(
            "POST", self.url + CHAT_SUFFIX,
            {"content-type": "application/json"},
            json.dumps(body).encode("utf-8"), self.timeout_s)

    def send(self, cell, sample_plan) -> Sample:
        """Send one chat request; join the ds4-log decode record.

        Raises Ds4TimingError (fail-closed) when ``require_log`` and no
        authoritative record is attributed, or the record's ``gen``
        disagrees with usage ``completion_tokens``.
        """
        messages = _attr(sample_plan, "messages")
        if not messages:
            prompt = _attr(sample_plan, "prompt")
            if prompt is None:
                raise Ds4Error("sample_plan carries neither messages nor prompt")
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

        scan_from = self._log_offset
        started_mono = time.monotonic()
        window_start_ms = int(time.time() * 1000)
        resp = self._post_chat(body)
        wall_ms = (time.monotonic() - started_mono) * 1000.0
        window_end_ms = int(time.time() * 1000)
        if resp.status != 200:
            raise Ds4Error(f"ds4 chat failed: HTTP {resp.status} "
                           f"{resp.text()[:200]}")
        payload = resp.json()
        choice = (payload.get("choices") or [{}])[0]
        content = ((choice.get("message") or {}).get("content")) or ""
        usage = payload.get("usage") or {}
        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        new_prefill = (prompt_tokens - cached
                       if None not in (prompt_tokens, cached) else None)

        record = self._await_log_record(scan_from)
        timing_source = "ds4-log" if record else None
        decode_fields = {}
        if record is not None:
            if record.get("completion_tokens") is not None \
                    and completion_tokens is not None \
                    and record["completion_tokens"] != completion_tokens:
                raise Ds4TimingError(
                    f"ds4-log gen={record['completion_tokens']} != usage "
                    f"completion_tokens={completion_tokens}; log/sample pairing "
                    "is broken (concurrent traffic on this server?)")
            decode_fields = {
                "decode_tps": record.get("decode_tps"),
                "decode_ms": record.get("decode_ms"),
                "total_ms": record.get("total_ms"),
                "cold_prefill_tps": record.get("cold_prefill_tps"),
            }
            completion_tokens = (record.get("completion_tokens")
                                 or completion_tokens)
        elif self.require_log:
            raise Ds4TimingError(
                f"no completed ds4-log record within {self.log_grace_s}s of "
                f"the response (log={self.log_path!r}); refusing to fall back "
                "to client timing")

        engagement = {
            "target": self.name,
            "url": self.url,
            "requested_model": self.model,
            "kv_dir": self.kv_dir,
            "log_path": self.log_path,
            "authoritative_timing": record is not None,
            "timing_source": timing_source,
            "cell_id": _attr(cell, "cell_id"),
            "arm": _attr(cell, "arm"),
        }
        client_json = {
            "request_id": f"benchlib-{uuid.uuid4().hex[:12]}",
            "client_total_ms": round(wall_ms, 3),
            "window_start_ms": window_start_ms,
            "window_end_ms": window_end_ms,
            "cache_state": _attr(cell, "cache_state"),
            "arm_mode": _attr(cell, "arm_mode"),
            "ds4_log": record,
        }
        return Sample(
            cell_id=_attr(cell, "cell_id"),
            sample_idx=_attr(sample_plan, "sample_idx", 0),
            request_key=client_json["request_id"],
            started_utc=_now_utc(),
            status=str(resp.status),
            timing_source=timing_source,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached,
            new_prefill_tokens=new_prefill,
            engagement_json=engagement,
            output_sha256=hashlib.sha256(content.encode("utf-8")).hexdigest(),
            client_json=client_json,
            **decode_fields,
        )

    # -- engagement / lifecycle -------------------------------------------------

    def engagement_receipt(self, cell) -> dict:
        return {"target": self.name, "url": self.url,
                "requested_model": self.model, "kv_dir": self.kv_dir,
                "log_path": self.log_path,
                "timing_source": self.engine.timing_source,
                "engine": "ds4-server",
                "cell_id": _attr(cell, "cell_id"),
                "arm": _attr(cell, "arm")}

    def settings_receipt(self) -> tuple[dict | None, str]:
        """Automatic launch-config capture: the live ds4-server process
        command line (``lsof`` locates the listener PID, ``ps`` yields
        argv) — the authoritative source for ``--mtp/--mtp-model/--mtp-draft
        N/--mtp-margin/--dflash FILE/--dspark*/--kv-disk-dir/--ctx`` facts.
        Unavailable (no local listener, parse failure) ⇒ recorded as
        provenance debt, never fatal."""
        got = process_args_for_url(self.url, runner=self._process_runner)
        if got is None:
            return None, "ds4-server process args unavailable (no local listener)"
        return got
    def close(self) -> dict:
        """No server-side resource to release; the arm KV dir is KEPT
        (receipts may reference it). Rotate via clear_cache(), delete via
        the caller under kv_root."""
        return {"kv_dir": self.kv_dir, "kv_dir_kept": True}


def open_target(*, model=None, host=None, lease_token=None, url=None,
                out_dir=None, log_path=None, kv_root=None, arm=None, **_):
    """CLI factory (benchlib.cli --target ds4). Caller owns the server
    process; the adapter only allocates the arm KV dir and tails the log."""
    return Ds4Target(url=url, model=model, log_path=log_path,
                     kv_root=kv_root, arm=arm)
