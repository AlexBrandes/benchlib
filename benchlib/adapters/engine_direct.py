"""benchlib.adapters.engine_direct — direct requests to an inference engine.

``EngineDirect`` is a mixin for targets that can reach the engine's own HTTP
server: raw requests for correctness and eval probes, and serial timing from the
engine's Prometheus counters (vLLM's ``/metrics``).
"""
from __future__ import annotations

import json
import threading
import time

from benchlib.adapters.http import TargetError
from benchlib.core.timing import parse_prometheus_text, parse_vllm_metrics_delta

__all__ = ["EngineDirect", "METRICS_SETTLE_S"]

#: How long to wait for the engine's counters to settle after one request.
METRICS_SETTLE_S = 5.0


class EngineDirect:
    """Direct engine requests for the correctness and eval probes.

    The host class supplies ``_direct_url()`` (the engine's base URL),
    ``transport`` and ``timeout_s``. ``timed`` brackets one request between two
    scrapes of the engine's Prometheus counters, so requests must be serial.
    """

    def _direct_url(self) -> str:
        raise NotImplementedError

    def metrics(self) -> dict:
        resp = self.transport.request("GET", self._direct_url() + "/metrics",
                                      timeout=30)
        if resp.status != 200:
            raise TargetError(f"engine /metrics: HTTP {resp.status}")
        return parse_prometheus_text(resp.text())

    def raw_post(self, path: str, body: dict, timeout: float | None = None):
        """Direct engine request (correctness probes): (status, json|text)."""
        resp = self.transport.request(
            "POST", self._direct_url() + path,
            {"content-type": "application/json"},
            json.dumps(body).encode(), timeout or self.timeout_s)
        try:
            return resp.status, resp.json()
        except Exception:  # noqa: BLE001
            return resp.status, resp.text()

    def timed(self, fn):
        """Run ``fn()`` (one request) between two metric scrapes; returns
        ``(fn result, vllm-metrics delta)``."""
        lock = self.__dict__.setdefault("_lock", threading.Lock())
        with lock:
            self._inflight = getattr(self, "_inflight", 0) + 1
            if self._inflight > 1:
                self._inflight -= 1
                raise TargetError("direct engine timing measures serial "
                                   "requests only (engine counters cannot "
                                   "split streams)")
        try:
            before = self.metrics()
            result = fn()
            deadline = time.monotonic() + METRICS_SETTLE_S
            while True:
                after = self.metrics()
                try:
                    return result, parse_vllm_metrics_delta(before, after)
                except ValueError:
                    if time.monotonic() > deadline:
                        raise
                    time.sleep(0.1)
        finally:
            with lock:
                self._inflight -= 1
