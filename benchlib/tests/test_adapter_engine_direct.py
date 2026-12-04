"""Offline tests for benchlib.adapters.engine_direct (direct engine requests,
serial timing from vLLM's Prometheus counters) and the shared redaction."""
from __future__ import annotations

import json
import threading
import unittest
from unittest import mock

from benchlib.adapters import engine_direct
from benchlib.adapters.engine_direct import EngineDirect
from benchlib.adapters.http import (REDACTED, TargetError, TransportResponse,
                                    redact)
from benchlib.tests.fakes import FakeTransport


def counters(n: int, *, first: int | None = None) -> str:
    """vLLM counters after ``n`` finished requests (``first``: first tokens)."""
    first = n if first is None else first
    return "\n".join([
        f"vllm:request_decode_time_seconds_count {n}",
        f"vllm:request_decode_time_seconds_sum {0.4 * n}",
        f"vllm:time_to_first_token_seconds_count {first}",
        f"vllm:time_to_first_token_seconds_sum {0.05 * first}",
        f"vllm:request_queue_time_seconds_sum {0.01 * n}",
        f"vllm:request_prefill_time_seconds_sum {0.04 * n}",
        f"vllm:e2e_request_latency_seconds_sum {0.45 * n}",
        f"vllm:request_generation_tokens_sum {40 * n}",
        f"vllm:request_prompt_tokens_sum {100 * n}",
        f"vllm:request_prefill_kv_computed_tokens_sum {100 * n}",
    ]) + "\n"


class Engine(EngineDirect):
    def __init__(self, transport):
        self.transport = transport
        self.timeout_s = 30

    def _direct_url(self):
        return "http://engine.test:8000"


class TestRawPost(unittest.TestCase):
    def test_json_and_text_responses(self):
        t = FakeTransport({
            ("POST", "/v1/completions"): lambda *a: TransportResponse(
                200, {}, json.dumps({"ok": True})),
            ("POST", "/plain"): lambda *a: TransportResponse(500, {}, b"boom"),
        })
        e = Engine(t)
        self.assertEqual(e.raw_post("/v1/completions", {"x": 1}), (200, {"ok": True}))
        self.assertEqual(e.raw_post("/plain", {}), (500, "boom"))
        call = t.calls_for("POST", "/v1/completions")[0]
        self.assertEqual(call["url"], "http://engine.test:8000/v1/completions")
        self.assertEqual(json.loads(call["body"]), {"x": 1})


class TestTimed(unittest.TestCase):
    def _engine(self, snapshots):
        it = iter(snapshots)
        return Engine(FakeTransport({("GET", "/metrics"): lambda *a: TransportResponse(
            200, {}, next(it))}))

    def test_one_request_between_scrapes(self):
        e = self._engine([counters(3), counters(4)])
        result, delta = e.timed(lambda: "sent")
        self.assertEqual(result, "sent")
        self.assertEqual(delta["timing_source"], "vllm-metrics")
        self.assertAlmostEqual(delta["ttft_ms"], 50.0)
        self.assertAlmostEqual(delta["decode_ms"], 400.0)
        self.assertEqual(delta["completion_tokens"], 40)
        self.assertAlmostEqual(delta["decode_tps"], 100.0)

    def test_two_requests_between_scrapes_fail(self):
        with mock.patch.object(engine_direct, "METRICS_SETTLE_S", 0.0):
            e = self._engine([counters(3), counters(5), counters(5)])
            with self.assertRaises(ValueError):
                e.timed(lambda: None)

    def test_counters_settle_before_reading(self):
        # the second scrape still shows the old count; the third settles
        e = self._engine([counters(3), counters(3), counters(4)])
        _, delta = e.timed(lambda: None)
        self.assertEqual(delta["completion_tokens"], 40)

    def test_concurrent_timing_refused(self):
        gate, release = threading.Event(), threading.Event()
        e = self._engine([counters(0), counters(1)])
        errors = []

        def slow():
            gate.set()
            release.wait(5)

        worker = threading.Thread(target=lambda: e.timed(slow))
        worker.start()
        gate.wait(5)
        try:
            e.timed(lambda: None)
        except TargetError as exc:
            errors.append(str(exc))
        release.set()
        worker.join(5)
        self.assertEqual(len(errors), 1)
        self.assertIn("serial", errors[0])

    def test_metrics_http_error(self):
        e = Engine(FakeTransport({("GET", "/metrics"): lambda *a: TransportResponse(
            503, {}, b"down")}))
        with self.assertRaises(TargetError):
            e.metrics()


class TestRedaction(unittest.TestCase):
    def test_secrets_and_token_fields_are_masked(self):
        text = 'auth sk-secret-123 failed: {"token": "lease-abc"}'
        out = redact(text, "sk-secret-123")
        self.assertNotIn("sk-secret-123", out)
        self.assertNotIn("lease-abc", out)
        self.assertEqual(out.count(REDACTED), 2)

    def test_empty_secrets_are_ignored(self):
        self.assertEqual(redact("plain text", None, ""), "plain text")


if __name__ == "__main__":
    unittest.main()
