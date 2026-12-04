"""Offline unit tests for benchlib.adapters.llamacpp (fake transport).

Core invariant: this adapter is semantic-control only — it must NEVER
claim server-authoritative timing, even when the server response
contains timing fields.
"""
from __future__ import annotations

import json
import unittest

from benchlib.adapters.llamacpp import (
    LlamaCppTarget,
    LlamaCppError,
    ENV_URL,
    DEFAULT_URL,
)
from benchlib.adapters.http import TransportResponse
from benchlib.core.timing import EXPLORATORY_ONLY_SOURCES


class FakeTransport:
    def __init__(self, routes=None):
        self.routes = dict(routes or {})
        self.calls = []

    def request(self, method, url, headers=None, body=None, timeout=None):
        self.calls.append((method, url, headers, body))
        for (m, suffix), handler in self.routes.items():
            if m == method and url.endswith(suffix):
                return handler(method, url, headers, body)
        return TransportResponse(404, {}, b"no route")


def chat_handler(payload=None):
    def handler(method, url, headers, body):
        data = payload if payload is not None else {
            "choices": [{"message": {"role": "assistant",
                                     "content": "42"}}],
            "usage": {"prompt_tokens": 30, "completion_tokens": 5,
                      "prompt_tokens_details": {"cached_tokens": 10}},
        }
        return TransportResponse(200, {"content-type": "application/json"},
                                 json.dumps(data))
    return handler


class Cell:
    cell_id = "run-1/sem-a"
    arm = "baseline"
    arm_mode = "serial"
    cache_state = "warm"


PLAN = {"prompt": "explain kcache alignment", "sample_idx": 0}


class SemanticOnlyTest(unittest.TestCase):
    def _target(self, handler=None):
        return LlamaCppTarget(
            url="http://llama.test:8080", model="glm-q8",
            transport=FakeTransport(
                {("POST", "/v1/chat/completions"): handler
                 or chat_handler()}))

    def test_engine_identity_is_client_mono_exploratory(self):
        t = self._target()
        self.assertEqual(t.engine.name, "llama.cpp")
        self.assertEqual(t.engine.timing_source, "client-mono")
        self.assertIn("client-mono", EXPLORATORY_ONLY_SOURCES)
        self.assertTrue(t.semantic_only)
        self.assertFalse(t.claims_server_timing)

    def test_send_uses_client_mono_and_records_usage(self):
        t = self._target()
        s = t.send(Cell(), dict(PLAN))
        self.assertEqual(s.timing_source, "client-mono")
        self.assertEqual(s.status, "200")
        self.assertIsNotNone(s.total_ms)
        self.assertGreater(s.total_ms, 0.0)
        self.assertIsNone(s.ttft_ms)  # non-streaming: never fabricate TTFT
        self.assertEqual(s.prompt_tokens, 30)
        self.assertEqual(s.completion_tokens, 5)
        self.assertEqual(s.cached_tokens, 10)
        self.assertEqual(s.new_prefill_tokens, 20)
        self.assertEqual(len(s.output_sha256), 64)
        self.assertTrue(s.client_json["exploratory_only"])
        self.assertFalse(s.engagement_json["server_timing_claimed"])

    def test_server_timing_fields_in_response_are_ignored(self):
        payload = {
            "choices": [{"message": {"role": "assistant", "content": "x"}}],
            "usage": {"prompt_tokens": 8, "completion_tokens": 2},
            "timings": {"predicted_per_second": 999.0, "prompt_ms": 1.0,
                        "predicted_ms": 2.0},
        }
        t = self._target(chat_handler(payload))
        s = t.send(Cell(), dict(PLAN))
        self.assertEqual(s.timing_source, "client-mono")
        self.assertNotEqual(s.decode_tps, 999.0)
        self.assertFalse(s.engagement_json["server_timing_claimed"])
        self.assertNotIn("timings", json.dumps(s.client_json))

    def test_clear_cache_receipt_is_honest(self):
        receipt = self._target().clear_cache()
        self.assertFalse(receipt["cleared"])
        self.assertEqual(receipt["strategy"], "none")

    def test_engagement_receipt_flags(self):
        eng = self._target().engagement_receipt(Cell())
        self.assertTrue(eng["semantic_control_only"])
        self.assertFalse(eng["server_timing_claimed"])
        self.assertEqual(eng["timing_source"], "client-mono")

    def test_http_error_raises(self):
        t = LlamaCppTarget(url="http://llama.test:8080",
                           transport=FakeTransport())
        with self.assertRaises(LlamaCppError):
            t.send(Cell(), dict(PLAN))

    def test_env_resolution(self):
        t = LlamaCppTarget(env={ENV_URL: "http://env.host:9999/"})
        self.assertEqual(t.url, "http://env.host:9999")
        self.assertEqual(LlamaCppTarget(env={}).url, DEFAULT_URL)


if __name__ == "__main__":
    unittest.main()
