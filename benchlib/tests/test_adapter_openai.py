"""Offline tests for benchlib.adapters.openai (--target openai)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from benchlib.adapters.http import TargetError, TransportResponse
from benchlib.adapters.openai import OpenAITarget, open_target
from benchlib.tests.fakes import FakeTransport

KEY = "sk-test-secret-key-0123456789"


class FakeServer:
    """A served model, optional vLLM counters, chat completions."""

    def __init__(self, *, models=("m",), vllm=True, block=32, metrics=None):
        self.models = list(models)
        self.vllm = vllm
        self.block = block
        self.finished = 0
        self.extra_metrics = metrics
        self.bodies = []
        self.transport = FakeTransport({
            ("GET", "/v1/models"): self.list_models,
            ("GET", "/metrics"): self.metrics,
            ("GET", "/version"): lambda *a: TransportResponse(
                200, {}, json.dumps({"version": "0.99.0"})),
            ("POST", "/v1/chat/completions"): self.chat,
        })

    def list_models(self, *a):
        return TransportResponse(200, {}, json.dumps(
            {"object": "list", "data": [{"id": m, "max_model_len": 8192}
                                        for m in self.models]}))

    def metrics(self, *a):
        if not self.vllm:
            return TransportResponse(404, {}, b"not found")
        n = self.finished
        lines = [
            f'vllm:cache_config_info{{block_size="{self.block}"}} 1.0',
            f"vllm:request_decode_time_seconds_count {n}",
            f"vllm:request_decode_time_seconds_sum {0.5 * n}",
            f"vllm:time_to_first_token_seconds_count {n}",
            f"vllm:time_to_first_token_seconds_sum {0.1 * n}",
            f"vllm:request_queue_time_seconds_sum {0.0}",
            f"vllm:request_prefill_time_seconds_sum {0.1 * n}",
            f"vllm:e2e_request_latency_seconds_sum {0.6 * n}",
            f"vllm:request_generation_tokens_sum {50 * n}",
            f"vllm:request_prompt_tokens_sum {20 * n}",
        ]
        return TransportResponse(200, {}, "\n".join(lines) + "\n")

    def chat(self, method, url, headers, body):
        req = json.loads(body)
        self.bodies.append((dict(headers), req))
        self.finished += 1
        payload = {"choices": [{"message": {"role": "assistant",
                                            "content": "hello there"}}],
                   "usage": {"prompt_tokens": 20, "completion_tokens": 50}}
        if self.extra_metrics:
            payload["metrics"] = self.extra_metrics
        return TransportResponse(200, {}, json.dumps(payload))


def target(server, **kw):
    kw.setdefault("url", "http://10.1.2.3:8000")
    return OpenAITarget(transport=server.transport, env={}, **kw)


CELL = {"cell_id": "c1", "output_target": 64,
        "messages": [{"role": "user", "content": "hi"}]}


class TestAcquire(unittest.TestCase):
    def test_vllm_server_resolves_model_and_counter_timing(self):
        t = target(FakeServer())
        receipt = t.acquire()
        self.assertEqual(receipt, {"model": "m", "timing_mode": "vllm-metrics",
                                   "engine": "vllm"})
        self.assertEqual(t.engine.revision, "0.99.0")
        self.assertIsNotNone(t._cache_salt)

    def test_plain_server_falls_back_to_client_timing(self):
        t = target(FakeServer(vllm=False))
        t.acquire()
        self.assertEqual(t.timing_mode, "client-mono")
        self.assertIsNone(t._cache_salt)

    def test_explicit_vllm_metrics_needs_counters(self):
        with self.assertRaises(TargetError):
            target(FakeServer(vllm=False), timing_mode="vllm-metrics").acquire()

    def test_model_must_be_served(self):
        with self.assertRaises(TargetError):
            target(FakeServer(), model="other").acquire()

    def test_ambiguous_model_requires_flag(self):
        with self.assertRaises(TargetError):
            target(FakeServer(models=("a", "b"))).acquire()

    def test_url_required(self):
        with self.assertRaises(ValueError):
            OpenAITarget(env={})

    def test_bad_timing_mode_rejected(self):
        with self.assertRaises(ValueError):
            target(FakeServer(), timing_mode="guess")


class TestSend(unittest.TestCase):
    def test_vllm_metrics_timing_and_cache_salt(self):
        server = FakeServer()
        t = target(server)
        t.acquire()
        sample = t.send(dict(CELL), {"sample_idx": 0})
        self.assertEqual(sample.timing_source, "vllm-metrics")
        self.assertAlmostEqual(sample.ttft_ms, 100.0)
        self.assertAlmostEqual(sample.decode_ms, 500.0)
        self.assertAlmostEqual(sample.decode_tps, 100.0)
        _, body = server.bodies[-1]
        self.assertEqual(body["cache_salt"], t._cache_salt)
        salt = t._cache_salt
        self.assertEqual(t.clear_cache()["strategy"], "vllm-cache-salt")
        self.assertNotEqual(t._cache_salt, salt)

    def test_vllm_metrics_refuses_concurrency(self):
        t = target(FakeServer())
        t.acquire()
        with self.assertRaises(TargetError):
            t.send({**CELL, "concurrency": 4}, {"sample_idx": 0})

    def test_request_scoped_timing(self):
        server = FakeServer(metrics={"queue_time_ms": 5, "time_to_first_token_ms": 45,
                                     "generation_time_ms": 450})
        t = target(server, timing_mode="vllm-request")
        t.acquire()
        sample = t.send({**CELL, "concurrency": 4, "cache_state": "cold",
                         "stream_index": 2}, {"sample_idx": 0})
        self.assertEqual(sample.timing_source, "vllm-request")
        self.assertAlmostEqual(sample.ttft_ms, 50.0)
        _, body = server.bodies[-1]
        self.assertTrue(body["cache_salt"].endswith(":s2"))

    def test_client_timing_on_plain_server(self):
        server = FakeServer(vllm=False)
        t = target(server)
        t.acquire()
        sample = t.send(dict(CELL), {"sample_idx": 0})
        self.assertEqual(sample.timing_source, "client-mono")
        self.assertIsNotNone(sample.total_ms)
        self.assertEqual(sample.completion_tokens, 50)
        _, body = server.bodies[-1]
        self.assertNotIn("cache_salt", body)
        self.assertEqual(t.clear_cache(), {"cleared": False,
                                           "strategy": "salted-prompts"})

    def test_api_key_sent_but_never_exposed(self):
        server = FakeServer()
        t = target(server, api_key=KEY)
        t.acquire()
        t.send(dict(CELL), {"sample_idx": 0})
        headers, _ = server.bodies[-1]
        self.assertEqual(headers["authorization"], f"Bearer {KEY}")
        self.assertNotIn(KEY, repr(t))
        self.assertNotIn(KEY, json.dumps(t.engagement_receipt(CELL)))
        self.assertNotIn(KEY, json.dumps(t.settings_receipt()[0]))


class TestSettingsAndGates(unittest.TestCase):
    def _settings(self, doc):
        d = tempfile.mkdtemp()
        p = Path(d) / "server.json"
        p.write_text(json.dumps(doc))
        return str(p)

    def test_declared_launch_command_is_parsed(self):
        path = self._settings({
            "command": "vllm serve org/model --block-size 64 "
                       "--speculative-config '{\"method\": \"mtp\", "
                       "\"num_speculative_tokens\": 3}'",
            "image": "vllm/vllm-openai@sha256:abc"})
        t = target(FakeServer(), settings_path=path)
        t.acquire()
        settings, source = t.settings_receipt()
        self.assertTrue(source.startswith("declared:server.json"))
        self.assertEqual(settings["args"]["block-size"], 64)
        self.assertEqual(settings["spec_arms"], ["mtp"])
        self.assertEqual(settings["declared"]["image"], "vllm/vllm-openai@sha256:abc")
        self.assertEqual(t.cache_state_slack, 2 * 64 - 1)

    def test_live_block_size_without_declared_settings(self):
        t = target(FakeServer(block=32))
        t.acquire()
        self.assertEqual(t.cache_state_slack, 31)
        self.assertEqual(target(FakeServer(vllm=False)).cache_state_slack, 0)

    def test_contention_modes(self):
        self.assertIsNone(target(FakeServer()).contention_receipt())
        attested = target(FakeServer(), contention="attested").contention_receipt()
        self.assertTrue(attested.quiet)
        self.assertEqual(attested.source, "operator-attested")
        self.assertEqual(target(FakeServer(), url="http://127.0.0.1:8000").contention,
                         "local")
        with self.assertRaises(ValueError):
            target(FakeServer(), contention="trust-me")

    def test_cli_factory(self):
        t = open_target(url="http://127.0.0.1:9", model="m",
                        timing_mode="client-mono", contention="attested")
        self.assertIsInstance(t, OpenAITarget)
        self.assertEqual((t.url, t.model, t.timing_mode, t.contention),
                         ("http://127.0.0.1:9", "m", "client-mono", "attested"))


if __name__ == "__main__":
    unittest.main()
