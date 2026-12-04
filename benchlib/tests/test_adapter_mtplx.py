"""Offline unit tests for benchlib.adapters.mtplx (no network)."""
from __future__ import annotations

import hashlib
import json
import unittest

from benchlib.adapters.http import REDACTED, TransportResponse
from benchlib.adapters.mtplx import (CACHE_CLEAR_PATH, ENGAGEMENT_STAT_KEYS,
                                     DEFAULT_URL, MtplxError, MtplxTarget,
                                     open_target)

API_KEY = "mtplx-key-9c31"

CHAT_HEADERS = {"content-type": "application/json"}


class FakeTransport:
    """Duck-typed transport: routes (METHOD, url-suffix) -> handler.

    handler(method, url, headers, body) -> TransportResponse.
    Unmatched routes answer 404."""

    def __init__(self, routes=None):
        self.routes = dict(routes or {})
        self.calls = []

    def request(self, method, url, headers=None, body=None, timeout=None):
        self.calls.append({"method": method, "url": url,
                           "headers": headers or {}, "body": body})
        for (m, suffix), handler in self.routes.items():
            if m == method and url.endswith(suffix):
                return handler(method, url, headers, body)
        return TransportResponse(404, {}, b'{"error":"no such route"}')

    def calls_for(self, method, suffix):
        return [c for c in self.calls
                if c["method"] == method and url_match(c["url"], suffix)]


def url_match(url, suffix):
    return url.endswith(suffix)


def ok(payload: dict):
    return TransportResponse(200, CHAT_HEADERS, json.dumps(payload).encode())


STATS = {
    "request_id": "req-77",
    "elapsed_s": 2.0,
    "prompt_eval_time_s": 0.5,
    "decode_elapsed_s": 1.4,
    "queue_wait_s": 0.012,
    "prompt_tokens": 900,
    "cached_tokens": 600,
    "completion_tokens": 40,
    "end_to_end_tok_s": 30.0,
    "generation_mode": "mtp",
    "mtp_depth": 2,
    "requested_mtp_depth": 3,
    "accepted_by_depth": {"1": 12, "2": 4},
    "verify_calls": 16,
    "session_cache_hit": True,
    "cache_source": "hot",
    "scheduler_lane": "draft",
    "server_seed": 42,
}

CHAT_REPLY = {"id": "ignored-when-stats-have-request-id",
              "choices": [{"message": {"role": "assistant", "content": "yo"}}],
              "mtplx_stats": STATS}

CELL = {"run_id": "run-9", "cell_id": "cell-9", "arm": "baseline",
        "arm_mode": "mtp", "cache_state": "warm", "context_bucket": 8192,
        "prompt": "explain prefix caching", "output_target": 48, "seed": 3}
PLAN = {"sample_idx": 1, "prompt": "explain prefix caching"}


def make_target(routes, **kw):
    transport = FakeTransport(routes)
    t = MtplxTarget(url="http://mtplx.test:8000", api_key=API_KEY,
                    model="qwen3-32b-mtp", transport=transport, **kw)
    return t, transport


class SendTest(unittest.TestCase):
    def test_send_parses_authoritative_stats(self):
        t, tr = make_target({("POST", "/v1/chat/completions"):
                             lambda *a: ok(CHAT_REPLY)})
        s = t.send(CELL, PLAN)
        self.assertEqual(s.timing_source, "mtplx-stats")
        self.assertEqual(s.request_key, "req-77")   # engine request id wins
        self.assertEqual(s.prefill_ms, 500.0)
        self.assertEqual(s.decode_ms, 1400.0)
        self.assertEqual(s.total_ms, 2000.0)
        self.assertEqual(s.queue_ms, 12.0)          # queue_wait_s -> ms
        self.assertEqual((s.prompt_tokens, s.completion_tokens,
                          s.cached_tokens, s.new_prefill_tokens),
                         (900, 40, 600, 300))
        self.assertAlmostEqual(s.decode_tps, 40 / 1.4)
        self.assertEqual(s.cached_prefill_tps, 900 / 0.5)
        self.assertEqual(s.cold_prefill_tps, 300 / 0.5)  # new tokens rate
        self.assertEqual(s.output_sha256, hashlib.sha256(b"yo").hexdigest())
        # extras never dropped: end_to_end rate lands in client_json
        self.assertEqual(s.client_json["end_to_end_tps"], 30.0)
        self.assertIn("client_total_ms", s.client_json)

    def test_decode_derived_when_decode_elapsed_absent(self):
        stats = {k: v for k, v in STATS.items() if k != "decode_elapsed_s"}
        stats["cache_restore_time_s"] = 0.1
        t, _ = make_target({("POST", "/v1/chat/completions"):
                            lambda *a: ok({"choices": [
                                {"message": {"content": "x"}}],
                                "mtplx_stats": stats})})
        s = t.send(CELL, PLAN)
        # engine's own derivation: 2.0 - 0.5 - 0.1 = 1.4 s
        self.assertEqual(s.decode_ms, 1400.0)

    def test_missing_stats_fail_closed(self):
        payload = {"id": "x", "choices": [{"message": {"content": "hi"}}],
                   "usage": {"prompt_tokens": 5}}
        t, _ = make_target({("POST", "/v1/chat/completions"):
                            lambda *a: ok(payload)})
        with self.assertRaisesRegex(MtplxError, "fail-closed"):
            t.send(CELL, PLAN)

    def test_http_error_redacts_key(self):
        def boom(method, url, headers, body):
            return TransportResponse(502, {},
                                     f"bad {API_KEY}".encode())
        t, _ = make_target({("POST", "/v1/chat/completions"): boom})
        with self.assertRaises(MtplxError) as cm:
            t.send(CELL, PLAN)
        self.assertEqual(cm.exception.status, 502)
        self.assertNotIn(API_KEY, str(cm.exception))
        self.assertIn(REDACTED, str(cm.exception))

    def test_request_body_and_auth(self):
        t, tr = make_target({("POST", "/v1/chat/completions"):
                             lambda *a: ok(CHAT_REPLY)})
        t.send(CELL, PLAN)
        call = tr.calls_for("POST", "/v1/chat/completions")[0]
        body = json.loads(call["body"])
        self.assertEqual(body["model"], "qwen3-32b-mtp")
        self.assertEqual(body["max_tokens"], 48)
        self.assertEqual(body["seed"], 3)
        self.assertIs(body["stream"], False)
        self.assertEqual(call["headers"]["authorization"],
                         f"Bearer {API_KEY}")


class CacheClearTest(unittest.TestCase):
    def test_clear_posts_admin_endpoint_with_receipt(self):
        engine = {"cleared": True, "quiesced_ms": 4,
                  "mlx_cache_cleanup": True, "peak_memory_reset": True}
        t, tr = make_target({("POST", CACHE_CLEAR_PATH):
                             lambda *a: ok(engine)})
        r = t.clear_cache()
        self.assertTrue(r["cleared"])
        self.assertEqual(r["engine_receipt"], engine)
        calls = tr.calls_for("POST", CACHE_CLEAR_PATH)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["body"], b"{}")
        self.assertEqual(t.clear()["cleared"], True)   # alias

    def test_clear_fail_closed(self):
        t, _ = make_target({("POST", CACHE_CLEAR_PATH):
                            lambda *a: TransportResponse(500, {}, b"oops")})
        with self.assertRaises(MtplxError) as cm:
            t.clear_cache()
        self.assertEqual(cm.exception.status, 500)


class EngagementTest(unittest.TestCase):
    def test_receipt_unverified_before_any_request(self):
        t, _ = make_target({})
        r = t.engagement_receipt(CELL)
        self.assertFalse(r["verified"])
        self.assertIn("unverified", r["note"])

    def test_receipt_uses_server_stats_never_launch_env(self):
        t, _ = make_target({("POST", "/v1/chat/completions"):
                            lambda *a: ok(CHAT_REPLY)})
        t.send(CELL, PLAN)
        r = t.engagement_receipt(CELL)
        self.assertTrue(r["verified"])
        self.assertEqual(r["stats"]["generation_mode"], "mtp")
        self.assertEqual(r["stats"]["mtp_depth"], 2)
        self.assertEqual(r["stats"]["accepted_by_depth"], {"1": 12, "2": 4})
        self.assertEqual(r["stats"]["cache_source"], "hot")
        # receipt fields are exclusively server-reported stat keys
        self.assertTrue(set(r["stats"]) <= set(ENGAGEMENT_STAT_KEYS))
        self.assertNotIn(API_KEY, json.dumps(r, default=str))

    def test_per_sample_engagement_carries_mode(self):
        t, _ = make_target({("POST", "/v1/chat/completions"):
                            lambda *a: ok(CHAT_REPLY)})
        s = t.send(CELL, PLAN)
        self.assertEqual(s.engagement_json["generation_mode"], "mtp")
        self.assertEqual(s.engagement_json["mtp_depth"], 2)


class CacheControllerTest(unittest.TestCase):
    def test_seed_reports_cache_provenance(self):
        t, tr = make_target({("POST", "/v1/chat/completions"):
                             lambda *a: ok(CHAT_REPLY)})
        r = t.seed(CELL)
        self.assertTrue(r["seeded"])
        self.assertEqual(r["cached_tokens"], 600)
        self.assertTrue(r["session_cache_hit"])
        self.assertEqual(r["cache_source"], "hot")
        self.assertEqual(json.loads(tr.calls[-1]["body"])["max_tokens"], 1)


class FactoryTest(unittest.TestCase):
    def test_env_resolution(self):
        t = open_target(model="m",
                        env={"MTPLX_URL": "http://h:11300/",
                             "MTPLX_API_KEY": "kk"})
        self.assertEqual(t.url, "http://h:11300")
        self.assertEqual(t._api_key, "kk")

    def test_defaults_and_identity(self):
        t = open_target(env={})
        self.assertEqual(t.url, DEFAULT_URL)
        self.assertEqual(t.engine.name, "mtplx")
        self.assertEqual(t.engine.timing_source, "mtplx-stats")
        self.assertNotIn(API_KEY, repr(
            MtplxTarget(api_key=API_KEY, env={})))


if __name__ == "__main__":
    unittest.main()
