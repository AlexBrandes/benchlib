"""Offline unit tests for benchlib.adapters.mlxserve (no network)."""
from __future__ import annotations

import hashlib
import json
import unittest

from benchlib.adapters.http import TransportResponse
from benchlib.adapters.mlxserve import (CACHE_CLEAR_PATH, DEFAULT_URL,
                                        MlxServeError, MlxServeTarget,
                                        engagement_from_log, open_target,
                                        parse_spec_log)
from benchlib.core.cache_state import SALT_MARKER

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
                if c["method"] == method and c["url"].endswith(suffix)]

    def last_body(self):
        return json.loads(self.calls[-1]["body"])


def ok(payload: dict):
    return TransportResponse(200, CHAT_HEADERS, json.dumps(payload).encode())


TIMINGS = {"prompt_n": 1000, "cached_n": 0, "prompt_ms": 800.0,
           "predicted_n": 16, "predicted_ms": 400.0,
           "predicted_per_second": 40.0, "tokenize_ms": 2.5,
           "prompt_per_second": 1250.0}

CHAT_REPLY = {"id": "cm-5",
              "choices": [{"message": {"role": "assistant", "content": "ok"}}],
              "timings": TIMINGS}

CELL = {"run_id": "run-3", "cell_id": "cell-3", "arm": "candidate",
        "arm_mode": None, "cache_state": "warm", "context_bucket": 4096,
        "prompt": "review this batch norm code", "output_target": 32,
        "seed": 11}
PLAN = {"sample_idx": 0, "prompt": "review this batch norm code"}

# Real server.zig log line shapes.
SERVER_LOG = [
    "mlx-serve listening on 127.0.0.1:8712",
    "PLD speculative decoding: ENABLED (draft_len=8, key_len=64; default for new requests)",
    "MTP: forced ON for MoE targets (--mtp; default for new requests)",
    "MTP context ceiling: 8192 tokens (--max-mtp-ctx)",
    "request 1: POST /v1/chat/completions",
    "  pld=enabled (draft_len=8, key_len=64)",
    "  mtp=disabled (logprobs requested)",
    "request 2: POST /v1/chat/completions",
    "  mtp=enabled (streaming, depth=2)",
]


def make_target(routes, **kw):
    transport = FakeTransport(routes)
    t = MlxServeTarget(url="http://mlx.test:8712", model="laguna-xs",
                       transport=transport, **kw)
    return t, transport


class SendTest(unittest.TestCase):
    def test_send_parses_server_timings(self):
        t, _ = make_target({("POST", "/v1/chat/completions"):
                            lambda *a: ok(CHAT_REPLY)})
        s = t.send(CELL, PLAN)
        self.assertEqual(s.timing_source, "mlxserve-timings")
        self.assertEqual(s.request_key, "cm-5")
        self.assertEqual(s.prefill_ms, 800.0)
        self.assertEqual(s.decode_ms, 400.0)
        self.assertEqual((s.prompt_tokens, s.completion_tokens,
                          s.cached_tokens, s.new_prefill_tokens),
                         (1000, 16, 0, 1000))
        self.assertEqual(s.decode_tps, 40.0)
        self.assertEqual(s.cold_prefill_tps, 1250.0)
        # NULL not 0: the timings object has no TTFT/total — never invented
        self.assertIsNone(s.ttft_ms)
        self.assertIsNone(s.total_ms)
        # extras kept: tokenize_ms surfaces in client_json
        self.assertEqual(s.client_json["tokenize_ms"], 2.5)
        self.assertEqual(s.output_sha256, hashlib.sha256(b"ok").hexdigest())

    def test_missing_timings_fail_closed(self):
        payload = {"id": "x", "choices": [{"message": {"content": "hi"}}],
                   "usage": {"completion_tokens": 3}}
        t, _ = make_target({("POST", "/v1/chat/completions"):
                            lambda *a: ok(payload)})
        with self.assertRaisesRegex(MlxServeError, "no timings object"):
            t.send(CELL, PLAN)

    def test_http_error_raises(self):
        t, _ = make_target({("POST", "/v1/chat/completions"):
                            lambda *a: TransportResponse(500, {}, b"boom")})
        with self.assertRaises(MlxServeError) as cm:
            t.send(CELL, PLAN)
        self.assertEqual(cm.exception.status, 500)


class ColdNonceTest(unittest.TestCase):
    def _cold_cell(self, **over):
        c = dict(CELL, cache_state="cold")
        c.update(over)
        return c

    def test_cold_prompt_gets_unique_nonce(self):
        t, tr = make_target({("POST", "/v1/chat/completions"):
                             lambda *a: ok(CHAT_REPLY)})
        s1 = t.send(self._cold_cell(), dict(PLAN))
        s2 = t.send(self._cold_cell(), dict(PLAN))
        c1 = json.loads(tr.calls_for("POST", "/v1/chat/completions")[0]["body"])
        c2 = json.loads(tr.calls_for("POST", "/v1/chat/completions")[1]["body"])
        p1 = c1["messages"][0]["content"]
        p2 = c2["messages"][0]["content"]
        self.assertTrue(p1.startswith(SALT_MARKER) and p1.endswith(PLAN["prompt"]))
        self.assertNotEqual(p1, p2)                      # unique per request
        self.assertNotEqual(s1.engagement_json["cold_nonce"],
                            s2.engagement_json["cold_nonce"])

    def test_caller_nonce_and_presalted_respected(self):
        t, tr = make_target({("POST", "/v1/chat/completions"):
                             lambda *a: ok(CHAT_REPLY)})
        t.send(self._cold_cell(), dict(PLAN, nonce="fixed42"))
        body = json.loads(tr.calls_for("POST", "/v1/chat/completions")[0]["body"])
        content = body["messages"][0]["content"]
        # The salt line is "[benchlib-nonce:<digest>:<salt>]" (digest first: cache_state).
        self.assertTrue(content.startswith(SALT_MARKER))
        self.assertIn(":fixed42]", content.split("\n", 1)[0])
        presalted = PLAN["prompt"]
        presalted = f"{SALT_MARKER}xyz]\n{presalted}"
        t.send(self._cold_cell(), {"sample_idx": 1, "prompt": presalted})
        body2 = json.loads(tr.calls_for("POST", "/v1/chat/completions")[1]["body"])
        self.assertEqual(body2["messages"][0]["content"], presalted)  # untouched

    def test_warm_prompt_untouched(self):
        t, tr = make_target({("POST", "/v1/chat/completions"):
                             lambda *a: ok(CHAT_REPLY)})
        s = t.send(CELL, dict(PLAN))
        body = json.loads(tr.calls[-1]["body"])
        self.assertEqual(body["messages"][0]["content"], PLAN["prompt"])
        self.assertIsNone(s.engagement_json["cold_nonce"])


class SpecArmTest(unittest.TestCase):
    def _flags(self, arm_mode):
        t, tr = make_target({("POST", "/v1/chat/completions"):
                             lambda *a: ok(CHAT_REPLY)})
        t.send(dict(CELL, arm_mode=arm_mode), dict(PLAN))
        return tr.last_body()

    def test_serial_arm_disables_all_spec(self):
        b = self._flags("serial")
        self.assertEqual(b["enable_pld"], False)
        self.assertEqual(b["enable_drafter"], False)
        self.assertEqual(b["enable_mtp"], False)

    def test_mode_arm_selects_single_flag(self):
        b = self._flags("mtp")
        self.assertEqual(b["enable_mtp"], True)
        self.assertEqual(b["enable_pld"], False)
        self.assertEqual(b["enable_drafter"], False)

    def test_no_arm_sends_no_flags(self):
        b = self._flags(None)
        for k in ("enable_pld", "enable_drafter", "enable_mtp"):
            self.assertNotIn(k, b)

    def test_unknown_arm_rejected(self):
        with self.assertRaises(ValueError):
            self._flags("quantum")


class SpecLogTest(unittest.TestCase):
    def test_parse_extracts_request_and_boot_events(self):
        ev = parse_spec_log(SERVER_LOG)
        scopes = [(e["scope"], e["mode"], e["state"]) for e in ev]
        self.assertIn(("boot", "pld", "enabled"), scopes)
        self.assertIn(("boot", "mtp", "enabled"), scopes)
        self.assertEqual([s for s in scopes if s[0] == "request"],
                         [("request", "pld", "enabled"),
                          ("request", "mtp", "disabled"),
                          ("request", "mtp", "enabled")])
        # "MTP context ceiling" is NOT an engagement line
        self.assertNotIn(("boot", "mtp", "off"), scopes)

    def test_last_request_line_wins(self):
        r = engagement_from_log(SERVER_LOG)
        self.assertTrue(r["verified"])
        self.assertTrue(r["engaged"])
        self.assertEqual(r["spec_mode"], "mtp")
        self.assertEqual(r["detail"], "streaming, depth=2")

    def test_disabled_request_line_means_serial(self):
        r = engagement_from_log(SERVER_LOG[:7])   # ends at mtp=disabled
        self.assertTrue(r["verified"])
        self.assertFalse(r["engaged"])
        self.assertEqual(r["spec_mode"], "serial")
        self.assertIn("mtp=disabled", r["reason"])

    def test_mtp_off_line_captured(self):
        r = engagement_from_log(["  mtp=off (ctx 131072 > --max-mtp-ctx 8192)"])
        self.assertEqual(r["spec_mode"], "serial")
        self.assertIn("ctx 131072", r["reason"])

    def test_boot_only_default_prefers_drafter(self):
        r = engagement_from_log([
            "PLD speculative decoding: ENABLED (draft_len=8; default for new requests)",
            "Drafter speculative decoding: ENABLED (block_size=4; default for new requests)"])
        self.assertTrue(r["engaged"])
        self.assertEqual(r["spec_mode"], "drafter")
        self.assertEqual(r["spec_modes"], ["pld", "drafter"])

    def test_no_lines_unverifiable(self):
        r = engagement_from_log(["booting", "listening"])
        self.assertFalse(r["verified"])
        self.assertIsNone(r["spec_mode"])


class ReceiptTest(unittest.TestCase):
    def test_engagement_receipt_reads_log_source(self):
        t, _ = make_target({}, log_source=lambda: SERVER_LOG)
        r = t.engagement_receipt(CELL)
        self.assertEqual(r["spec"]["spec_mode"], "mtp")
        self.assertEqual(r["cell_id"], "cell-3")

    def test_engagement_receipt_without_log_source(self):
        t, _ = make_target({})
        r = t.engagement_receipt(CELL)
        self.assertFalse(r["spec"]["verified"])
        self.assertIn("no server log source", r["spec"]["note"])

    def test_send_embeds_spec_receipt(self):
        t, _ = make_target({("POST", "/v1/chat/completions"):
                            lambda *a: ok(CHAT_REPLY)},
                           log_source=lambda: SERVER_LOG)
        s = t.send(CELL, dict(PLAN))
        self.assertEqual(s.engagement_json["spec"]["spec_mode"], "mtp")


class ClearCacheTest(unittest.TestCase):
    def test_absent_endpoint_reports_nonce_strategy(self):
        t, _ = make_target({})   # everything 404
        r = t.clear_cache()
        self.assertFalse(r["cleared"])
        self.assertEqual(r["status"], 404)
        self.assertEqual(r["strategy"], "nonce")

    def test_present_endpoint_passes_receipt(self):
        t, tr = make_target({("POST", CACHE_CLEAR_PATH):
                             lambda *a: ok({"evicted": 9})})
        r = t.clear_cache()
        self.assertTrue(r["cleared"])
        self.assertEqual(r["engine_receipt"], {"evicted": 9})
        self.assertEqual(t.clear()["cleared"], True)

    def test_server_error_raises(self):
        t, _ = make_target({("POST", CACHE_CLEAR_PATH):
                            lambda *a: TransportResponse(500, {}, b"x")})
        with self.assertRaises(MlxServeError):
            t.clear_cache()


class FactoryTest(unittest.TestCase):
    def test_env_resolution_and_identity(self):
        t = open_target(model="m", env={"MLX_SERVE_URL": "http://h:1/"})
        self.assertEqual(t.url, "http://h:1")
        self.assertEqual(t.engine.name, "mlx-serve")
        self.assertEqual(t.engine.timing_source, "mlxserve-timings")
        self.assertEqual(open_target(env={}).url, DEFAULT_URL)

    def test_log_path_source(self):
        import tempfile, os
        with tempfile.NamedTemporaryFile("w", suffix=".log",
                                         delete=False) as fh:
            fh.write("\n".join(SERVER_LOG))
            path = fh.name
        try:
            t = open_target(env={}, log_path=path)
            self.assertEqual(t.engagement_receipt({})["spec"]["spec_mode"],
                             "mtp")
        finally:
            os.unlink(path)


if __name__ == "__main__":
    unittest.main()
