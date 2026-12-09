"""Offline unit tests for benchlib.adapters.omlx (no network)."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import unittest

from benchlib.adapters.http import REDACTED, TransportResponse
from benchlib.adapters.omlx import (DEFAULT_URL, HOT_CACHE_CLEAR, OmlxError,
                                    OmlxTarget, SSD_CACHE_CLEAR, open_target)

API_KEY = "omlx-admin-key-88bd71e2"
TOKEN = "sekrit-lease-token-4f7a2b"

CHAT_HEADERS = {"content-type": "application/json"}


class FakeTransport:
    """Duck-typed transport: routes (METHOD, url-suffix) -> handler.

    handler(method, url, headers, body) -> TransportResponse.
    Unmatched routes answer 404 (mirrors test_adapter_gateway)."""

    def __init__(self, routes=None):
        self.routes = dict(routes or {})
        self.calls = []  # dicts: method, url, headers, body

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


def ok(payload: dict):
    return TransportResponse(200, CHAT_HEADERS, json.dumps(payload).encode())


USAGE = {
    "time_to_first_token": 0.123,
    "prompt_eval_duration": 0.5,
    "generation_duration": 1.0,
    "total_time": 1.7,
    "prompt_tokens": 1000,
    "completion_tokens": 50,
    "prompt_tokens_details": {"cached_tokens": 800},
}

CHAT_REPLY = {"id": "gen-77",
              "choices": [{"message": {"role": "assistant", "content": "hi"}}],
              "usage": USAGE}

CELL = {"run_id": "run-1", "cell_id": "cell-1", "arm": "candidate",
        "arm_mode": "serial", "cache_state": "warm", "context_bucket": 4096,
        "prompt": "what does grep -c do?", "output_target": 64, "seed": 7}
PLAN = {"sample_idx": 2, "prompt": "what does grep -c do?"}


def make_target(routes, **kw):
    transport = FakeTransport(routes)
    t = OmlxTarget(url="http://omlx.test:8000", api_key=API_KEY,
                   model="deepseek-v4-flash", transport=transport, **kw)
    return t, transport


class SendTest(unittest.TestCase):
    def test_send_fills_sample_from_server_usage(self):
        t, tr = make_target({("POST", "/v1/chat/completions"):
                             lambda *a: ok(CHAT_REPLY)})
        s = t.send(CELL, PLAN)
        self.assertEqual(s.timing_source, "omlx-usage")
        self.assertEqual(s.status, "200")
        self.assertEqual(s.request_key, "gen-77")
        self.assertEqual(s.ttft_ms, 123.0)
        self.assertEqual(s.prefill_ms, 500.0)
        self.assertEqual(s.decode_ms, 1000.0)
        self.assertEqual(s.total_ms, 1700.0)
        self.assertEqual((s.prompt_tokens, s.completion_tokens,
                          s.cached_tokens, s.new_prefill_tokens),
                         (1000, 50, 800, 200))
        self.assertEqual(s.decode_tps, 50.0)          # 50 tok / 1.0 s decode
        self.assertAlmostEqual(s.cached_prefill_tps, 1000 / 0.123)
        self.assertEqual(s.cold_prefill_tps, 400.0)  # 200 new tok / 0.5 s
        self.assertEqual(
            s.output_sha256, hashlib.sha256(b"hi").hexdigest())
        self.assertEqual(s.run_id, "run-1")
        self.assertEqual(s.sample_idx, 2)

    def test_send_body_headers_and_engagement(self):
        t, tr = make_target({("POST", "/v1/chat/completions"):
                             lambda *a: ok(CHAT_REPLY)})
        s = t.send(CELL, PLAN)
        call = tr.calls_for("POST", "/v1/chat/completions")[0]
        body = json.loads(call["body"])
        self.assertEqual(body["model"], "deepseek-v4-flash")
        self.assertEqual(body["messages"],
                         [{"role": "user", "content": PLAN["prompt"]}])
        self.assertEqual(body["max_tokens"], 64)      # from cell.output_target
        self.assertEqual(body["seed"], 7)
        self.assertEqual(call["headers"]["authorization"],
                         f"Bearer {API_KEY}")
        self.assertEqual(s.engagement_json["requested_model"],
                         "deepseek-v4-flash")
        self.assertTrue(s.engagement_json["usage_echo_seen"])
        self.assertIn("client_total_ms", s.client_json)

    def test_send_without_usage_fails_closed(self):
        payload = {"id": "x", "choices": [{"message": {"content": "hi"}}]}
        t, _ = make_target({("POST", "/v1/chat/completions"):
                            lambda *a: ok(payload)})
        with self.assertRaisesRegex(OmlxError, "no usage object"):
            t.send(CELL, PLAN)

    def test_send_http_error_redacts_key(self):
        def boom(method, url, headers, body):
            return TransportResponse(500, {},
                                     f'{{"error":"auth {API_KEY}"}}'.encode())
        t, _ = make_target({("POST", "/v1/chat/completions"): boom})
        with self.assertRaises(OmlxError) as cm:
            t.send(CELL, PLAN)
        self.assertEqual(cm.exception.status, 500)
        self.assertNotIn(API_KEY, str(cm.exception))
        self.assertIn(REDACTED, str(cm.exception))


class CacheClearTest(unittest.TestCase):
    def _routes(self):
        return {("POST", HOT_CACHE_CLEAR):
                lambda *a: ok({"cleared": True, "freed": 1234}),
                ("POST", SSD_CACHE_CLEAR):
                lambda *a: ok({"cleared": True, "files": 3})}

    def test_clear_hits_both_admin_endpoints(self):
        t, tr = make_target(self._routes())
        r = t.clear_cache()
        self.assertTrue(r["cleared"])
        self.assertEqual(r["engine_receipt"],
                         {"hot": {"cleared": True, "freed": 1234},
                          "ssd": {"cleared": True, "files": 3}})
        for suffix in (HOT_CACHE_CLEAR, SSD_CACHE_CLEAR):
            calls = tr.calls_for("POST", suffix)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]["body"], b"{}")
            self.assertEqual(calls[0]["headers"]["authorization"],
                             f"Bearer {API_KEY}")

    def test_clear_fail_closed_on_endpoint_error(self):
        routes = {("POST", HOT_CACHE_CLEAR):
                  lambda *a: TransportResponse(503, {}, b"busy"),
                  ("POST", SSD_CACHE_CLEAR): lambda *a: ok({"cleared": True})}
        t, tr = make_target(routes)
        with self.assertRaises(OmlxError) as cm:
            t.clear_cache()
        self.assertEqual(cm.exception.status, 503)
        # hot failed first: ssd endpoint must NOT have been called
        self.assertEqual(tr.calls_for("POST", SSD_CACHE_CLEAR), [])

    def test_clear_alias_matches_cache_controller(self):
        t, _ = make_target(self._routes())
        self.assertEqual(t.clear()["cleared"], True)


class ModelSettingsTest(unittest.TestCase):
    def test_set_and_toggle_put_partial_settings(self):
        seen = {}

        def put_settings(method, url, headers, body):
            seen["url"] = url
            seen["body"] = json.loads(body)
            return ok({"ok": True, "applied": seen["body"]})

        t, tr = make_target(
            {("PUT", "/admin/api/models/q27b/settings"): put_settings})
        r = t.set_model_settings("q27b", {"mtp_depth": 3})
        self.assertTrue(r["updated"])
        self.assertEqual(seen["body"], {"mtp_depth": 3})  # partial update
        self.assertEqual(r["engine_receipt"]["applied"], {"mtp_depth": 3})
        t.toggle_model_setting("q27b", "enable_pld", False)
        self.assertEqual(seen["body"], {"enable_pld": False})
        self.assertEqual(len(tr.calls_for("PUT", "/settings")), 2)

    def test_get_model_settings_reads_engine_list(self):
        t, _ = make_target({("GET", "/admin/api/models"):
                            lambda *a: ok({"models": [
                                {"model_id": "q27b",
                                 "settings": {"mtp_depth": 2}},
                                {"model_id": "other", "settings": {}}]})})
        self.assertEqual(t.get_model_settings("q27b"), {"mtp_depth": 2})
        with self.assertRaisesRegex(OmlxError, "not found"):
            t.get_model_settings("missing")

    def test_settings_receipt_derives_spec_and_version(self):
        models = {"models": [{"id": "deepseek-v4-flash",
                              "settings": {"mtp_enabled": True,
                                           "mtp_fixed_depth": None,
                                           "dflash_enabled": False}}]}
        t, _ = make_target({("GET", "/admin/api/models"): lambda *a: ok(models),
                            ("GET", "/api/status"): lambda *a: ok({"version": "0.8.5"})})
        settings, source = t.settings_receipt()
        self.assertEqual(source, "omlx-model-settings")
        self.assertEqual(settings["spec"], {"method": "mtp", "depth": "adaptive"})
        self.assertEqual(settings["spec_arms"], ["mtp"])
        self.assertEqual(settings["server"], {"version": "0.8.5"})

    def test_settings_receipt_without_status_or_spec(self):
        models = {"models": [{"id": "deepseek-v4-flash",
                              "settings": {"mtp_enabled": False}}]}
        t, _ = make_target({("GET", "/admin/api/models"): lambda *a: ok(models)})
        settings, _ = t.settings_receipt()
        self.assertEqual(settings["spec"], {})
        self.assertEqual(settings["spec_arms"], [])
        self.assertNotIn("server", settings)

    def test_omlx_spec_methods(self):
        from benchlib.adapters.omlx import omlx_spec
        self.assertEqual(omlx_spec({"mtp_enabled": True, "mtp_fixed_depth": 3}),
                         {"method": "mtp", "num_speculative_tokens": 3})
        self.assertEqual(omlx_spec({"mtp_enabled": True, "mtp_adaptive_max_depth": 4}),
                         {"method": "mtp", "depth": "adaptive", "max_depth": 4})
        self.assertEqual(omlx_spec({"vlm_mtp_enabled": True, "vlm_mtp_draft_model": "d",
                                    "vlm_mtp_draft_block_size": 3}),
                         {"method": "mtp", "model": "d", "num_speculative_tokens": 3})
        self.assertEqual(omlx_spec({"dflash_enabled": True, "dflash_draft_model": "z",
                                    "mtp_enabled": True}),
                         {"method": "dflash", "model": "z"})
        self.assertEqual(omlx_spec({}), {})

    def test_engine_url_is_the_engine(self):
        t, _ = make_target({})
        self.assertEqual(t.engine_url(), "http://omlx.test:8000")

    def test_seed_sends_minimal_request_and_returns_receipt(self):
        t, tr = make_target({("POST", "/v1/chat/completions"):
                             lambda *a: ok(CHAT_REPLY)})
        r = t.seed(CELL)
        body = json.loads(tr.calls[-1]["body"])
        self.assertEqual(body["max_tokens"], 1)
        self.assertTrue(r["seeded"])
        self.assertEqual(r["cached_tokens"], 800)

    def test_verify_returns_engine_reported_fields(self):
        t, _ = make_target({})
        r = t.verify(_mini_sample())
        self.assertEqual(r["cached_tokens"], 512)
        self.assertEqual(r["prompt_tokens"], 1000)
        self.assertEqual(r["timing_source"], "omlx-usage")

    def test_engagement_receipt_has_usage_and_no_key(self):
        t, _ = make_target({("POST", "/v1/chat/completions"):
                            lambda *a: ok(CHAT_REPLY)})
        r0 = t.engagement_receipt(CELL)
        self.assertIsNone(r0["last_usage"])   # nothing sent yet
        t.send(CELL, PLAN)
        r = t.engagement_receipt(CELL)
        self.assertEqual(r["last_usage"], USAGE)
        self.assertEqual(r["cell_id"], "cell-1")
        self.assertNotIn(API_KEY, json.dumps(r))

    def test_repr_never_leaks_key(self):
        t, _ = make_target({})
        self.assertNotIn(API_KEY, repr(t))
        self.assertIn("key=set", repr(t))


class FactoryTest(unittest.TestCase):
    def test_open_target_env_resolution(self):
        t = open_target(model="m", url=None,
                        env={"OMLX_URL": "http://h:9/", "OMLX_API_KEY": "k9"})
        self.assertEqual(t.url, "http://h:9")
        self.assertEqual(t._api_key, "k9")
        self.assertEqual(t.model, "m")

    def test_defaults(self):
        t = open_target(env={})
        self.assertEqual(t.url, DEFAULT_URL)
        self.assertEqual(t.engine.name, "omlx")
        self.assertEqual(t.engine.timing_source, "omlx-usage")


def _mini_sample():
    from benchlib.core.model import Sample
    return Sample(run_id="r", cell_id="c", sample_idx=0,
                  timing_source="omlx-usage", prompt_tokens=1000,
                  cached_tokens=512)


if __name__ == "__main__":
    unittest.main()
