"""Offline unit tests for benchlib.adapters.ds4 (fake transport + tmp logs)."""
from __future__ import annotations

import json
import os
import tempfile
import unittest

from benchlib.adapters.ds4 import (
    Ds4Target,
    Ds4TimingError,
    ENV_KV_ROOT,
    ENV_LOG,
    ENV_URL,
    DEFAULT_URL,
)
from benchlib.adapters.http import TransportResponse

CHAT_BODY = {
    "choices": [{"message": {"role": "assistant", "content": "the answer"}}],
    "usage": {"prompt_tokens": 100, "completion_tokens": 64,
              "prompt_tokens_details": {"cached_tokens": 0}},
}

LOG_LINES = (
    "chat ctx=0..32768:4096 gen=64 ... decoding 100.0% avg=41.2 t/s\n"
    "prefill chunk 2048 avg=812.44 t/s\n"
    "chat ctx=0..32768:4096 gen=64 ... finish=stop 3.51s\n"
)


class FakeTransport:
    """Routes (METHOD, url-suffix) -> handler(method, url, headers, body)."""

    def __init__(self, routes=None):
        self.routes = dict(routes or {})
        self.calls = []

    def request(self, method, url, headers=None, body=None, timeout=None):
        self.calls.append((method, url, headers, body))
        for (m, suffix), handler in self.routes.items():
            if m == method and url.endswith(suffix):
                return handler(method, url, headers, body)
        return TransportResponse(404, {}, b"no route")


def chat_handler(log_path=None, usage_over=None):
    """Returns 200 chat JSON; if log_path given, appends the log record at
    serve time (mirrors the server flushing finish= on request end)."""
    def handler(method, url, headers, body):
        usage = dict(CHAT_BODY["usage"])
        if usage_over:
            usage.update(usage_over)
        if log_path is not None:
            with open(log_path, "a") as fh:
                fh.write(LOG_LINES)
        payload = {**CHAT_BODY, "usage": usage}
        return TransportResponse(200, {"content-type": "application/json"},
                                 json.dumps(payload))
    return handler


class Cell:
    cell_id = "run-1/cell-a"
    arm = "candidate"
    arm_mode = "serial"
    cache_state = "cold"


PLAN = {"prompt": "what does grep -do 9 do?", "sample_idx": 0,
        "max_tokens": 64, "temperature": 0.0, "seed": 42}


class SendTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        self.cell, self.plan = Cell(), dict(PLAN)

    def tearDown(self):
        self.tmp.cleanup()

    def _target(self, log_path=None, transport=None, **kw):
        if transport is None:
            transport = FakeTransport(
                {("POST", "/v1/chat/completions"): chat_handler(log_path)})
        return Ds4Target(url="http://ds4.test:8095", model="glm-5.3",
                         transport=transport,
                         kv_root=self.root, log_path=log_path, **kw)

    def test_send_without_log_makes_no_authoritative_claim(self):
        t = self._target()
        s = t.send(self.cell, self.plan)
        self.assertEqual(s.status, "200")
        self.assertIsNone(s.timing_source)
        self.assertIsNone(s.decode_tps)
        self.assertEqual(s.prompt_tokens, 100)
        self.assertEqual(s.completion_tokens, 64)
        self.assertEqual(s.cached_tokens, 0)
        self.assertEqual(s.new_prefill_tokens, 100)
        self.assertFalse(s.engagement_json["authoritative_timing"])
        self.assertEqual(len(s.output_sha256), 64)

    def test_authoritative_decode_joins_from_log(self):
        log = os.path.join(self.root, "ds4.log")
        open(log, "w").close()
        t = self._target(log_path=log)
        s = t.send(self.cell, self.plan)
        self.assertEqual(s.timing_source, "ds4-log")
        self.assertEqual(s.decode_tps, 41.2)
        self.assertAlmostEqual(s.decode_ms, 64 / 41.2 * 1000.0, places=6)
        self.assertAlmostEqual(s.total_ms, 3510.0, places=3)
        self.assertEqual(s.cold_prefill_tps, 812.44)
        self.assertTrue(s.engagement_json["authoritative_timing"])
        self.assertEqual(s.completion_tokens, 64)
        self.assertIsNotNone(s.client_json["ds4_log"])

    def test_missing_log_record_fails_closed(self):
        log = os.path.join(self.root, "ds4.log")
        open(log, "w").close()
        t = self._target(log_path=log, transport=FakeTransport(
            {("POST", "/v1/chat/completions"): chat_handler(None)}),
            log_grace_s=0.05)
        with self.assertRaises(Ds4TimingError):
            t.send(self.cell, self.plan)

    def test_gen_mismatch_fails_closed(self):
        log = os.path.join(self.root, "ds4.log")
        open(log, "w").close()
        t = self._target(log_path=log, transport=FakeTransport(
            {("POST", "/v1/chat/completions"):
             chat_handler(log, usage_over={"completion_tokens": 7})}))
        with self.assertRaises(Ds4TimingError):
            t.send(self.cell, self.plan)

    def test_http_error_raises(self):
        t = Ds4Target(url="http://ds4.test:8095", transport=FakeTransport(),
                      kv_root=self.root)
        with self.assertRaises(Exception) as ctx:
            t.send(self.cell, self.plan)
        self.assertIn("404", str(ctx.exception))

    def test_engine_url_is_the_server_itself(self):
        """sparkdash measures the engine directly: the ds4 target's engine
        endpoint is its own URL, never the gateway."""
        t = Ds4Target(url="http://127.0.0.1:9003/", transport=FakeTransport(),
                      kv_root=self.root)
        self.assertEqual(t.engine_url(), "http://127.0.0.1:9003")

    def test_default_transport_constructs(self):
        """The CLI factory passes no transport: the stdlib default must exist."""
        from benchlib.adapters.ds4 import open_target
        t = open_target(url="http://127.0.0.1:9003", kv_root=self.root)
        self.assertEqual(type(t.transport).__name__, "UrllibTransport")


class KvDirTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = os.path.join(self.tmp.name, "kv")

    def tearDown(self):
        self.tmp.cleanup()

    def test_unique_kv_dir_per_arm_with_server_flags(self):
        t1 = Ds4Target(transport=FakeTransport(), kv_root=self.root, arm="a")
        t2 = Ds4Target(transport=FakeTransport(), kv_root=self.root, arm="b")
        self.assertNotEqual(t1.kv_dir, t2.kv_dir)
        self.assertTrue(os.path.isdir(t1.kv_dir))
        self.assertTrue(os.path.isdir(t2.kv_dir))
        self.assertEqual(t1.server_flags(), ["--kv-disk-dir", t1.kv_dir])

    def test_clear_cache_rotates_with_honest_receipt(self):
        t = Ds4Target(transport=FakeTransport(), kv_root=self.root, arm="a")
        old = t.kv_dir
        receipt = t.clear_cache()
        self.assertFalse(receipt["cleared"])
        self.assertEqual(receipt["strategy"], "fresh-kv-dir-per-arm")
        self.assertNotEqual(receipt["kv_dir"], old)
        self.assertTrue(os.path.isdir(receipt["kv_dir"]))
        self.assertEqual(t.engine.flags["kv_dir"], receipt["kv_dir"])


class EnvTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_env_resolution(self):
        log = os.path.join(self.tmp.name, "srv.log")
        env = {ENV_URL: "http://env.host:9/",
               ENV_LOG: log,
               ENV_KV_ROOT: os.path.join(self.tmp.name, "kvroot")}
        t = Ds4Target(transport=FakeTransport(), env=env)
        self.assertEqual(t.url, "http://env.host:9")
        self.assertEqual(t.log_path, log)
        self.assertTrue(t.kv_dir.startswith(env[ENV_KV_ROOT]))
        self.assertTrue(t.require_log)

    def test_defaults(self):
        t = Ds4Target(transport=FakeTransport(), env={},
                      kv_root=self.tmp.name)
        self.assertEqual(t.url, DEFAULT_URL)
        self.assertIsNone(t.log_path)
        self.assertFalse(t.require_log)
        self.assertEqual(t.engine.timing_source, "ds4-log")


if __name__ == "__main__":
    unittest.main()
