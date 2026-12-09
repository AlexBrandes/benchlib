"""sparkdash: the sparkDash port matches sparkDash byte for byte, and a run
against a fake engine produces the published tables."""
from __future__ import annotations

import hashlib
import io
import json
import os
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from benchlib.workloads import sparkdash_protocol as S

# Captured by fixtures/sparkdash_capture.mjs: sparkDash 3e6d4ef's own code run
# against a recording fake server (node sparkdash_capture.mjs <sparkdash> <out> 3e6d4ef).
FIXTURE = json.loads((Path(__file__).parent / "fixtures"
                      / "sparkdash_3e6d4ef.json").read_text())
UUID0 = "00000000-0000-0000-0000-000000000000"


def _canon(bodies):
    return sorted(bodies, key=lambda b: json.dumps(b, sort_keys=True))


class TestSparkdashParity(unittest.TestCase):

    def test_commit(self):
        self.assertEqual(FIXTURE["sparkdash_commit"], S.SPARKDASH_COMMIT)

    def test_decode_prompts(self):
        for kind, by_n in FIXTURE["prompts"].items():
            for n, prompts in by_n.items():
                self.assertEqual(S.decode_prompts(int(n), kind), prompts, (kind, n))
        self.assertEqual(S.DECODE_CODE_WARMUP_PROMPT, FIXTURE["code_warmup_prompt"])

    def test_decode_request_bodies(self):
        for key, bodies in FIXTURE["decode_bodies"].items():
            kind, conc = key.split("/")
            mine = [S.wave_request_body("MODEL", p, 400)
                    for p in S.decode_prompts(int(conc), kind)]
            self.assertEqual(_canon(mine), _canon(bodies), key)

    def test_prefill_prompt_and_body(self):
        for n, want in FIXTURE["prefill_prompt"].items():
            got = S.build_prefill_prompt(int(n), "SALT")
            self.assertEqual(hashlib.sha256(got.encode()).hexdigest(), want["sha256"], n)
            self.assertEqual(len(got), want["chars"])
        # The captured body used a real UUID salt (36 chars), relabeled SALT.
        body = S.prefill_request_body("MODEL", S.build_prefill_prompt(1024, UUID0))
        body["messages"][0]["content"] = body["messages"][0]["content"].replace(UUID0, "SALT")
        self.assertEqual(body, FIXTURE["prefill_body"])

    def test_repeats_and_rate_formula(self):
        for n, want in FIXTURE["repeats"].items():
            self.assertEqual(S.repeats_for_size(int(n)), want)
        for case in FIXTURE["rate"]:
            s = case["sample"]
            got = S.rate_from_sample({
                "prompt_tokens": s["promptTokens"], "ttft_ms": s["ttftMs"],
                "cached_tokens": s["cachedTokens"],
                "server_prompt_ms": s["serverPromptMs"],
                "server_prompt_n": s["serverPromptN"]}, case["overhead_ms"])
            want = case["result"]
            self.assertEqual((got["tps"], got["method"], got["low_confidence"],
                              got.get("reason")),
                             (want["tps"], want["method"], want["lowConfidence"],
                              want.get("reason")))

    def test_wave_stats(self):
        # Two streams: aggregate spans earliest first -> latest last token.
        rs = [{"ttft_ms": 100, "decode_tokens": 399, "decode_tps": 399 / 4.0,
               "t0": 0.0, "t_first": 0.1, "t_last": 4.1, "prefill_tokens": 50,
               "prefill_tps": 500, "error": None},
              {"ttft_ms": 300, "decode_tokens": 399, "decode_tps": 399 / 4.0,
               "t0": 0.0, "t_first": 0.3, "t_last": 4.3, "prefill_tokens": 50,
               "prefill_tps": 167, "error": None}]
        st = S.wave_stats(rs)
        self.assertAlmostEqual(st["aggregate_decode_tps"], 798 / 4.2)
        self.assertAlmostEqual(st["mean_decode_tps"], 99.75)
        self.assertAlmostEqual(st["mean_ttft_ms"], 200)
        one = S.wave_stats(rs[:1])
        self.assertAlmostEqual(one["shown_aggregate_tps"], one["mean_decode_tps"])


class Engine(BaseHTTPRequestHandler):
    """Fake engine: ~1 ms per prompt token of prefill, 2 ms per output token."""
    bodies: list = []

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        Engine.bodies.append(body)
        prompt = body["messages"][0]["content"]
        ptoks = max(1, len(prompt) // 4)
        n = body.get("min_tokens") or min(body["max_tokens"], 3)
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.end_headers()
        time.sleep(0.002 + ptoks / 2_000_000)
        for _ in range(n):
            self.wfile.write(b'data: {"choices":[{"delta":{"content":"x"}}]}\n\n')
            self.wfile.flush()
            time.sleep(0.0005)
        usage = {"prompt_tokens": ptoks, "completion_tokens": n,
                 "prompt_tokens_details": {"cached_tokens": 0}}
        self.wfile.write(f"data: {json.dumps({'choices': [], 'usage': usage})}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")


class TestPublicRun(unittest.TestCase):

    def test_run_produces_published_tables(self):
        srv = ThreadingHTTPServer(("127.0.0.1", 0), Engine)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        from benchlib.cli import _args_ns
        from benchlib.core.store import open_store
        from benchlib.workloads import sparkdash
        Engine.bodies = []
        with TemporaryDirectory() as td, mock.patch.dict(os.environ, {"BENCHLIB_RUNTIME": td}):
            class T:
                name = "fake"; model = "m"; host_id = "h"
                url = "http://unused"
                def engine_url(self):
                    return f"http://127.0.0.1:{srv.server_address[1]}"
            store = open_store(Path(td) / "b.sqlite")
            ns = _args_ns({"out_dir": str(Path(td) / "runs"), "purpose": "baseline",
                           "concurrency": [1, 2], "sizes": [1024, 4096],
                           "decode_types": ["prose", "code"], "model": "m"})
            run = sparkdash.run(sparkdash.WORKLOAD, T(), store, ns)
            self.assertEqual(run.verdict, "valid")
            receipt = json.loads(Path(run.receipt_path).read_text())
            tables = receipt["tables"]
            self.assertEqual([r["concurrency"] for r in tables["decode"]["prose"]], [1, 2])
            c2 = tables["decode"]["code"][1]
            self.assertEqual((c2["streams_ok"], c2["total_decode_tokens"]), (2, 798))
            self.assertEqual([r["target_tokens"] for r in tables["prefill"]], [1024, 4096])
            self.assertTrue(all(r["samples"] == 3 for r in tables["prefill"]))
            self.assertTrue(all(r["decode_tps"] > 0 for r in tables["depth_decode"]))
            # Request sequence: per type warm-up + waves; prefill warm-ups
            # 512/4096, 3 calibration prompts, 3 repeats per size; depth 3 each.
            measured = [b for b in Engine.bodies if b.get("ignore_eos")]
            self.assertEqual(len(measured), 2 * (1 + 2) + 2 * 3)
            prefill = [b for b in Engine.bodies if b["max_tokens"] == S.GEN_MAX_TOKENS]
            self.assertEqual(len(prefill), 2 + 3 + 2 * 3)
            store.close()

    def test_needs_engine_endpoint(self):
        from benchlib.cli import _args_ns
        from benchlib.workloads import sparkdash
        class T:
            name = "gw"; model = "m"; host_id = "h"; url = "http://gw"
        with TemporaryDirectory() as td, mock.patch.dict(os.environ, {"BENCHLIB_RUNTIME": td}):
            from benchlib.core.store import open_store
            store = open_store(Path(td) / "b.sqlite")
            with self.assertRaises(ValueError):
                sparkdash.run(sparkdash.WORKLOAD, T(), store,
                              _args_ns({"out_dir": td, "purpose": "baseline"}))
            store.close()


class TestPublicFailures(unittest.TestCase):
    def test_stream_preserves_sse_error(self):
        from benchlib.workloads import sparkdash
        response = io.BytesIO(
            b'data: {"error":{"message":"context_limit","type":"invalid_request_error"}}\n\n'
            b'data: [DONE]\n\n')
        with mock.patch.object(sparkdash.urllib.request, "urlopen", return_value=response):
            result = sparkdash._stream_once("http://unused", {"messages": []}, 1)
        self.assertIn("context_limit", result["error"] or "")
        self.assertEqual(result["completion_tokens"], 0)

    def test_empty_depth_stream_is_invalid(self):
        from benchlib.workloads import sparkdash
        sample = {"error": None, "completion_tokens": 0, "decode_tokens": 0}
        with mock.patch.object(sparkdash, "stream_request", return_value=sample):
            row, _ = sparkdash._depth_row("http://unused", "m", 65536)
        self.assertEqual(row["samples"], 0)
        self.assertIsNotNone(row["error"])

    def test_short_depth_stream_is_not_a_forced_length_measurement(self):
        from benchlib.workloads import sparkdash
        sample = {"error": None, "completion_tokens": 399, "decode_tokens": 398}
        with mock.patch.object(sparkdash, "stream_request", return_value=sample):
            row, _ = sparkdash._depth_row("http://unused", "m", 4096)
        self.assertEqual(row["samples"], 0)
        self.assertIsNotNone(row["error"])

    def test_report_does_not_publish_invalid_or_empty_rates(self):
        from benchlib.workloads import sparkdash
        receipt = {
            "cells": [{"cell_id": "decode.code.c2", "verdict": "invalid",
                       "invalid_reason": "streams did not produce exactly 400 tokens"}],
            "tables": {
                "decode": {"code": [{"concurrency": 2, "streams_ok": 2,
                    "shown_aggregate_tps": 1234.5, "mean_decode_tps": 617.25,
                    "mean_ttft_ms": 1}]},
                "depth_decode": [
                    {"target_tokens": 4096, "prompt_tokens": 4122, "samples": 3,
                     "decode_tps": 42.5, "ttft_ms": 1000},
                    {"target_tokens": 65536, "samples": 0, "decode_tps": 0, "error": None}],
            }}
        text = sparkdash.render_tables(receipt)
        self.assertIn("streams did not produce exactly 400 tokens", text)
        self.assertNotIn("1234.5 tok/s", text)
        self.assertIn("42.5 tok/s", text)
        self.assertIn("No successful samples", text)

    def test_native_provenance_preserves_speculation_and_context(self):
        from benchlib.report import provenance_line
        text = provenance_line({
            "engine_json": {"name": "mlx-serve", "revision": "26.9.6"},
            "settings_json": {"args": {"mtp": True, "mtp-depth": 3, "ctx-size": 262144}}})
        self.assertIn("mlx-serve 26.9.6", text)
        self.assertIn("262144-token", text)
        self.assertIn('"mtp": true', text)
        self.assertIn('"mtp_depth": 3', text)

    def test_omlx_provenance_names_adaptive_mtp(self):
        from benchlib.report import provenance_line
        text = provenance_line({
            "engine_json": {"name": "omlx"},
            "settings_json": {"spec": {"method": "mtp", "depth": "adaptive"}}})
        self.assertIn("engine `omlx`", text)
        self.assertIn("speculative decoding: mtp (adaptive depth)", text)
        text = provenance_line({
            "engine_json": {"name": "omlx"},
            "settings_json": {"server": {"version": "0.8.5"},
                              "spec": {"method": "mtp", "depth": "adaptive"}}})
        self.assertIn("engine `omlx 0.8.5`", text)
        text = provenance_line({"settings_json": {"spec": {
            "method": "mtp", "depth": "adaptive", "max_depth": 4}}})
        self.assertIn("speculative decoding: mtp (adaptive depth up to 4)", text)


if __name__ == "__main__":
    unittest.main()
