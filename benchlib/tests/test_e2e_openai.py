"""End to end: ``benchlib run --target openai`` against a fake vLLM server over HTTP.

The fake serves ``/v1/models``, ``/version``, Prometheus ``/metrics`` (counters
advanced per request), and ``/v1/chat/completions`` both streaming (sparkdash)
and non-streaming with a block-aligned prefix cache keyed on ``cache_salt``, so
the real CLI, the openai adapter, the workloads and the record store all run.
"""
from __future__ import annotations

import io
import json
import os
import re
import threading
import time
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from benchlib import cli
from benchlib.corpus import seed
from benchlib.corpus import vision as vision_corpus
from benchlib.corpus.vision import CASES as VISION_CASES

BLOCK = 16


def _text_of(messages) -> str:
    parts = []
    for m in messages:
        content = m.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            parts += [p.get("text", "") for p in content if isinstance(p, dict)]
    return "\n".join(parts)


_VISION = {next(p["text"] for p in c["content"] if "text" in p): c for c in VISION_CASES}


def _answer(messages) -> str | None:
    """Correct answers for the probes that check content: vision cases and
    the planted needle; everything else gets filler tokens."""
    text = _text_of(messages)
    for question, case in _VISION.items():
        if question in text:
            return "Answer: " + ", ".join(e[0] if isinstance(e, list) else e
                                          for e in case["expect"])
    needle = re.search(r"NEEDLE-[0-9a-f]{16}", text)
    if needle and "access code" in text:
        return needle.group(0)
    return None


class FakeVllm(BaseHTTPRequestHandler):
    lock = threading.Lock()
    counters: dict = {}
    cache: dict = {}        # (salt, block-prefix text) -> True
    requests: list = []
    auth: list = []
    request_metrics = False     # vLLM --enable-per-request-metrics
    token_s = 0.0               # streaming pace per token

    @classmethod
    def reset(cls):
        cls.counters = {k: 0.0 for k in (
            "request_decode_time_seconds_count", "request_decode_time_seconds_sum",
            "time_to_first_token_seconds_count", "time_to_first_token_seconds_sum",
            "request_queue_time_seconds_sum", "request_prefill_time_seconds_sum",
            "e2e_request_latency_seconds_sum", "request_generation_tokens_sum",
            "request_prompt_tokens_sum", "request_prefill_kv_computed_tokens_sum")}
        cls.cache = {}
        cls.requests = []
        cls.auth = []
        cls.request_metrics = False
        cls.token_s = 0.0

    def log_message(self, *a):
        pass

    def _json(self, obj, status=200):
        data = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/v1/models":
            return self._json({"object": "list", "data": [{"id": "fake-model"}]})
        if self.path == "/version":
            return self._json({"version": "0.0.0-fake"})
        if self.path == "/metrics":
            with self.lock:
                lines = [f'vllm:cache_config_info{{block_size="{BLOCK}"}} 1.0']
                lines += [f"vllm:{k} {v}" for k, v in self.counters.items()]
            data = ("\n".join(lines) + "\n").encode()
            self.send_response(200)
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        self._json({"error": "not found"}, 404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        FakeVllm.requests.append(body)
        FakeVllm.auth.append(self.headers.get("authorization"))
        text = json.dumps(body["messages"], sort_keys=True)
        ptoks = max(1, len(text) // 4)
        forced = body.get("ignore_eos") or body.get("min_tokens")
        out = int(body.get("max_tokens") or 8) if forced else min(int(body.get("max_tokens") or 8), 8)
        answer = _answer(body["messages"])
        salt = body.get("cache_salt", "")
        with self.lock:
            cached = 0
            for end in range(BLOCK, ptoks + 1, BLOCK):
                if (salt, text[:end * 4]) in self.cache:
                    cached = end
            for end in range(BLOCK, ptoks + 1, BLOCK):
                self.cache[(salt, text[:end * 4])] = True
        usage = {"prompt_tokens": ptoks, "completion_tokens": out,
                 "prompt_tokens_details": {"cached_tokens": cached}}
        if body.get("stream"):
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.end_headers()
            time.sleep(0.001 + 0.000002 * (ptoks - cached))
            try:
                for _ in range(out):
                    self.wfile.write(b'data: {"choices":[{"delta":{"content":"x"}}]}\n\n')
                    self.wfile.flush()
                    time.sleep(self.token_s)
            except (BrokenPipeError, ConnectionResetError):
                return
            self.wfile.write(f"data: {json.dumps({'choices': [], 'usage': usage})}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
        else:
            payload = {"choices": [{"message": {"role": "assistant",
                                                "content": answer or "x " * out},
                                    "finish_reason": "stop"}],
                       "usage": usage}
            if self.request_metrics:
                payload["metrics"] = {"queue_time_ms": 1.0,
                                      "time_to_first_token_ms": 0.1 * (ptoks - cached) + 1,
                                      "generation_time_ms": 2.0 * out}
            self._json(payload)
        with self.lock:
            c = self.counters
            prefill = 0.0001 * (ptoks - cached) + 0.001
            for k, v in (("request_decode_time_seconds_count", 1),
                         ("time_to_first_token_seconds_count", 1),
                         ("request_decode_time_seconds_sum", 0.002 * out),
                         ("time_to_first_token_seconds_sum", prefill),
                         ("request_prefill_time_seconds_sum", prefill),
                         ("e2e_request_latency_seconds_sum", prefill + 0.002 * out),
                         ("request_generation_tokens_sum", out),
                         ("request_prompt_tokens_sum", ptoks),
                         ("request_prefill_kv_computed_tokens_sum", ptoks - cached)):
                c[k] += v


class TestOpenAITargetEndToEnd(unittest.TestCase):
    def setUp(self):
        FakeVllm.reset()
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeVllm)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.addCleanup(self.srv.server_close)
        self.addCleanup(self.srv.shutdown)
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"
        td = TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.tmp = Path(td.name)
        env = mock.patch.dict(os.environ, {"BENCHLIB_RUNTIME": str(self.tmp),
                                           "BENCHLIB_HOST_ID": "e2e-host"})
        env.start()
        self.addCleanup(env.stop)
        (self.tmp / "hosts.json").write_text(json.dumps(
            {"e2e-host": {"platform": "linux", "gpu": "1x Fake GPU", "memory_gb": 64,
                          "os_build": "Linux test"}}))
        self.settings = self.tmp / "server.json"
        self.settings.write_text(json.dumps({
            "command": "vllm serve fake-model --max-model-len 32768 --max-num-seqs 8",
            "image": "vllm/vllm-openai@sha256:" + "0" * 64, "gpus": "1x Fake GPU",
            "model_sha256": "1" * 64}))
        self.db = str(self.tmp / "benchlib.sqlite")

    def _run(self, *args):
        out = io.StringIO()
        with redirect_stdout(out):
            code = cli.run(["--target", "openai", "--url", self.url,
                            "--contention", "attested", "--db", self.db,
                            "--out-dir", str(self.tmp / "runs"), *args])
        text, docs, dec, i = out.getvalue(), [], json.JSONDecoder(), 0
        while (i := text.find("{", i)) >= 0:
            doc, end = dec.raw_decode(text, i)
            docs.append(doc)
            i = end
        return code, next(d for d in reversed(docs) if "verdict" in d)

    def test_public_v1_quick_start(self):
        with mock.patch.dict(os.environ, {"BENCHLIB_API_KEY": "sk-e2e-secret-0123456789"}):
            code, verdict = self._run("--class", "sparkdash", "--sizes", "1024",
                                      "--decode-types", "prose", "--concurrency", "1,2",
                                      "--server-settings", str(self.settings))
        self.assertEqual((code, verdict["verdict"]), (0, "valid"), verdict)
        self.assertEqual(set(FakeVllm.auth), {"Bearer sk-e2e-secret-0123456789"})
        receipt = json.loads(Path(verdict["receipt"]).read_text())
        self.assertEqual([r["concurrency"] for r in receipt["tables"]["decode"]["prose"]],
                         [1, 2])
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(cli.main(["report", "--last", "--db", self.db]), 0)
        text = out.getvalue()
        self.assertIn("prose", text)
        self.assertIn("vllm/vllm-openai@sha256:", text)
        self.assertIn("(1x Fake GPU)", text)
        self.assertIn("max sequences 8", text)
        self.assertNotIn("?", text.split("Measured with", 1)[1].split("\n", 1)[0])
        self.assertNotIn("sk-e2e-secret", Path(self.db).read_bytes().decode("latin-1"))
        out = io.StringIO()
        with redirect_stdout(out):
            code = cli.main(["doctor", "--last", "--db", self.db])
        self.assertEqual(code, 0, out.getvalue())

    def test_concurrent_run_refused_before_it_starts(self):
        err = io.StringIO()
        with mock.patch("sys.stderr", err), self.assertRaises(SystemExit):
            self._run("--class", "concurrency", "--contexts", "4k")
        self.assertIn("--enable-per-request-metrics", err.getvalue())
        self.assertFalse(Path(self.db).exists())      # refused before the store opens

    def test_ladder_cold_and_warm_with_server_timing(self):
        seed.build_seed_corpus(runtime_dir=self.tmp, store_path=self.db)
        code, verdict = self._run("--class", "ladder", "--contexts", "4k",
                                  "--reps", "1", "--purpose", "exploratory")
        self.assertEqual((code, verdict["verdict"]), (0, "valid"), verdict)
        from benchlib.core.store import open_store
        store = open_store(self.db)
        try:
            samples = store.query_samples(verdict["run_id"])
        finally:
            store.close()
        self.assertTrue(samples)
        self.assertEqual({s["timing_source"] for s in samples}, {"vllm-metrics"})
        salts = {r.get("cache_salt") for r in FakeVllm.requests}
        self.assertNotIn(None, salts)
        self.assertGreater(len(salts), 1)      # cold cells rotate the salt


    # -- broader workload coverage through the real CLI ----------------------

    def _cli(self, fn, *argv):
        out = io.StringIO()
        with redirect_stdout(out):
            code = fn(list(argv) + ["--db", self.db])
        return code, out.getvalue()

    def test_ladder_pair_compare_report_doctor(self):
        seed.build_seed_corpus(runtime_dir=self.tmp, store_path=self.db)
        common = ("--class", "ladder", "--contexts", "4k",
                  "--prompt-namespace", "e2e-pair", "--server-settings", str(self.settings))
        code_a, a = self._run(*common, "--purpose", "baseline")
        FakeVllm.cache = {}                      # "restart" the server between arms
        code_b, b = self._run(*common, "--purpose", "candidate")
        self.assertEqual((code_a, code_b), (0, 0), (a, b))
        code, text = self._cli(cli.compare, a["run_id"], b["run_id"], "--gate")
        self.assertEqual(code, 0, text)
        doc = json.loads(text)
        self.assertGreaterEqual(doc["paired_cells"], 1)
        self.assertIn("decision", doc)
        code, text = self._cli(cli.main, "report", b["run_id"], "--baseline", a["run_id"])
        self.assertEqual(code, 0, text)
        self.assertIn("4k", text)
        code, text = self._cli(cli.main, "doctor", "--run-id", b["run_id"])
        self.assertEqual(code, 0, text)

    def test_concurrency_with_request_metrics(self):
        seed.build_seed_corpus(runtime_dir=self.tmp, store_path=self.db)
        FakeVllm.request_metrics = True
        code, verdict = self._run("--class", "concurrency", "--contexts", "4k",
                                  "--concurrency", "1,2", "--reps", "1",
                                  "--purpose", "exploratory", "--timing-mode", "vllm-request")
        self.assertEqual(code, 0, verdict)
        code, text = self._cli(cli.query, "--preset", "samples", "--run-id", verdict["run_id"])
        self.assertEqual(code, 0)
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
        self.assertTrue(rows)
        self.assertEqual({r["timing_source"] for r in rows}, {"vllm-request"})

    def test_mixed(self):
        seed.build_seed_corpus(runtime_dir=self.tmp, store_path=self.db)
        FakeVllm.token_s = 0.002                 # streams outlast the arrival window
        with mock.patch("benchlib.workloads.mixed.STEADY_WINDOW_S", 0.2):
            code, verdict = self._run("--class", "mixed", "--contexts", "4k",
                                      "--concurrency", "2", "--reps", "1",
                                      "--background-tokens", "1200",
                                      "--purpose", "exploratory")
        self.assertEqual((code, verdict["verdict"]), (0, "valid"), verdict)
        receipt = json.loads(Path(verdict["receipt"]).read_text())
        self.assertIn("summary", receipt)

    def test_vision(self):
        vision_corpus.build(runtime_dir=self.tmp)
        code, verdict = self._run("--class", "vision")
        self.assertEqual((code, verdict["verdict"]), (0, "valid"), verdict)

    def test_quality_gate_needle(self):
        seed.build_seed_corpus(runtime_dir=self.tmp, store_path=self.db)
        code, verdict = self._run("--class", "quality-gate", "--contexts", "4k",
                                  "--thinking-policy", "instruct")
        self.assertEqual((code, verdict["verdict"]), (0, "valid"), verdict)

    def test_query_presets_and_sql(self):
        code, verdict = self._run("--class", "sparkdash", "--sizes", "1024",
                                  "--decode-types", "prose", "--concurrency", "1",
                                  "--server-settings", str(self.settings))
        self.assertEqual(code, 0)
        rid = verdict["run_id"]
        for preset in ("runs", "cells", "samples", "settings"):
            code, text = self._cli(cli.query, "--preset", preset, "--run-id", rid)
            self.assertEqual(code, 0, preset)
            self.assertTrue(text.strip(), preset)
            [json.loads(line) for line in text.splitlines() if line.strip()]
        code, text = self._cli(cli.query, "--sql", "SELECT run_id FROM runs")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(text.splitlines()[0])["run_id"], rid)
        with self.assertRaises(SystemExit):
            self._cli(cli.query, "--sql", "DELETE FROM runs")

if __name__ == "__main__":
    unittest.main()
