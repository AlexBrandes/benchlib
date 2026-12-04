"""mixed against a local fake SSE server whose decode stalls while a long
prompt prefills."""
from __future__ import annotations

import json
import os
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

STATE = {"prefill_until": 0.0}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        STATE.setdefault("bodies", []).append(body)
        long_prompt = len(body["messages"][0]["content"]) > 2000
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.end_headers()
        def emit(obj):
            self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode())
            self.wfile.flush()
        if long_prompt:
            STATE["prefill_until"] = time.monotonic() + 0.3
            time.sleep(0.3)
            n = 3
        else:
            n = 60
        for _ in range(n):
            # decode stalls while a long prompt prefills
            time.sleep(0.01 if time.monotonic() > STATE["prefill_until"] else 0.1)
            emit({"choices": [{"delta": {"content": "x"}}]})
        emit({"choices": [], "usage": {"prompt_tokens": 9000 if long_prompt else 20,
                                       "prompt_tokens_details": {"cached_tokens": 0}}})
        self.wfile.write(b"data: [DONE]\n\n")


class TestMixedV1(unittest.TestCase):

    def test_window_metrics(self):
        srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        from benchlib.core.store import open_store
        from benchlib.cli import _args_ns
        from benchlib.tests.fakes import build_docqa_corpus as _build_docqa_corpus
        from benchlib.workloads import mixed
        with TemporaryDirectory() as td, mock.patch.dict(
                os.environ, {"BENCHLIB_RUNTIME": td}):
            _build_docqa_corpus(Path(td))
            class T:
                name = "fake"; model = "m"; host_id = "h"
                url = f"http://127.0.0.1:{srv.server_address[1]}"
            store = open_store(Path(td) / "b.sqlite")
            ns = _args_ns({"out_dir": str(Path(td) / "runs"), "purpose": "screen",
                           "contexts": ["2k"], "concurrency": [2], "reps": 1,
                           "model": "m"})
            with mock.patch.object(mixed, "WARM_CHUNKS", 5):
                run = mixed.run(mixed.WORKLOAD, T(), store, ns)
            self.assertEqual(run.verdict, "valid")
            s = json.loads(Path(run.receipt_path).read_text())["summary"]["2k/n2"]
            self.assertGreater(s["arrival_ttft_ms"], 250)
            self.assertGreater(s["bg_window_max_gap_ms"], 60)
            self.assertLess(s["bg_steady_gap_ms"], 40)
            store.close()

    def test_reference_cell_and_slo_table(self):
        srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        from benchlib.core.store import open_store
        from benchlib.cli import _args_ns
        from benchlib.core.compare import compare_runs as _compare
        from benchlib.tests.fakes import build_docqa_corpus as _build_docqa_corpus
        from benchlib.workloads import mixed
        with TemporaryDirectory() as td, mock.patch.dict(
                os.environ, {"BENCHLIB_RUNTIME": td}):
            _build_docqa_corpus(Path(td))
            class T:
                name = "fake"; model = "m"; host_id = "h"
                url = f"http://127.0.0.1:{srv.server_address[1]}"
            store = open_store(Path(td) / "b.sqlite")
            runs = []
            for i in range(2):
                # mixed's own minimum is 3, and a 1-rep lane is only
                # plannable as a declared screen: the SLO table does not
                # depend on reps, so this stays a thin screen lane.
                ns = _args_ns({"out_dir": str(Path(td) / f"runs{i}"),
                               "purpose": "screen", "contexts": ["2k"],
                               "concurrency": [0, 2], "reps": 1, "model": "m"})
                with mock.patch.object(mixed, "WARM_CHUNKS", 5):
                    runs.append(mixed.run(mixed.WORKLOAD, T(), store, ns))
            rec = json.loads(Path(runs[0].receipt_path).read_text())
            self.assertIn("2k/n0", rec["summary"])
            # honest pre-registration: thin lane recorded as a screen
            self.assertEqual(rec["reps_policy"]["purpose"], "screen")
            self.assertEqual(rec["reps_policy"]["class_min_reps_per_arm"], 3)
            self.assertFalse(rec["reps_policy"]["promotable"])
            self.assertFalse(rec["reps_policy"]["reaches_class_minimum"])
            slo = rec["slo"]["2k/n2"]
            self.assertNotIn("2k/n0", rec["slo"])
            self.assertIsNotNone(slo["ttft_ratio"])
            out = _compare(store, runs[0].run_id, runs[1].run_id, gate=True)
            self.assertEqual(out["workload"], "mixed")
            # the comparison records what it has: two screen runs, one paired
            # rep per group against a class minimum of 3
            self.assertEqual(out["reps"]["screen_runs"],
                             sorted([runs[0].run_id, runs[1].run_id]))
            self.assertFalse(out["reps"]["inferential"])
            self.assertNotEqual(out["decision"], "promote")
            # and even when the SLO table would say promote, a screen pair
            # only ranks: no promotion without a paired confirm run
            with mock.patch.object(
                    mixed, "slo_compare",
                    return_value={"decision": "promote", "new_violations": [],
                                  "met": ["2k/n2"], "violations": []}):
                rank = _compare(store, runs[0].run_id, runs[1].run_id,
                                gate=True)
            self.assertEqual(rank["decision"], "screen-only (rank)")
            self.assertEqual(rank["screen_runs"],
                             sorted([runs[0].run_id, runs[1].run_id]))
            store.close()

    def test_slo_compare(self):
        from benchlib.workloads.mixed import slo_table, slo_compare
        base = slo_table({
            "16k/n0": {"arrival_ttft_ms": 2200},
            "16k/n1": {"arrival_ttft_ms": 2400, "bg_window_p95_gap_ms": 440},
            "16k/n4": {"arrival_ttft_ms": 20700, "bg_window_p95_gap_ms": 43}})
        self.assertEqual(base["16k/n1"]["violations"], ["stall"])
        self.assertEqual(base["16k/n4"]["violations"], ["starvation"])
        good = slo_table({
            "16k/n0": {"arrival_ttft_ms": 2200},
            "16k/n1": {"arrival_ttft_ms": 3100, "bg_window_p95_gap_ms": 242},
            "16k/n4": {"arrival_ttft_ms": 3200, "bg_window_p95_gap_ms": 267}})
        self.assertEqual(slo_compare(base, good)["decision"], "promote")
        # stalls fixed but starvation where the baseline had none: reject
        worse = slo_table({
            "16k/n0": {"arrival_ttft_ms": 2200},
            "16k/n1": {"arrival_ttft_ms": 5000, "bg_window_p95_gap_ms": 242},
            "16k/n4": {"arrival_ttft_ms": 3200, "bg_window_p95_gap_ms": 267}})
        v = slo_compare(base, worse)
        self.assertEqual(v["decision"], "reject")
        self.assertEqual(v["new_violations"], ["16k/n1:starvation"])
        self.assertEqual(slo_compare(base, base)["decision"], "hold")
        # a starved baseline cell's small stall is not "met": fixing the
        # starvation with a stall over the limit is not a new violation
        fixed = slo_table({
            "16k/n0": {"arrival_ttft_ms": 2200},
            "16k/n1": {"arrival_ttft_ms": 3100, "bg_window_p95_gap_ms": 242},
            "16k/n4": {"arrival_ttft_ms": 3200, "bg_window_p95_gap_ms": 450}})
        v = slo_compare(base, fixed)
        self.assertEqual((v["decision"], v["new_violations"]), ("promote", []))

    def test_relative_acceptance_only_compares_a_model_with_itself(self):
        """Card-4 swap (2026-11-21): Qwen3.8-27B (DFlash2, 7 drafts verified,
        ~2.5-3.2 tokens/step) -> Inkling 2 Mini (DSpark, 4 verified, ~1.8).
        Tokens per step of two different models is no regression signal; the
        candidate's own N-vs-1 collapse check and absolute SLOs still gate."""
        from benchlib.workloads.mixed import slo_table, slo_compare
        def table(tps, width, acc_n1, acc_n3, stall):
            return slo_table({
                "16k/n0": {"arrival_ttft_ms": 2000},
                "16k/n1": {"arrival_ttft_ms": 2400, "bg_window_p95_gap_ms": stall,
                           "bg_acceptance_rate": acc_n1, "bg_acceptance_drafts": 500,
                           "bg_tokens_per_step": tps, "bg_draft_width": width},
                "16k/n3": {"arrival_ttft_ms": 2600, "bg_window_p95_gap_ms": stall,
                           "bg_acceptance_rate": acc_n3, "bg_acceptance_drafts": 500,
                           "bg_tokens_per_step": tps, "bg_draft_width": width}})
        qwen = table(2.9, 7.0, 0.30, 0.29, 500)      # stalls in both cells
        inkling = table(1.8, 4.0, 0.20, 0.21, 300)   # no stalls, no collapse
        same = slo_compare(qwen, inkling)
        self.assertEqual(same["decision"], "reject")  # same model: a real regression
        self.assertTrue(same["acceptance_compared"])
        cross = slo_compare(qwen, inkling, same_model=False,
                            models=("qwen3.8-27b", "inkling-2-mini"))
        self.assertFalse(cross["acceptance_compared"])
        self.assertEqual(cross["decision"], "promote")
        self.assertIn("relative acceptance not compared", cross["reason"])
        # a collapse inside the candidate's own run still fails across models
        collapsed = table(1.8, 4.0, 0.20, 0.05, 300)
        v = slo_compare(qwen, collapsed, same_model=False)
        self.assertIn("16k/n3:acceptance", v["absolute_violations"])
        self.assertEqual(v["decision"], "reject")

    def test_summary_and_gate_use_valid_cells_only(self):
        from benchlib.workloads.mixed import slo_table, summarize
        bg = lambda gap: [{"window_p95_gap_ms": gap, "window_max_gap_ms": gap,
                           "steps_in_window": 4, "steady_gap_ms": 90}]
        cell = lambda ttft, gap: {"arrival_ttft_ms": ttft, "window_s": 1.0,
                                  "background": bg(gap)}
        summary = summarize([("16k", 0, cell(2200, None)),
                             ("16k", 1, cell(2400, 300))])
        # a group with no valid cell has no entry, rather than a None that
        # slo_table would score as both violations
        self.assertEqual(sorted(summary), ["16k/n0", "16k/n1"])
        self.assertEqual(slo_table(summary)["16k/n1"]["violations"], [])
        # no valid N = 0 reference: the bucket is unmeasured, not starved
        self.assertEqual(slo_table({"16k/n1": summary["16k/n1"]}), {})

    def test_a_starved_stream_is_its_own_violation(self):
        # GLM-5.3 2026-11-12: at N = 2 one stream got no step through the
        # whole 17.7 s arrival while the other kept a 0.7 s cadence; the
        # pooled median (9 s) hid that one stream was stopped outright.
        from benchlib.workloads.mixed import slo_table, slo_compare, summarize
        def cell(ttft_s, streams):
            return {"arrival_ttft_ms": ttft_s * 1000, "window_s": ttft_s,
                    "background": [{"window_p95_gap_ms": g, "window_max_gap_ms": g,
                                    "steps_in_window": k, "steady_gap_ms": 50,
                                    "error": None} for g, k in streams]}
        ref = ("16k", 0, cell(8.2, []))
        prod = summarize([ref, ("16k", 2, cell(17.7, [(700, 25), (17700, 0)]))])
        self.assertEqual(prod["16k/n2"]["bg_starved_streams"], 1)
        self.assertEqual(prod["16k/n2"]["bg_worst_window_p95_gap_ms"], 17700)
        base = slo_table(prod)
        self.assertEqual(base["16k/n2"]["violations"],
                         ["starvation", "stall", "stream-starved"])
        self.assertEqual(base["16k/n2"]["starved_streams"], 1)
        fixed = slo_table(summarize(
            [ref, ("16k", 2, cell(17.0, [(700, 24), (700, 24)]))]))
        self.assertEqual(fixed["16k/n2"]["violations"], ["starvation", "stall"])
        v = slo_compare(base, fixed)
        self.assertEqual(v["decision"], "promote")
        # the relative gate passes, but the remaining absolute failures are
        # named in the verdict, never silent
        self.assertEqual(v["absolute_violations"],
                         ["16k/n2:stall", "16k/n2:starvation"])
        self.assertIn("ABSOLUTE SLO FAILURES remain (2)", v["reason"])
        # a short window holds no step without anyone being starved
        short = summarize([ref, ("16k", 1, cell(0.3, [(300, 0)]))])
        self.assertEqual(short["16k/n1"]["bg_starved_streams"], 0)
        # summaries from before the field existed are not scored on it
        self.assertNotIn("stream-starved", slo_table({
            "16k/n0": {"arrival_ttft_ms": 2200},
            "16k/n1": {"arrival_ttft_ms": 2400,
                       "bg_window_p95_gap_ms": 300}})["16k/n1"]["violations"])

    def test_compare_reports_invalid_groups_as_unmeasured(self):
        srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        from benchlib.core.store import open_store
        from benchlib.cli import _args_ns
        from benchlib.core.compare import compare_runs as _compare
        from benchlib.tests.fakes import build_docqa_corpus as _build_docqa_corpus
        from benchlib.workloads import mixed
        with TemporaryDirectory() as td, mock.patch.dict(
                os.environ, {"BENCHLIB_RUNTIME": td}):
            _build_docqa_corpus(Path(td))
            class T:
                name = "fake"; model = "m"; host_id = "h"
                url = f"http://127.0.0.1:{srv.server_address[1]}"
            store = open_store(Path(td) / "b.sqlite")
            runs = []
            for i in range(2):
                ns = _args_ns({"out_dir": str(Path(td) / f"runs{i}"),
                               "purpose": "screen", "contexts": ["2k"],
                               "concurrency": [0, 1, 2], "reps": 1, "model": "m"})
                with mock.patch.object(mixed, "WARM_CHUNKS", 5):
                    runs.append(mixed.run(mixed.WORKLOAD, T(), store, ns))
            # the candidate's n2 cell turns out invalid after the fact (as a
            # background stream finishing inside the window does)
            store.conn.execute(
                "UPDATE cells SET verdict='invalid' WHERE run_id=? AND "
                "concurrency=2", [runs[1].run_id])
            store.conn.commit()
            out = _compare(store, runs[0].run_id, runs[1].run_id, gate=True)
            self.assertEqual(out["unmeasured"], {"2k/n2": [runs[1].run_id]})
            self.assertEqual(out["cells"]["2k/n2"]["candidate"], {})
            # one side's unmeasured group is not a plan mismatch
            self.assertNotIn("cells differ", out["reason"])
            store.close()


    def test_compare_gates_common_cells_when_plans_differ(self):
        # Runs recorded under different grids (the grid follows the placement's
        # admission limit) are gated on their common cells with a caveat, never
        # rejected for the plan alone (METHODOLOGY 6.2: no re-runs to pair).
        srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        from benchlib.core.store import open_store
        from benchlib.cli import _args_ns
        from benchlib.core.compare import compare_runs as _compare
        from benchlib.tests.fakes import build_docqa_corpus as _build_docqa_corpus
        from benchlib.workloads import mixed
        with TemporaryDirectory() as td, mock.patch.dict(
                os.environ, {"BENCHLIB_RUNTIME": td}):
            _build_docqa_corpus(Path(td))
            class T:
                name = "fake"; model = "m"; host_id = "h"
                url = f"http://127.0.0.1:{srv.server_address[1]}"
            store = open_store(Path(td) / "b.sqlite")
            runs = []
            for i, conc in enumerate(([0, 1, 2], [0, 1])):
                ns = _args_ns({"out_dir": str(Path(td) / f"runs{i}"),
                               "purpose": "screen", "contexts": ["2k"],
                               "concurrency": conc, "reps": 1, "model": "m"})
                with mock.patch.object(mixed, "WARM_CHUNKS", 5):
                    runs.append(mixed.run(mixed.WORKLOAD, T(), store, ns))
            out = _compare(store, runs[0].run_id, runs[1].run_id, gate=True)
            self.assertNotIn("cells differ", out["reason"])
            self.assertTrue(any("plans differ" in c for c in out["caveats"]))
            self.assertIn("2k/n2", out["caveats"][0])
            store.close()
        # a cell without a violations list (unmeasured) never crashes the gate
        self.assertEqual(mixed.slo_compare({"2k/n1": {}}, {"2k/n1": {}})["decision"], "hold")

    def test_sampling_and_steady_acceptance(self):
        srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        from benchlib.core.store import open_store
        from benchlib.cli import _args_ns
        from benchlib.tests.fakes import build_docqa_corpus as _build_docqa_corpus
        from benchlib.workloads import mixed
        counters = {"vllm:spec_decode_num_drafts_total": 0.0,
                    "vllm:spec_decode_num_draft_tokens_total": 0.0,
                    "vllm:spec_decode_num_accepted_tokens_total": 0.0,
                    "vllm:spec_decode_num_accepted_tokens_per_pos_total[0]": 0.0}
        def metrics():
            for k, step in zip(counters, (10, 30, 20, 8)):
                counters[k] += step
            return dict(counters)
        with TemporaryDirectory() as td, mock.patch.dict(
                os.environ, {"BENCHLIB_RUNTIME": td}):
            _build_docqa_corpus(Path(td))
            class T:
                name = "fake"; model = "m"; host_id = "h"
                url = f"http://127.0.0.1:{srv.server_address[1]}"
            T.metrics = staticmethod(metrics)
            store = open_store(Path(td) / "b.sqlite")
            ns = _args_ns({"out_dir": str(Path(td) / "runs"), "purpose": "screen",
                           "contexts": ["2k"], "concurrency": [0, 1, 2],
                           "reps": 1, "model": "m", "temperature": 1.0,
                           "top_p": 0.95})
            STATE["bodies"] = []
            with mock.patch.object(mixed, "WARM_CHUNKS", 5), \
                    mock.patch.object(mixed, "STEADY_WINDOW_S", 0.01):
                run = mixed.run(mixed.WORKLOAD, T(), store, ns)
            self.assertEqual(run.verdict, "valid")
            rec = json.loads(Path(run.receipt_path).read_text())
            self.assertEqual(rec["sampling"], {"temperature": 1.0, "top_p": 0.95})
            self.assertEqual(rec["acceptance_source"], "engine-metrics")
            self.assertTrue(all(b["temperature"] == 1.0 and b["top_p"] == 0.95
                                for b in STATE["bodies"]))
            self.assertTrue(all("seed" not in b for b in STATE["bodies"]))
            self.assertTrue(all("structured_outputs" not in b for b in STATE["bodies"]))
            # --structured-outputs: every request carries the permissive regex
            ns2 = _args_ns({"out_dir": str(Path(td) / "runs2"), "purpose": "screen",
                            "contexts": ["2k"], "concurrency": [0, 2], "reps": 1, "model": "m",
                            "temperature": 1.0, "top_p": 0.95, "structured_outputs": True})
            STATE["bodies"] = []
            with mock.patch.object(mixed, "WARM_CHUNKS", 5), \
                    mock.patch.object(mixed, "STEADY_WINDOW_S", 0.01):
                run2 = mixed.run(mixed.WORKLOAD, T(), store, ns2)
            rec2 = json.loads(Path(run2.receipt_path).read_text())
            self.assertEqual(rec2["sampling"]["structured_outputs"], "permissive-regex")
            self.assertTrue(STATE["bodies"] and all(
                b.get("structured_outputs") == {"regex": mixed.PERMISSIVE_REGEX} for b in STATE["bodies"]))
            n2 = rec["summary"]["2k/n2"]
            self.assertAlmostEqual(n2["bg_acceptance_rate"], 20 / 30)
            self.assertAlmostEqual(n2["bg_first_position_acceptance"], 0.8)
            self.assertIsNone(rec["summary"]["2k/n0"]["bg_acceptance_rate"])
            self.assertEqual(rec["slo"]["2k/n2"]["acceptance_ratio_to_n1"], 1.0)
            self.assertNotIn("acceptance", rec["slo"]["2k/n2"]["violations"])
            store.close()

    def test_acceptance_collapse_is_a_violation(self):
        from benchlib.workloads.mixed import slo_table
        # 2026-11-04 production shape: 33 % alone, 1 % with two streams
        t = slo_table({
            "16k/n0": {"arrival_ttft_ms": 2000},
            "16k/n1": {"arrival_ttft_ms": 2100, "bg_window_p95_gap_ms": 100,
                       "bg_acceptance_rate": 0.33, "bg_acceptance_drafts": 900},
            "16k/n2": {"arrival_ttft_ms": 2200, "bg_window_p95_gap_ms": 100,
                       "bg_acceptance_rate": 0.01, "bg_acceptance_drafts": 900},
            "16k/n4": {"arrival_ttft_ms": 2300, "bg_window_p95_gap_ms": 100,
                       "bg_acceptance_rate": 0.30, "bg_acceptance_drafts": 900}})
        self.assertEqual(t["16k/n1"]["violations"], [])
        self.assertEqual(t["16k/n2"]["violations"], ["acceptance"])
        self.assertEqual(t["16k/n4"]["violations"], [])
        zero = slo_table({
            "16k/n0": {"arrival_ttft_ms": 2000},
            "16k/n1": {"arrival_ttft_ms": 2100, "bg_window_p95_gap_ms": 100,
                       "bg_acceptance_rate": 0.0, "bg_acceptance_drafts": 900}})
        self.assertEqual(zero["16k/n1"]["violations"], ["acceptance"])
        # an engine without speculative counters is not judged on acceptance
        plain = slo_table({
            "16k/n0": {"arrival_ttft_ms": 2000},
            "16k/n2": {"arrival_ttft_ms": 2100, "bg_window_p95_gap_ms": 100}})
        self.assertEqual(plain["16k/n2"]["violations"], [])

    def test_acceptance_regression_rejects(self):
        from benchlib.workloads.mixed import slo_compare
        cell = lambda acc: {"violations": [], "acceptance_rate": acc}
        base = {"16k/n1": cell(0.70), "16k/n2": cell(0.72)}
        ok = slo_compare(base, {"16k/n1": cell(0.68), "16k/n2": cell(0.66)})
        self.assertEqual(ok["decision"], "hold")
        bad = slo_compare(base, {"16k/n1": cell(0.68), "16k/n2": cell(0.40)})
        self.assertEqual(bad["decision"], "reject")
        self.assertEqual(len(bad["acceptance_regressions"]), 1)
        gone = slo_compare(base, {"16k/n1": cell(0.68), "16k/n2": cell(None)})
        self.assertEqual(gone["decision"], "reject")

    def test_compare_refuses_mixed_sampling(self):
        from benchlib.core.compare import CompareError, _compare_mixed
        receipts = {"a": {"sampling": {"temperature": 0.0, "top_p": None}},
                    "b": {"sampling": {"temperature": 1.0, "top_p": 0.95}}}
        with TemporaryDirectory() as td:
            for k, rec in receipts.items():
                Path(td, k).write_text(json.dumps(rec))
            class Store:
                def query(self, sql, params):
                    return [{"receipt_path": str(Path(td, params[0])),
                             "purpose": "candidate"}]
            with self.assertRaises(CompareError) as ctx:
                _compare_mixed(Store(), "a", "b", gate=True)
            self.assertIn("sampling differs", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()


class TestAcceptanceAcrossDraftWidths(unittest.TestCase):
    def test_rate_floor_at_same_width_tokens_per_step_across_widths(self):
        from benchlib.workloads import mixed as M
        base = {"16k/n2": {"acceptance_rate": 0.42, "tokens_per_step": 2.68,
                           "draft_width": 4.0}}
        # DFlash2 k=7: lower per-draft rate, more tokens per step -> no regression
        cand = {"16k/n2": {"acceptance_rate": 0.33, "tokens_per_step": 3.32,
                           "draft_width": 7.0}}
        self.assertEqual(M.acceptance_regressions(base, cand), [])
        # same width: the per-draft rate floor applies
        same = {"16k/n2": {"acceptance_rate": 0.30, "tokens_per_step": 2.2,
                           "draft_width": 4.0}}
        self.assertTrue(M.acceptance_regressions(base, same))
        # different width but fewer tokens per step: a regression
        worse = {"16k/n2": {"acceptance_rate": 0.20, "tokens_per_step": 2.0,
                            "draft_width": 7.0}}
        self.assertIn("tokens/step", M.acceptance_regressions(base, worse)[0])

