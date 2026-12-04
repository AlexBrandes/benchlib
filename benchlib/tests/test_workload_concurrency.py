"""Offline unit tests for benchlib.workloads.concurrency (FakeTarget)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from benchlib.core import fixtures as fixtures_mod
from benchlib.core import store as store_mod
from benchlib.core import timing
from benchlib.core.model import Fixture, Sample
from benchlib.workloads import concurrency


BASE_MS = 1_760_000_000_000.0


class FakeConcurrencyTarget:
    """Deterministic in-process target: cold cache (cached==0 unless
    configured dirty), fixed per-stream windows on a shared epoch base."""

    name = "fake"
    host_id = "test"
    model_id = "fake-model"

    def __init__(self, cached_tokens=0):
        self.cached_tokens = cached_tokens
        self.sent = []
        self.clears = 0

    def send(self, cell, sample_plan):
        self.sent.append(dict(cell))
        prompt = cell["prompt"]
        ptoks = fixtures_mod.estimate_tokens(prompt)
        idx = int(cell.get("stream_index") or 0)
        return Sample(
            status="ok", timing_source="fake",
            prompt_tokens=ptoks, completion_tokens=100,
            cached_tokens=self.cached_tokens,
            ttft_ms=120.0, prefill_ms=100.0, decode_ms=200.0,
            total_ms=800.0,
            engagement_json={"armed": True},
            client_json={"window_start_ms": BASE_MS + idx * 50.0,
                         "window_end_ms": BASE_MS + idx * 50.0 + 800.0})

    def clear_cache(self):
        self.clears += 1
        return {"cleared": True}

    def engagement_receipt(self, cell):
        return {"armed": True}

    def contention_receipt(self):
        return {"peer_processes": 0, "quiet": True}

    def close(self):
        pass


class FakeSaturationTarget:
    """Lane-aware fake: lane 1 streams run fast (aggregate 125 t/s on the
    probe cell), lane 2 streams run slow AND flat (union wall grows with
    tokens), so lane 2's probe declares saturation vs lane 1's full view.
    Windows: lane C stream idx -> [BASE + idx*50, +wall]; wall 800 lane 1,
    1800 lane 2; decode_ms 200 lane 1, 900 lane 2."""

    name = "fake"
    host_id = "test"
    model_id = "fake-model"

    def __init__(self):
        self.sent = []
        self.clears = 0

    def send(self, cell, sample_plan):
        self.sent.append(dict(cell))
        ptoks = fixtures_mod.estimate_tokens(cell["prompt"])
        lanes = int(cell["concurrency"])
        idx = int(cell.get("stream_index") or 0)
        wall, decode = (800.0, 200.0) if lanes == 1 else (1800.0, 900.0)
        return Sample(
            status="ok", timing_source="fake",
            prompt_tokens=ptoks, completion_tokens=100,
            cached_tokens=0,
            ttft_ms=120.0, prefill_ms=100.0, decode_ms=decode,
            total_ms=wall,
            engagement_json={"armed": True},
            client_json={"window_start_ms": BASE_MS + idx * 50.0,
                         "window_end_ms": BASE_MS + idx * 50.0 + wall})

    def clear_cache(self):
        self.clears += 1
        return {"cleared": True}

    def engagement_receipt(self, cell):
        return {"armed": True}

    def contention_receipt(self):
        return {"peer_processes": 0, "quiet": True}

    def close(self):
        pass


def make_store(tmp):
    st = store_mod.open_store(Path(tmp) / "bench.sqlite")
    text = ("Alpha section of real prose about gateway serving caches.\n\n"
            "Beta section of real prose about gateway serving caches.\n\n"
            "Gamma section of real prose about gateway serving caches.\n")
    src = Path(tmp) / "fx.txt"
    src.write_text(text, encoding="utf-8")
    st.write_fixtures([Fixture(
        corpus_id="default", fixture_id="docqa-512",
        sha256=fixtures_mod.content_hash(text), token_count=512,
        tokenizer_class="default", source_path=str(src),
        source_sha256=fixtures_mod.content_hash(text), tier="docqa",
        bucket_json={"tokens": 512})])
    return st


def opts(**kw):
    base = dict(model_id="fake-model", purpose="resource", reps=4,
                arms=["base"], contexts=["512"], concurrency=[1, 2],
                tier="docqa", output_target=64)
    base.update(kw)
    return concurrency.Options(**base)


class ConcurrencyGridTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.store = make_store(self.tmp)

    def test_grid_covers_ladder_and_valid_verdict(self):
        target = FakeConcurrencyTarget()
        run = concurrency.run(concurrency.WORKLOAD, target,
                                 self.store, opts())
        self.assertEqual(run.verdict, "valid")
        self.assertEqual(run.workload.workload_class, "concurrency")
        cells = self.store.query_cells(run.run_id)
        # v3: no warmup cells; staged escalation completes both lanes
        # (2 lanes x 1 arm x 4 reps) because the fake gains at lane 2
        self.assertFalse(any(c["is_warmup"] for c in cells))
        self.assertEqual(len(cells), 8)
        for c in cells:
            lane = int(c["cell_id"].split(".")[0][1:])
            self.assertEqual(c["concurrency"], lane)
            self.assertEqual(c["cache_state"], "cold")
        # every dispatched cell was cache-cleared before dispatch
        dispatched = [c for c in cells if c["verdict"] != "not-run"]
        self.assertEqual(target.clears, len(dispatched))

    def test_aggregate_vs_per_stream(self):
        target = FakeConcurrencyTarget()
        run = concurrency.run(concurrency.WORKLOAD, target,
                                 self.store, opts())
        cells = {c["cell_id"]: c for c in self.store.query_cells(run.run_id)
                 if not c["is_warmup"]}
        two = [c for c in cells.values() if c["concurrency"] == 2]
        self.assertTrue(two)
        for c in two:
            agg = c["cell_json"]["aggregate"]
            self.assertEqual(agg["streams"], 2)
            self.assertEqual(agg["output_tokens_total"], 200)
            # union of [0,800] and [50,850] windows = 850 ms
            self.assertAlmostEqual(agg["union_wall_ms"], 850.0)
            self.assertAlmostEqual(
                agg["aggregate_output_tps"],
                timing.aggregate_output_tps(200, 850.0))
            self.assertEqual(agg["per_stream_decode_tps"], [500.0, 500.0])

    def test_memory_priced_skip_before_dispatch(self):
        target = FakeConcurrencyTarget()
        run = concurrency.run(
            concurrency.WORKLOAD, target, self.store,
            opts(memory_budget_gb=0.4, memory_free_gb=2.0,
                 gb_per_stream_1k_tokens=1.0))
        # every probe cell priced > effective budget -> lane 1 cannot run
        # -> declared stop; rest + higher lanes recorded not-run with
        # escalation receipts (never silently dropped)
        self.assertEqual(run.verdict, "not-run")
        self.assertEqual(target.sent, [])
        cells = self.store.query_cells(run.run_id)
        self.assertTrue(cells)
        for c in cells:
            self.assertEqual(c["verdict"], "not-run")
        probes = [c for c in cells
                  if "memory" in c["cell_json"]["receipts"]]
        self.assertTrue(probes)
        for c in probes:
            self.assertTrue(c["cell_json"]["receipts"]["memory"]["skip"])
        stopped = [c for c in cells
                   if "escalation" in c["cell_json"]["receipts"]]
        self.assertTrue(stopped)
        self.assertIn("memory-priced-grid-exhausted",
                      stopped[0]["cell_json"]["receipts"]["escalation"]["rule"])
        self.assertEqual(target.clears, 0)

    def test_unpriced_cell_fails_closed_to_skip(self):
        target = FakeConcurrencyTarget()
        run = concurrency.run(
            concurrency.WORKLOAD, target, self.store,
            opts(memory_budget_gb=64.0, memory_free_gb=128.0))
        self.assertEqual(run.verdict, "not-run")
        c = self.store.query_cells(run.run_id)[0]
        self.assertIn("unpriced",
                      c["cell_json"]["receipts"]["memory"]["reason"])

    def test_generous_budget_dispatches(self):
        target = FakeConcurrencyTarget()
        run = concurrency.run(
            concurrency.WORKLOAD, target, self.store,
            opts(memory_budget_gb=64.0, memory_free_gb=128.0,
                 gb_per_stream_1k_tokens=1.0))
        self.assertEqual(run.verdict, "valid")
        c = [c for c in self.store.query_cells(run.run_id)
             if not c["is_warmup"]][0]
        self.assertFalse(c["cell_json"]["memory_pricing"]["skip"])

    def test_dirty_cache_invalidates_cell(self):
        target = FakeConcurrencyTarget(cached_tokens=10)
        run = concurrency.run(concurrency.WORKLOAD, target,
                                 self.store, opts())
        self.assertEqual(run.verdict, "invalid")
        c = [c for c in self.store.query_cells(run.run_id)
             if not c["is_warmup"]][0]
        self.assertIn("cache_boundary", c["invalid_reason"])

    def test_saturation_stops_escalation(self):
        """Declared stop enforced: lane 2's probe (1 rep, no warmup) gains
        <5% aggregate with ≥10% tail worsening vs lane 1's full view, so
        lane 2's remaining reps and any higher lanes are recorded not-run
        with escalation receipts, and the receipt reports stopping level +
        greatest passing level with raw evidence."""
        target = FakeSaturationTarget()
        run = concurrency.run(concurrency.WORKLOAD, target,
                                 self.store,
                                 opts(out_dir=str(self.tmp / "out")))
        self.assertEqual(run.verdict, "valid")
        self.assertIn("escalation-stopped:512@c2:saturation", run.notes)
        cells = {c["cell_id"]: c for c in self.store.query_cells(run.run_id)}
        # lane 1 fully completed (probe + reps 2-4), lane 2 probe only
        lane1 = [c for cid, c in cells.items() if cid.startswith("c1.")]
        lane2 = [c for cid, c in cells.items() if cid.startswith("c2.")]
        self.assertEqual(sum(1 for c in lane1
                             if c["verdict"] != "not-run"), 4)
        self.assertEqual(sum(1 for c in lane2
                             if c["verdict"] != "not-run"), 1)
        self.assertEqual(sum(1 for c in lane2
                             if c["verdict"] == "not-run"), 3)
        for c in lane2:
            if c["verdict"] == "not-run":
                ev = c["cell_json"]["receipts"]["escalation"]
                self.assertEqual(ev["rule"], "saturation")
                self.assertEqual(ev["stopping_level"], 2)
                self.assertEqual(ev["greatest_passing_level"], 1)
                self.assertLess(ev["evidence"]["aggregate_gain_pct"], 5.0)
                self.assertGreaterEqual(
                    ev["evidence"]["tail_worse_pct"], 10.0)
        # probe lanes dispatched no warmup cells anywhere
        self.assertFalse(any(c["is_warmup"] for c in cells.values()))
        self.assertEqual(target.clears, 5)   # 5 dispatched cells
        receipt = json.loads(Path(run.receipt_path).read_text())
        esc = receipt["escalation"]["512"]
        self.assertEqual(esc["rule"], "saturation")
        self.assertEqual(esc["stopping_level"], 2)
        self.assertEqual(esc["greatest_passing_level"], 1)


if __name__ == "__main__":
    unittest.main()
