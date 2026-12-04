"""Offline unit tests for benchlib.workloads.compaction (FakeTarget)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from benchlib.core import fixtures as fixtures_mod
from benchlib.core import store as store_mod
from benchlib.core.model import Fixture, Sample
from benchlib.workloads import compaction


class FakeCompactionTarget:
    """Prefix-cache model: a seeded prompt's token span counts as cached
    when the measured prompt literally starts with the seeded bytes."""

    name = "fake"
    host_id = "test"
    model_id = "fake-model"

    def __init__(self, prefix_cache=True):
        self.prefix_cache = prefix_cache
        self.seeds = {}
        self.sent = []

    def send(self, cell, sample_plan):
        self.sent.append(dict(cell))
        prompt = cell["prompt"]
        ptoks = fixtures_mod.estimate_tokens(prompt)
        if cell.get("kind") == "seed":
            self.seeds[cell["cell_id"]] = prompt
            return Sample(status="ok", timing_source="fake",
                          prompt_tokens=ptoks, cached_tokens=ptoks,
                          completion_tokens=1, ttft_ms=5.0,
                          prefill_ms=5.0, decode_ms=5.0, total_ms=15.0,
                          engagement_json={"armed": True})
        cached = 0
        seed = self.seeds.get(cell["cell_id"])
        if (self.prefix_cache and seed is not None
                and prompt.startswith(seed)):
            cached = fixtures_mod.estimate_tokens(seed)
        return Sample(status="ok", timing_source="fake",
                      prompt_tokens=ptoks, completion_tokens=16,
                      cached_tokens=cached, ttft_ms=200.0,
                      prefill_ms=500.0, decode_ms=100.0, total_ms=800.0,
                      engagement_json={"armed": True})

    def clear_cache(self):
        return {"cleared": True}

    def engagement_receipt(self, cell):
        return {"armed": True}

    def contention_receipt(self):
        return {"peer_processes": 0, "quiet": True}

    def close(self):
        pass


def make_store(tmp):
    st = store_mod.open_store(Path(tmp) / "bench.sqlite")
    para = " ".join(f"sentence {i} describes gateway prefix cache reuse"
                    for i in range(80))
    text = para + "\n\n" + para
    src = Path(tmp) / "fx.txt"
    src.write_text(text, encoding="utf-8")
    st.write_fixtures([Fixture(
        corpus_id="default", fixture_id="docqa-47000",
        sha256=fixtures_mod.content_hash(text), token_count=47000,
        tokenizer_class="default", source_path=str(src),
        source_sha256=fixtures_mod.content_hash(text), tier="docqa",
        bucket_json={"tokens": 47000})])
    return st


def opts(**kw):
    base = dict(model_id="fake-model", purpose="baseline", reps=4,
                arms=["base"], tier="docqa", output_target=32)
    base.update(kw)
    return compaction.Options(**base)


class CompactionTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.store = make_store(Path(self._tmp.name))

    def test_partial_boundary_observed(self):
        target = FakeCompactionTarget()
        run = compaction.run(compaction.WORKLOAD, target,
                                self.store, opts())
        self.assertEqual(run.verdict, "valid")
        self.assertEqual(run.workload.context_bucket, "47k")
        cells = [c for c in self.store.query_cells(run.run_id)
                 if not c["is_warmup"]]
        self.assertTrue(cells)
        for c in cells:
            self.assertEqual(c["cache_state"], "partial")
            s = self.store.query_samples(run.run_id, c["cell_id"])[0]
            self.assertGreater(s["cached_tokens"], 0)
            self.assertLess(s["cached_tokens"], s["prompt_tokens"])

    def test_seed_receipt_and_re_prefill_recorded(self):
        target = FakeCompactionTarget()
        run = compaction.run(compaction.WORKLOAD, target,
                                self.store, opts())
        cells = self.store.query_cells(run.run_id)
        self.assertTrue(cells)
        for c in cells:
            self.assertTrue(c["cell_json"]["receipts"]["seed"]["seeded"])
            self.assertEqual(c["cell_json"]["phase"], "re-prefill")
            s = self.store.query_samples(run.run_id, c["cell_id"])[0]
            self.assertEqual(c["cell_json"]["re_prefill_tokens"],
                             s["prompt_tokens"] - s["cached_tokens"])

    def test_seed_is_true_prefix_of_prompt(self):
        target = FakeCompactionTarget()
        compaction.run(compaction.WORKLOAD, target, self.store,
                          opts(prefix_fraction=0.5))
        seeds = [c for c in target.sent if c.get("kind") == "seed"]
        measures = [c for c in target.sent if c.get("kind") == "measure"]
        by_cell = {c["cell_id"]: c["prompt"] for c in measures}
        self.assertTrue(seeds)
        for s in seeds:
            self.assertTrue(by_cell[s["cell_id"]].startswith(s["prompt"]))

    def test_no_partial_cache_fails_closed(self):
        target = FakeCompactionTarget(prefix_cache=False)
        run = compaction.run(compaction.WORKLOAD, target,
                                self.store, opts())
        self.assertEqual(run.verdict, "invalid")
        c = [c for c in self.store.query_cells(run.run_id)
             if not c["is_warmup"]][0]
        self.assertIn("partial", c["invalid_reason"])


if __name__ == "__main__":
    unittest.main()
