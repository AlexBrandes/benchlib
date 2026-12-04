"""Offline tests for the ladder workload (integrator-owned).

Covers: dry-run plan JSON (nothing written), full gated run against a
FakeTarget into a real tmp BenchStore (verdict, receipts, derived rates),
plan normalization/determinism, tier-missing fail-closed, and the
manifest/receipt artifacts begin_run/finish_run are required to produce.
No network, no ports, no backends.
"""
from __future__ import annotations

import dataclasses
import json
import tempfile
import types
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from benchlib.core.fixtures import exact_prompt
from benchlib.core.model import EngineIdentity, Sample, WorkloadIdentity
from benchlib.core.protocol import CellPlan
from benchlib.core.store import open_store
from benchlib.workloads import ladder
from benchlib.workloads.runner import plan_workload


def _mk_args(**over):
    base = dict(model_id="fake-model", purpose="baseline", reps=4, seed=7,
                corpus_id="synthetic-corpus", temperature=0.0, out_dir=None,
                host_id="host-a", detector=None, decision_margin=None,
                contexts=["512"], cache_states=["cold", "warm-prefix"],
                arms=["measure"], output_target=64, concurrency=1,
                store=None, dry_run=False)
    base.update(over)
    return types.SimpleNamespace(**base)


def _mk_tmp() -> str:
    return tempfile.mkdtemp()


class _Entry:
    """Synthetic corpus manifest entry shaped like CorpusEntry."""

    def __init__(self, fid, sha, tokens, source_path, tier="docqa"):
        self.fixture_id = fid
        self.sha256 = sha
        self.token_count = tokens
        self.tokenizer_class = None
        self.source_path = source_path
        self.source_sha256 = sha
        self.tier = tier
        self.bucket_json = {"bucket": tokens}


class FakeTarget:
    """Offline target: cache-state-correct receipts, quiet contention."""

    name = "fake-target"
    model_id = "fake-model"
    url = "http://127.0.0.1:1/v1"

    def __init__(self, prompt_tokens=520, completion_tokens=64,
                 prefill_ms=100.0, decode_ms=500.0, ttft_ms=120.0,
                 cached_for_warm=True, engagement_key=True):
        self.engine = EngineIdentity(name="fake-engine", revision="r0",
                                     dirty=False, timing_source="client")
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.prefill_ms = prefill_ms
        self.decode_ms = decode_ms
        self.ttft_ms = ttft_ms
        self.cached_for_warm = cached_for_warm
        self.engagement_key = engagement_key
        self.counts = {"send": 0, "clear": 0}

    def clear_cache(self):
        self.counts["clear"] += 1
        return {"cleared": True}

    def send(self, cell, plan):
        self.counts["send"] += 1
        state = cell["cache_state"]
        prompt = self.prompt_tokens
        cached = 0 if state == "cold" else (
            prompt - 1 if self.cached_for_warm else prompt // 2)
        eng = None
        if self.engagement_key:
            eng = {"cache_state": state, "verified": True}
        return Sample(
            run_id=None, cell_id=None, sample_idx=None, request_key=None,
            started_utc=None, status="200", timing_source="client",
            queue_ms=1.0, ttft_ms=self.ttft_ms, prefill_ms=self.prefill_ms,
            decode_ms=self.decode_ms, total_ms=self.prefill_ms
            + self.decode_ms, tpot_ms=7.8, prompt_tokens=prompt,
            completion_tokens=self.completion_tokens, cached_tokens=cached,
            new_prefill_tokens=(prompt if state == "cold" else 1),
            cold_prefill_tps=None, cached_prefill_tps=None, decode_tps=None,
            engagement_json=eng, correctness_json=None, output_sha256=None,
            client_json={"fake": True})

    def engagement_receipt(self, cell):
        return None  # samples already carry engagement_json

    def contention_receipt(self):
        return {"quiet": True, "peer_processes": []}


def _patch_corpus(entries):
    manifest = types.SimpleNamespace(corpus_id="synthetic-corpus",
                                     entries=entries)
    return mock.patch("benchlib.corpus.builder.load_manifest",
                      return_value=manifest)


def _write_source(tmp: Path, fid: str, tokens: int, tier="docqa") -> _Entry:
    # ~4 chars/token heuristic: repeated real-prose sections, never filler
    body = ("Alpha beta gamma delta epsilon zeta eta theta iota kappa "
            "lambda mu nu xi omicron pi rho sigma tau upsilon phi chi "
            "psi omega. ") * 100
    p = tmp / f"{fid}.txt"
    p.write_text(body, encoding="utf-8")
    return _Entry(fid, f"sha-{fid}", tokens, str(p), tier=tier)


def _all_samples(store, run_id):
    """Samples via real store columns (no sample_json blob in schema v2)."""
    fields = Sample.__dataclass_fields__
    out = []
    for row in store.query_samples(run_id):
        out.append(Sample(**{k: row[k] for k in fields if k in row}))
    return out


class TestLadderDryRun(unittest.TestCase):

    def test_dry_run_prints_plan_and_writes_nothing(self):
        with TemporaryDirectory() as td:
            tmp = Path(td)
            entry = _write_source(tmp, "docqa-512", 512)
            out = tmp / "out"
            args = _mk_args(dry_run=True, out_dir=str(out))
            with _patch_corpus([entry]):
                run = ladder.run("ladder", FakeTarget(), None, args)
            self.assertTrue(run.run_id.startswith("ladder."))
            self.assertFalse(out.exists())
            self.assertFalse((tmp / "bench.sqlite").exists())


    def test_dry_run_doc_shape(self):
        with TemporaryDirectory() as td:
            tmp = Path(td)
            entry = _write_source(tmp, "docqa-512", 512)
            with _patch_corpus([entry]), \
                 unittest.mock.patch("sys.stdout") as sink:
                run = ladder.run("ladder", FakeTarget(), None,
                                    _mk_args(dry_run=True))
            doc = json.loads("".join(c[0][0]
                                     for c in sink.write.call_args_list))
            self.assertTrue(run.run_id.startswith("ladder."))
            self.assertEqual(doc["dry_run"], True)
            self.assertEqual(doc["workload"], "ladder")
            self.assertEqual(doc["contexts"], ["512"])
            self.assertEqual(sorted({c["cache_state"]
                                     for c in doc["cells"]}),
                             ["cold", "warm"])
            self.assertEqual(doc["fixtures"]["512"],
                             [entry.fixture_id, entry.sha256])
            # cold warmup + 4 cold reps + 4 warm reps; NO warm warmup
            self.assertEqual(len(doc["cells"]), 9)
            warmups = [c for c in doc["cells"] if c["is_warmup"]]
            self.assertEqual(len(warmups), 1)
            self.assertEqual(warmups[0]["cache_state"], "cold")

    def test_dry_run_requires_no_store(self):
        with TemporaryDirectory() as td:
            tmp = Path(td)
            entry = _write_source(tmp, "docqa-512", 512)
            with _patch_corpus([entry]):
                run = ladder.run("ladder", FakeTarget(), None,
                                    _mk_args(dry_run=True))
            self.assertTrue(run.run_id.startswith("ladder."))


class TestLadderFullRun(unittest.TestCase):

    def _run_full(self, tmp: Path, target=None):
        entry = _write_source(tmp, "docqa-512", 512)
        out = tmp / "out"
        store = open_store(tmp / "bench.sqlite")
        args = _mk_args(out_dir=str(out), store=store)
        fake = target or FakeTarget()
        with _patch_corpus([entry]):
            run = ladder.run("ladder", fake, store, args)
        return run, fake, store, out

    def test_valid_run_into_store(self):
        with TemporaryDirectory() as td:
            tmp = Path(td)
            run, fake, store, out = self._run_full(tmp)
            rows = store.query_runs()
            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertEqual(row["run_id"], run.run_id)
            self.assertEqual(row["verdict"], "valid")
            self.assertEqual(row["workload_json"]["workload_class"],
                             "ladder")
            cells = store.query_cells(run.run_id)
            self.assertTrue(cells)
            for c in cells:
                self.assertEqual(c["verdict"], "valid")
            # cold cells cleared the cache (fail-closed receipt audited)
            self.assertGreaterEqual(fake.counts["clear"], 1)
            samples = _all_samples(store, run.run_id)
            self.assertTrue(samples)
            for s in samples:
                self.assertEqual(s.run_id, run.run_id)
                self.assertIsNotNone(s.cold_prefill_tps)
                self.assertIsNotNone(s.decode_tps)
                self.assertIsNotNone(s.started_utc)
            # manifest + receipt artifacts exist
            self.assertTrue((out / run.run_id / "manifest.json").exists())
            self.assertTrue((out / run.run_id / "receipt.json").exists())
            self.assertTrue(run.manifest_sha256)
            summary = json.loads(Path(run.receipt_path).read_text())["summary"]
            self.assertEqual(set(summary), {"512/cold", "512/warm"})

    def test_request_accounting_ten_per_rung(self):
        """v3 accounting: cold warmup + 4 cold reps + ONE shared warm seed
        + 4 warm reps = 10 target sends per rung (was 15 in v2: per-cell
        warm salts forced a seed per rep plus a warm warmup)."""
        with TemporaryDirectory() as td:
            tmp = Path(td)
            run, fake, store, _ = self._run_full(tmp)
            # 5 cold sends (warmup + 4 reps) + 5 warm sends (1 seed + 4 reps)
            self.assertEqual(fake.counts["send"], 10)
            cells = {c["cell_id"]: c for c in store.query_cells(run.run_id)}
            warm_cells = [c for cid, c in cells.items()
                          if c["cache_state"] == "warm"]
            self.assertEqual(len(warm_cells), 4)
            for c in warm_cells:
                rec = c["cell_json"]["receipts"]["seed"]
                self.assertEqual(rec["seeded"], True)
            seeded_once = [c for c in warm_cells
                           if not c["cell_json"]["receipts"]["seed"].get("reused")]
            self.assertEqual(len(seeded_once), 1)   # exactly one real seed
            # warm cells share one serialized prefix; cold cells differ
            warm_shas = {tuple(c["cell_json"]["prompt_sha256"])
                         for c in warm_cells}
            self.assertEqual(len(warm_shas), 1)
            cold_cells = [c for cid, c in cells.items()
                          if c["cache_state"] == "cold" and not c["is_warmup"]]
            cold_shas = {tuple(c["cell_json"]["prompt_sha256"])
                         for c in cold_cells}
            self.assertEqual(len(cold_shas), 4)     # independent prompts

    def test_warm_boundary_violation_marks_cell_invalid(self):
        target = FakeTarget(cached_for_warm=False)
        with TemporaryDirectory() as td:
            tmp = Path(td)
            run, _, store, _ = self._run_full(tmp, target)
            cells = store.query_cells(run.run_id)
            warm = [c for c in cells if c["cache_state"] == "warm"]
            self.assertTrue(warm)
            bad = [c for c in warm if c["verdict"] == "invalid"]
            self.assertTrue(bad)
            self.assertIn("cache_boundary", (bad[0]["invalid_reason"] or ""))
            self.assertEqual(store.query_runs()[0]["verdict"], "invalid")
            # eviction retry receipt recorded, never hidden
            self.assertIn("cache_retry", bad[0]["cell_json"]["receipts"])
            summary = json.loads(Path(run.receipt_path).read_text())["summary"]
            self.assertEqual(set(summary), {"512/cold"})

    def test_warm_zero_hit_within_engine_slack_is_excluded(self):
        # Hybrid Mamba + MTP: one full block cached, then dropped -> 0.
        class ZeroWarm(FakeTarget):
            cache_state_slack = 1024

            def send(self, cell, plan):
                s = super().send(cell, plan)
                if cell["cache_state"] == "warm":
                    s.cached_tokens = 0
                return s

        with TemporaryDirectory() as td:
            run, _, store, _ = self._run_full(Path(td), ZeroWarm())
            warm = [c for c in store.query_cells(run.run_id)
                    if c["cache_state"] == "warm" and not c["is_warmup"]]
            self.assertTrue(warm)
            for c in warm:
                self.assertEqual(c["verdict"], "not-run")
                self.assertIsNone(c["invalid_reason"])
                self.assertIn("unreachable", c["cell_json"]["skip_reason"])
            self.assertEqual(store.query_runs()[0]["verdict"], "valid")
            summary = json.loads(Path(run.receipt_path).read_text())["summary"]
            self.assertEqual(set(summary), {"512/cold"})

    def test_warm_zero_hit_beyond_engine_slack_stays_invalid(self):
        class ZeroWarm(FakeTarget):
            cache_state_slack = 100     # prompt 520 > slack: reuse expected

            def send(self, cell, plan):
                s = super().send(cell, plan)
                if cell["cache_state"] == "warm":
                    s.cached_tokens = 0
                return s

        with TemporaryDirectory() as td:
            run, _, store, _ = self._run_full(Path(td), ZeroWarm())
            self.assertEqual(store.query_runs()[0]["verdict"], "invalid")

    def test_adapter_can_disable_deterministic_cache_miss_retry(self):
        target = FakeTarget(cached_for_warm=False)
        target.retry_on_cache_miss = False
        with TemporaryDirectory() as td:
            run, _, store, _ = self._run_full(Path(td), target)
            warm = [
                c for c in store.query_cells(run.run_id)
                if c["cache_state"] == "warm"]
            self.assertTrue(warm)
            self.assertTrue(all(
                "cache_retry" not in c["cell_json"]["receipts"]
                for c in warm))

    def test_missing_engagement_fails_gate(self):
        target = FakeTarget(engagement_key=False)
        target.engagement_receipt = lambda cell: None
        with TemporaryDirectory() as td:
            tmp = Path(td)
            run, _, store, _ = self._run_full(tmp, target)
            cells = store.query_cells(run.run_id)
            bad = [c for c in cells if c["verdict"] == "invalid"]
            self.assertTrue(bad)
            self.assertIn("engagement", bad[0]["invalid_reason"])

    def test_authoritative_timings_are_joined_per_cell(self):
        class JoiningTarget(FakeTarget):
            perf_store_path = "/tmp/fake-performance.sqlite"

            def __init__(self):
                super().__init__()
                self.joins = []

            def send(self, cell, plan):
                sample = super().send(cell, plan)
                tick = self.counts["send"] * 1000
                sample.client_json = {
                    "window_start_ms": tick,
                    "window_end_ms": tick + 500,
                }
                return sample

            def join_timings(self, samples, *, sqlite_path, window):
                self.joins.append((sqlite_path, window))
                for sample in samples:
                    sample.timing_source = "gateway-sqlite"
                    sample.decode_ms = 250.0
                    sample.decode_tps = None
                return samples

        with TemporaryDirectory() as td:
            target = JoiningTarget()
            run, _, store, _ = self._run_full(Path(td), target)
            samples = _all_samples(store, run.run_id)
            self.assertTrue(target.joins)
            self.assertTrue(all(s.timing_source == "gateway-sqlite"
                                for s in samples))
            self.assertTrue(all(s.decode_tps == 256.0 for s in samples))

    def test_contention_receipt_required(self):
        target = FakeTarget()
        target.contention_receipt = lambda: None
        with TemporaryDirectory() as td:
            tmp = Path(td)
            run, _, store, _ = self._run_full(tmp, target)
            cells = store.query_cells(run.run_id)
            bad = [c for c in cells if c["verdict"] == "invalid"]
            self.assertTrue(bad)
            self.assertIn("contention", bad[0]["invalid_reason"])

    def test_no_store_outside_dry_run_raises(self):
        with TemporaryDirectory() as td:
            tmp = Path(td)
            entry = _write_source(tmp, "docqa-512", 512)
            args = _mk_args(dry_run=False, store=None)
            with _patch_corpus([entry]):
                with self.assertRaises(ValueError):
                    ladder.run("ladder", FakeTarget(), None, args)


class TestLadderPlans(unittest.TestCase):

    def test_paired_namespace_preserves_prompt_bytes_across_runs_and_arms(self):
        with TemporaryDirectory() as td:
            fixture = _write_source(Path(td), "docqa-512", 512)
            a = types.SimpleNamespace(
                run_id="run-a",
                workload=WorkloadIdentity(prompt_namespace="paired"))
            b = types.SimpleNamespace(
                run_id="run-b",
                workload=WorkloadIdentity(prompt_namespace="paired"))
            for state in ("cold", "warm"):
                with self.subTest(state=state):
                    pa = CellPlan("a.r1", "a", state, "512", rep_index=1)
                    pb = dataclasses.replace(pa, cell_id="b.r1", arm="b")
                    self.assertEqual(
                        exact_prompt(fixture, 512,
                                     salt=ladder._salt_for(a, pa, state)),
                        exact_prompt(fixture, 512,
                                     salt=ladder._salt_for(b, pb, state)))

    def test_paired_namespace_preserves_cache_boundaries(self):
        run = types.SimpleNamespace(
            run_id="run", workload=WorkloadIdentity(prompt_namespace="paired"))
        first = CellPlan("a.r1", "a", "cold", "512", rep_index=1)
        second = dataclasses.replace(first, cell_id="a.r2", rep_index=2)
        warmup = dataclasses.replace(first, is_warmup=True)
        other_bucket = dataclasses.replace(first, context_bucket="4k")
        other_run = types.SimpleNamespace(
            run_id="run", workload=WorkloadIdentity(prompt_namespace="other"))
        salt = ladder._salt_for
        self.assertNotEqual(salt(run, first, "cold"),
                            salt(run, second, "cold"))
        self.assertNotEqual(salt(run, first, "cold"),
                            salt(run, warmup, "cold"))
        self.assertEqual(salt(run, first, "warm"), salt(run, second, "warm"))
        self.assertNotEqual(salt(run, first, "warm"),
                            salt(run, other_bucket, "warm"))
        self.assertNotEqual(salt(run, first, "warm"),
                            salt(other_run, first, "warm"))

    def test_unpaired_runs_retain_independent_cache_namespaces(self):
        a = types.SimpleNamespace(run_id="run-a", workload=WorkloadIdentity())
        b = types.SimpleNamespace(run_id="run-b", workload=WorkloadIdentity())
        for state in ("cold", "warm"):
            with self.subTest(state=state):
                plan = CellPlan("measure.r1", "measure", state, "512",
                                rep_index=1)
                self.assertNotEqual(ladder._salt_for(a, plan, state),
                                    ladder._salt_for(b, plan, state))

    def test_plan_normalizes_and_validates(self):
        plans = plan_workload("ladder", ["measure"], ["warm-prefix"],
                              ["512"], 4, 7)
        self.assertTrue(plans)
        for p in plans:
            self.assertIn(p.cache_state, ("cold", "warm", "partial"))
        with self.assertRaises(ValueError):
            plan_workload("ladder", [], ["cold"], ["512"], 4, 7)
        with self.assertRaises(ValueError):
            plan_workload("ladder", ["measure"], ["cold"], ["nope"],
                          4, 7)

    def test_plan_min_reps_follow_the_declared_purpose(self):
        # A declared screen may plan a thin lane (reps >= 1); confirm-grade
        # purposes keep ladder's own minimum of 4.
        self.assertTrue(plan_workload("ladder", ["a", "b"], ["cold"],
                                      ["512"], 1, 7, purpose="screen"))
        for purpose in ("baseline", "candidate", "quality", "resource"):
            with self.subTest(purpose=purpose):
                with self.assertRaises(ValueError):
                    plan_workload("ladder", ["a", "b"], ["cold"], ["512"],
                                  2, 7, purpose=purpose)

    def test_plan_determinism_same_seed(self):
        a = plan_workload("ladder", ["a", "b"], ["cold", "warm"],
                          ["512"], 4, 11)
        b = plan_workload("ladder", ["a", "b"], ["cold", "warm"],
                          ["512"], 4, 11)
        self.assertEqual([dataclasses.asdict(p) for p in a],
                         [dataclasses.asdict(p) for p in b])

    def test_missing_tier_fails_closed(self):
        with TemporaryDirectory() as td:
            tmp = Path(td)
            entry = _write_source(tmp, "coding-512", 512, tier="coding")
            with _patch_corpus([entry]):
                with self.assertRaises(ValueError) as ctx:
                    ladder.run("ladder", FakeTarget(), None,
                                  _mk_args(dry_run=True))
            self.assertIn("docqa", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
