"""Tests for benchlib.core.store — schema, append-only writes, presets."""

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from benchlib.core import model as m
from benchlib.core.store import SCHEMA_VERSION, open_store


def make_run(run_id="run-1", **kw):
    defaults = dict(
        run_id=run_id,
        created_utc="2026-09-23T00:00:00Z",
        purpose="baseline",
        host=m.HostIdentity(host_id="host-a", platform="mac", gpu="M1 Ultra",
                            memory_gb=128, os_build="25.5.0", power_mode="high"),
        model=m.ModelIdentity(requested_id="q", resolved_id="/models/q",
                              sha256="ab" * 32),
        engine=m.EngineIdentity(name="mtplx", revision="abc", dirty=False,
                                config_sha256="cd" * 32, timing_source="mtplx-stats"),
        workload=m.WorkloadIdentity(workload_class="ladder",
                                    workload_version="2", corpus_id="default",
                                    corpus_sha256="01" * 32, cache_state="cold"),
        verdict="valid",
        provenance_completeness="complete",
        notes=["n"],
    )
    defaults.update(kw)
    return m.Run(**defaults)


def sample(cell_id, idx, **kw):
    defaults = dict(run_id="run-1", cell_id=cell_id, sample_idx=idx,
                    status=200, timing_source="gateway-sqlite")
    defaults.update(kw)
    return m.Sample(**defaults)


class StoreTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "benchlib.sqlite"
        self.store = open_store(self.db_path)

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()


class SchemaTest(StoreTestBase):
    def test_meta_records_schema_version(self):
        self.assertEqual(
            self.store.query("SELECT key, value FROM meta"),
            [{"key": "schema_version", "value": str(SCHEMA_VERSION)}])

    def test_query_rejects_pragma(self):
        with self.assertRaises(ValueError):
            self.store.query("PRAGMA journal_mode")

class SchemaPragmasTest(StoreTestBase):
    def test_journal_mode_and_synchronous(self):
        mode = self.store.conn.execute("PRAGMA journal_mode").fetchone()[0]
        self.assertEqual(str(mode).lower(), "delete")  # plain rollback journal
        sync = self.store.conn.execute("PRAGMA synchronous").fetchone()[0]
        self.assertEqual(int(sync), 1)  # NORMAL

    def test_tables_and_indexes_exist(self):
        names = {r["name"] for r in
                 self.store.conn.execute(
                     "SELECT name FROM sqlite_master WHERE type='table'")}
        self.assertLessEqual(
            {"meta", "runs", "cells", "samples", "fixtures", "engines"}, names)
        idx = {r["name"] for r in
               self.store.conn.execute(
                   "SELECT name FROM sqlite_master WHERE type='index' AND sql IS NOT NULL")}
        self.assertLessEqual(
            {"runs_host_idx", "runs_model_idx", "cells_run_idx", "samples_run_idx"}, idx)

    def test_reopen_schema_mismatch_rejected(self):
        self.store.close()
        conn = sqlite3.connect(str(self.db_path))
        conn.execute("UPDATE meta SET value='99' WHERE key='schema_version'")
        conn.commit()
        conn.close()
        with self.assertRaises(RuntimeError):
            open_store(self.db_path)


class QueryGuardTest(StoreTestBase):
    def test_select_only(self):
        self.assertEqual(self.store.query("SELECT 1 AS x"), [{"x": 1}])
        self.assertEqual(self.store.query("WITH t AS (SELECT 1 AS x) SELECT * FROM t;"),
                         [{"x": 1}])
        for bad in ("UPDATE runs SET verdict='valid'",
                    "DELETE FROM runs",
                    "DROP TABLE runs",
                    "PRAGMA journal_mode"):
            with self.subTest(bad), self.assertRaises(ValueError):
                self.store.query(bad)

    def test_single_statement_only(self):
        with self.assertRaises(ValueError):
            self.store.query("SELECT 1; SELECT 2")


class WriteQueryTest(StoreTestBase):
    def test_run_roundtrip_via_presets(self):
        self.store.write_run(make_run(decision_margin=m.DecisionMargin(
            primary_metric="decode_tps", direction="up", required_delta_pct=10.0)))
        rows = self.store.query_runs()
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["run_id"], "run-1")
        self.assertEqual(row["host_json"]["host_id"], "host-a")
        self.assertEqual(row["model_json"]["resolved_id"], "/models/q")
        self.assertEqual(row["decision_margin_json"]["required_delta_pct"], 10.0)
        self.assertEqual(row["notes_json"], ["n"])

    def test_run_null_decision_margin(self):
        self.store.write_run(make_run())
        self.assertIsNone(self.store.query_runs()[0]["decision_margin_json"])

    def test_write_reimport_is_idempotent(self):
        run = make_run()
        self.store.write_run(run)
        self.store.write_run(run)  # same immutable record -> still one row
        self.assertEqual(len(self.store.query("SELECT run_id FROM runs")), 1)

    def test_cells_and_samples(self):
        self.store.write_run(make_run())
        cells = [
            m.Cell(run_id="run-1", cell_id="cold-1", arm="A", cache_state="cold",
                   context_bucket="8k", output_target=256, concurrency=1,
                   order_seed=5, rep_index=0, is_warmup=False, verdict="valid",
                   cell_json={"fixture_id": "f8k"}),
            m.Cell(run_id="run-1", cell_id="warm-1", arm="A", cache_state="warm",
                   context_bucket="8k", output_target=256, concurrency=1,
                   order_seed=5, rep_index=0, is_warmup=False, verdict="valid"),
            m.Cell(run_id="run-1", cell_id="warmup-0", arm="A", cache_state="warm",
                   context_bucket="8k", output_target=256, concurrency=1,
                   order_seed=5, rep_index=0, is_warmup=True, verdict="valid"),
        ]
        self.store.write_cells("run-1", cells)
        got = self.store.query_cells("run-1")
        self.assertEqual([c["cell_id"] for c in got],
                         ["cold-1", "warm-1", "warmup-0"])
        self.assertEqual(got[0]["cell_json"], {"fixture_id": "f8k"})
        self.assertEqual(got[2]["is_warmup"], 1)

        self.store.write_samples("run-1", [
            sample("cold-1", 0, ttft_ms=900.0, prefill_ms=800.0, decode_tps=100.0,
                   prompt_tokens=8192, cached_tokens=0),
            sample("cold-1", 1, ttft_ms=800.0, prefill_ms=700.0, decode_tps=110.0,
                   prompt_tokens=8192, cached_tokens=0),
            sample("warm-1", 0, ttft_ms=120.0, decode_tps=105.0,
                   cached_prefill_tps=90000.0, prompt_tokens=8192, cached_tokens=8191),
            sample("warmup-0", 0, ttft_ms=200.0),
        ])
        srows = self.store.query_samples("run-1", cell_id="cold-1")
        self.assertEqual([s["sample_idx"] for s in srows], [0, 1])
        self.assertIsNone(srows[0]["engagement_json"])

    def test_caveat_override(self):
        self.store.write_run(make_run(verdict="invalid"))
        self.store.write_cells("run-1", [
            m.Cell(run_id="run-1", cell_id="a", arm="A", cache_state="cold",
                   context_bucket="8k", output_target=256, concurrency=1,
                   order_seed=5, rep_index=0, is_warmup=False, verdict="valid"),
            m.Cell(run_id="run-1", cell_id="b", arm="A", cache_state="cold",
                   context_bucket="8k", output_target=256, concurrency=1,
                   order_seed=5, rep_index=1, is_warmup=False, verdict="invalid",
                   invalid_reason="a background stream finished inside the window",
                   cell_json={"x": 1}),
        ])
        out = self.store.caveat_override("run-1", ["b"], "budget too short", "t")
        self.assertEqual((out["from"], out["to"], out["still_invalid"]), ("invalid", "valid", 0))
        cell = [c for c in self.store.query_cells("run-1") if c["cell_id"] == "b"][0]
        self.assertEqual(cell["verdict"], "valid")
        self.assertIsNone(cell["invalid_reason"])
        self.assertEqual(cell["cell_json"]["x"], 1)
        self.assertEqual(cell["cell_json"]["caveats"][0]["invalid_reason"],
                         "a background stream finished inside the window")
        run = self.store.conn.execute("SELECT verdict FROM runs WHERE run_id='run-1'").fetchone()
        self.assertEqual(run[0], "valid")
        ov = self.store.conn.execute("SELECT from_verdict, to_verdict, reason FROM overrides").fetchall()
        self.assertEqual([tuple(r) for r in ov], [("invalid", "valid", "budget too short")])

    def test_fixtures_idempotent(self):
        fx = [m.Fixture(corpus_id="default", fixture_id="f512",
                        sha256="aa" * 32, token_count=512,
                        tokenizer_class="hf", tier="docqa",
                        bucket_json={"prompt": "0-8K"})]
        self.store.write_fixtures(fx)
        self.store.write_fixtures(fx)  # rebuild of same corpus
        rows = self.store.query("SELECT * FROM fixtures")
        self.assertEqual(len(rows), 1)
        self.assertEqual(json.loads(rows[0]["bucket_json"])["prompt"], "0-8K")

    def test_write_engine(self):
        eng = m.EngineIdentity(name="ds4", revision="r1", dirty=True,
                               config_sha256="ff" * 32, timing_source="ds4-log")
        eid = self.store.write_engine(eng, host_id="host-a")
        self.assertEqual(eid, "ds4@r1")
        rows = self.store.query("SELECT * FROM engines")
        self.assertEqual(rows[0]["dirty"], 1)
        self.assertEqual(rows[0]["timing_source"], "ds4-log")


class ColdVsWarmTest(StoreTestBase):
    def setUp(self):
        super().setUp()
        self.store.write_run(make_run())
        warm_run = make_run(run_id="run-2")
        self.store.write_run(warm_run)

        def cell(run_id, cell_id, state, bucket, verdict="valid", warmup=False):
            return m.Cell(run_id=run_id, cell_id=cell_id, arm="A",
                          cache_state=state, context_bucket=bucket,
                          output_target=256, concurrency=1, order_seed=1,
                          rep_index=0, is_warmup=warmup, verdict=verdict)

        self.store.write_cells("run-1", [
            cell("run-1", "cold-8k", "cold", "8k"),
            cell("run-1", "warm-8k", "warm", "8k"),
            cell("run-1", "cold-512", "cold", "512"),
            cell("run-1", "warm-512", "warm", "512", verdict="invalid"),
            cell("run-1", "warm-8k-w", "warm", "8k", warmup=True),
        ])
        self.store.write_samples("run-1", [
            sample("cold-8k", 0, ttft_ms=900.0, prefill_ms=800.0, decode_tps=100.0),
            sample("cold-8k", 1, ttft_ms=800.0, prefill_ms=700.0, decode_tps=110.0),
            sample("warm-8k", 0, ttft_ms=120.0, decode_tps=105.0,
                   cached_prefill_tps=90000.0),
            sample("warm-8k-w", 0, ttft_ms=111.0),          # warmup: excluded
            sample("cold-512", 0, ttft_ms=80.0),
            sample("warm-512", 0, ttft_ms=10.0),            # invalid cell: excluded
        ])

    def test_paired_rows(self):
        rows = self.store.query_cold_vs_warm()
        self.assertEqual([(r["model"], r["context_bucket"]) for r in rows],
                         [("/models/q", "512"), ("/models/q", "8k")])
        eightk = rows[1]
        self.assertEqual(eightk["cold_median_ttft_ms"], 850.0)  # median(900,800)
        self.assertEqual(eightk["cold_n_samples"], 2)
        self.assertEqual(eightk["warm_median_ttft_ms"], 120.0)
        self.assertEqual(eightk["warm_median_cached_prefill_tps"], 90000.0)
        self.assertEqual(eightk["cold_run_ids"], ["run-1"])
        # 512 bucket: warm cell invalid -> warm side absent
        bucket512 = rows[0]
        self.assertEqual(bucket512["cold_median_ttft_ms"], 80.0)
        self.assertEqual(bucket512["warm_n_samples"], 0)
        self.assertIsNone(bucket512["warm_median_ttft_ms"])

    def test_filters(self):
        self.assertEqual(self.store.query_cold_vs_warm(model="other"), [])
        self.assertEqual(len(self.store.query_cold_vs_warm(model="/models/q")), 2)
        self.assertEqual(len(self.store.query_cold_vs_warm(host_id="host-a")), 2)
        self.assertEqual(self.store.query_cold_vs_warm(host_id="host-b"), [])


class LifecycleTest(StoreTestBase):
    def test_import_run_sets_completeness(self):
        run = make_run(provenance_completeness=None)
        self.store.import_run(
            run,
            [m.Cell(run_id="run-1", cell_id="c", verdict="valid")],
            [sample("c", 0)],
            "partial",
        )
        self.assertEqual(self.store.query_runs()[0]["provenance_completeness"],
                         "partial")
        self.assertEqual(len(self.store.query_cells("run-1")), 1)
        self.assertEqual(len(self.store.query_samples("run-1")), 1)

    def test_import_run_rejects_bad_completeness(self):
        with self.assertRaises(ValueError):
            self.store.import_run(make_run(), [], [], "mostly")

    def test_finalize_run(self):
        self.store.write_run(make_run(verdict="not-run"))
        self.store.finalize_run("run-1", "valid")
        self.assertEqual(self.store.query_runs()[0]["verdict"], "valid")

    def test_finalize_rejects_unknown_run_and_bad_verdict(self):
        with self.assertRaises(KeyError):
            self.store.finalize_run("nope", "valid")
        self.store.write_run(make_run())
        with self.assertRaises(ValueError):
            self.store.finalize_run("run-1", "definitely")

    def test_no_public_update_delete_api(self):
        for name in ("update_run", "delete_run", "delete", "update",
                     "delete_cells", "delete_samples"):
            self.assertFalse(hasattr(self.store, name),
                             f"append-only store must not expose {name}")


if __name__ == "__main__":
    unittest.main()
