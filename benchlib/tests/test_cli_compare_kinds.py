"""compare pairs content-kind cells by kind and honors --metric / screen runs."""
from __future__ import annotations

import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from benchlib import cli
from benchlib.core.store import open_store

MARGIN = {"primary_metric": "decode_tps", "direction": "higher",
          "required_delta_pct": 10.0, "ci_lower_pct": 5.0,
          "tail_reg_pct": 5.0, "quality_reg_pp": 0.0}


def _insert(store, run_id, purpose, speed, reps=4):
    """One synthetic ladder run: kinds x reps, cold cells, decode = speed[kind]."""
    conn = store.conn
    conn.execute(
        "INSERT INTO runs (run_id, schema_version, created_utc, purpose, "
        "host_id, host_json, model_json, engine_json, gateway_json, "
        "workload_json, decision_margin_json, verdict, "
        "provenance_completeness, notes_json) VALUES "
        "(?, 1, '2026-10-14T00:00:00Z', ?, 'h', '{}', '{}', '{}', '{}', "
        "'{}', ?, 'valid', 'complete', '[]')",
        [run_id, purpose, json.dumps(MARGIN)])
    for kind, tps in speed.items():
        for rep in range(reps):
            cell_id = f"measure.cold.4k.r{rep}.{kind}"
            blob = ({"content_kind": kind} if kind != "docqa"
                    else {"tier": "docqa"})
            conn.execute(
                "INSERT INTO cells (run_id, cell_id, arm, cache_state, "
                "context_bucket, output_target, concurrency, rep_index, "
                "is_warmup, verdict, cell_json) VALUES "
                "(?, ?, 'measure', 'cold', '4k', 512, 1, ?, 0, 'valid', ?)",
                [run_id, cell_id, rep, json.dumps(blob)])
            conn.execute(
                "INSERT INTO samples (run_id, cell_id, sample_idx, "
                "decode_tps, ttft_ms) VALUES (?, ?, 0, ?, ?)",
                [run_id, cell_id, tps + rep, 1000.0 / tps])
    conn.commit()


class TestCompareKinds(unittest.TestCase):

    def setUp(self):
        td = TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.db = str(Path(td.name) / "b.sqlite")
        store = open_store(self.db)
        _insert(store, "base", "baseline",
                {"docqa": 100.0, "code": 100.0, "reasoning": 100.0})
        _insert(store, "cand", "candidate",
                {"docqa": 150.0, "code": 200.0, "reasoning": 100.0})
        _insert(store, "scr", "screen",
                {"docqa": 150.0, "code": 200.0, "reasoning": 100.0})
        store.close()

    def _compare(self, *args):
        buf = io.StringIO()
        with redirect_stdout(buf):
            cli.compare([*args, "--db", self.db])
        return json.loads(buf.getvalue())

    def test_every_kind_is_paired(self):
        doc = self._compare("base", "cand", "--gate")
        self.assertEqual(doc["paired_cells"], 12)
        self.assertEqual(sorted(doc["by_kind"]), ["code", "docqa", "reasoning"])
        self.assertAlmostEqual(doc["by_kind"]["reasoning"]["delta_pct_mean"],
                               0.0, places=6)
        self.assertGreater(doc["by_kind"]["code"]["delta_pct_mean"], 90.0)

    def test_lower_is_better_metric(self):
        doc = self._compare("base", "cand", "--metric", "ttft_ms")
        self.assertEqual(doc["direction"], "lower")
        self.assertGreater(doc["by_kind"]["code"]["delta_pct_mean"], 0.0)

    def test_screen_runs_never_promote(self):
        doc = self._compare("base", "scr", "--gate")
        self.assertEqual(doc["decision"], "screen-only (rank)")
        self.assertEqual(doc["screen_runs"], ["scr"])
        self.assertTrue(doc["would_meet_margin"])

    def test_screen_on_the_baseline_side_also_blocks_promotion(self):
        # §6.2 rule 5: a screen anywhere in the pair ranks candidates; it
        # never backs a promotion, whichever side it sits on.
        doc = self._compare("scr", "base", "--gate")
        self.assertEqual(doc["decision"], "screen-only (rank)")
        self.assertEqual(doc["screen_runs"], ["scr"])

    def test_single_rep_pair_reports_deltas_without_inference(self):
        # Below the class minimum the comparison is descriptive even between
        # two confirm purposes: the deltas stand, the CI / significance /
        # promotion claims are withheld (§2 rules 4 and 10).
        store = open_store(self.db)
        _insert(store, "thin_a", "baseline", {"docqa": 100.0}, reps=1)
        _insert(store, "thin_b", "candidate", {"docqa": 200.0}, reps=1)
        store.close()
        doc = self._compare("thin_a", "thin_b", "--gate")
        self.assertEqual(doc["decision"],
                         "insufficient reps (descriptive only)")
        self.assertFalse(doc["reps"]["inferential"])
        self.assertEqual(doc["reps"]["paired_reps_min"], 1)
        self.assertEqual(doc["reps"]["class_min_reps_per_arm"], 4)
        self.assertIsNone(doc["bootstrap_ci_pct"])
        self.assertIsNone(doc["paired_se"])
        self.assertIsNone(doc["wins"])
        self.assertIsNone(doc["binomial_p"])
        self.assertAlmostEqual(doc["paired_delta_pct_mean"], 100.0)
        self.assertIn("deltas only", doc["descriptive_only"])

    def test_rep_lost_to_a_gate_makes_the_comparison_descriptive(self):
        # Promotion needs the class minimum of paired VALID reps per group:
        # invalidating three of cand's four reps leaves one per kind, so the
        # 12 paired cells no longer add up to a claim.
        store = open_store(self.db)
        store.conn.execute("UPDATE cells SET verdict='invalid' "
                           "WHERE run_id='cand' AND rep_index > 0")
        store.conn.commit()
        store.close()
        doc = self._compare("base", "cand", "--gate")
        self.assertFalse(doc["reps"]["inferential"])
        self.assertEqual(doc["decision"],
                         "insufficient reps (descriptive only)")
        self.assertIsNone(doc["bootstrap_ci_pct"])
        self.assertEqual(doc["reps"]["thin_groups"],
                         {"code / cold / 4k / 1": 1,
                          "docqa / cold / 4k / 1": 1,
                          "reasoning / cold / 4k / 1": 1})

    def test_mismatched_protocol_or_prompt_namespace_cannot_pair(self):
        base = {"workload_class": "ladder", "workload_version": "3",
                "prompt_namespace": "paired"}
        for field, value in (("workload_class", "spec-decode"),
                             ("workload_version", "4"),
                             ("prompt_namespace", "other"),
                             ("prompt_namespace", None)):
            with self.subTest(field=field, value=value):
                store = open_store(self.db)
                try:
                    for run_id, work in (
                            ("base", base), ("cand", {**base, field: value})):
                        store.conn.execute(
                            "UPDATE runs SET workload_json=? WHERE run_id=?",
                            [json.dumps(work), run_id])
                    store.conn.commit()
                finally:
                    store.close()
                with self.assertRaises(SystemExit):
                    self._compare("base", "cand", "--gate")

    def test_matching_prompt_namespace_retains_paired_measurements(self):
        store = open_store(self.db)
        try:
            work = {"workload_class": "ladder", "workload_version": "3",
                    "prompt_namespace": "paired"}
            store.conn.execute("UPDATE runs SET workload_json=?",
                               [json.dumps(work)])
            store.conn.commit()
        finally:
            store.close()
        doc = self._compare("base", "cand", "--gate")
        self.assertEqual(doc["paired_cells"], 12)
        self.assertGreater(doc["by_kind"]["code"]["delta_pct_mean"], 90.0)

    def _add_cache_metrics(self):
        store = open_store(self.db)
        try:
            for run_id, cold, warm, warm_uncached in (
                    ("base", 100.0, 200.0, 1.0),
                    ("cand", 90.0, 240.0, 100.0)):
                store.conn.execute(
                    "UPDATE samples SET cold_prefill_tps=?, cached_prefill_tps=?, "
                    "decode_tps=? WHERE run_id=?",
                    [cold, 1000.0 if run_id == "base" else 10.0, cold, run_id])
                store.conn.execute(
                    "INSERT INTO cells (run_id, cell_id, arm, cache_state, "
                    "context_bucket, output_target, concurrency, rep_index, "
                    "is_warmup, verdict, cell_json) "
                    "SELECT run_id, replace(cell_id, '.cold.', '.warm.'), arm, "
                    "'warm', context_bucket, output_target, concurrency, "
                    "rep_index, is_warmup, verdict, cell_json FROM cells "
                    "WHERE run_id=? AND cache_state='cold'", [run_id])
                store.conn.execute(
                    "INSERT INTO samples (run_id, cell_id, sample_idx, "
                    "cold_prefill_tps, cached_prefill_tps, decode_tps) "
                    "SELECT run_id, cell_id, 0, ?, ?, ? FROM cells "
                    "WHERE run_id=? AND cache_state='warm'",
                    [warm_uncached, warm, warm, run_id])
            store.conn.commit()
        finally:
            store.close()

    def test_warm_uncached_rates_cannot_hide_cold_prefill_regression(self):
        self._add_cache_metrics()
        doc = self._compare("base", "cand", "--gate",
                            "--metric", "cold_prefill_tps")
        self.assertEqual(doc["paired_cells"], 12)
        self.assertAlmostEqual(doc["paired_delta_pct_mean"], -10.0)
        self.assertEqual(doc["wins"], 0)
        self.assertNotEqual(doc["decision"], "promote")

    def test_cached_prefill_excludes_cold_cache_measurements(self):
        self._add_cache_metrics()
        doc = self._compare("base", "cand", "--gate",
                            "--metric", "cached_prefill_tps")
        self.assertEqual(doc["paired_cells"], 12)
        self.assertAlmostEqual(doc["paired_delta_pct_mean"], 20.0)
        self.assertEqual(doc["decision"], "promote")

    def test_explicit_state_separates_decode_behaviors(self):
        self._add_cache_metrics()
        cold = self._compare("base", "cand", "--cache-state", "cold")
        warm = self._compare("base", "cand", "--cache-state", "warm")
        combined = self._compare("base", "cand")
        self.assertAlmostEqual(cold["paired_delta_pct_mean"], -10.0)
        self.assertAlmostEqual(warm["paired_delta_pct_mean"], 20.0)
        self.assertAlmostEqual(combined["paired_delta_pct_mean"], 5.0)

    def test_missing_cold_cells_do_not_fall_back_to_warm(self):
        self._add_cache_metrics()
        store = open_store(self.db)
        try:
            store.conn.execute("UPDATE cells SET verdict='invalid' "
                               "WHERE cache_state='cold'")
            store.conn.commit()
        finally:
            store.close()
        with self.assertRaisesRegex(SystemExit, "no paired cells"):
            self._compare("base", "cand", "--metric", "cold_prefill_tps")


if __name__ == "__main__":
    unittest.main()


class SparkdashPairingTest(unittest.TestCase):
    """sparkdash cells pair by phase and decode kind taken from the cell id."""

    def test_sparkdash_cells_get_distinct_keys(self):
        from benchlib.core.compare import _pair_key
        rows = []
        for cid, bucket, conc in (("decode.code.c1", "short", 1), ("decode.json.c1", "short", 1),
                                  ("decode.code.c2", "short", 2), ("prefill.4k", "4k", 1),
                                  ("depth-decode.4k", "4k", 1)):
            rows.append({"cell_id": cid, "cell_json": json.dumps({"plan": {"cell_id": cid}}),
                         "cache_state": "cold", "context_bucket": bucket,
                         "concurrency": conc, "rep_index": 0})
        keys = [_pair_key(r) for r in rows]
        self.assertEqual(len(set(keys)), len(keys))
        self.assertEqual(keys[0][0], "decode.code")
        self.assertEqual(keys[3][0], "prefill")


if __name__ == "__main__":
    unittest.main()
