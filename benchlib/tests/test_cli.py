"""Offline tests for the benchlib CLI (integrator-owned).

Covers: run dispatch (fake target patched in; real tmp store + env-scoped
corpus), exit codes 0/2, query presets + read-only SQL guard, compare on
synthetic paired rows with the predeclared margin, doctor --last, and
main() dispatch. No network, no
ports, no backends; never touches the production DB.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from benchlib import cli
from benchlib.core.doctor import RunNotFound, audit_run
from benchlib.core.store import open_store
from benchlib.tests.test_workload_ladder import FakeTarget

from benchlib.tests.fakes import build_docqa_corpus as _build_docqa_corpus  # noqa: E402


class CliBase(unittest.TestCase):
    """Env-scoped runtime + tmp DB; _resolve_target patched to FakeTarget."""

    def setUp(self):
        self.td = TemporaryDirectory()
        self.addCleanup(self.td.cleanup)
        self.tmp = Path(self.td.name)
        self.rt = self.tmp / "runtime"
        self.rt.mkdir()
        self.db = self.tmp / "bench.sqlite"
        self.out_dir = self.tmp / "runs"
        self.env = mock.patch.dict(os.environ,
                                   {"BENCHLIB_RUNTIME": str(self.rt)})
        self.env.start()
        self.addCleanup(self.env.stop)
        _build_docqa_corpus(self.rt)
        self.fake = FakeTarget()

    def run_cli(self, argv):
        buf = io.StringIO()
        with mock.patch.object(cli, "_resolve_target",
                               return_value=self.fake), \
             redirect_stdout(buf):
            code = cli.run(argv)
        return code, buf.getvalue()

    def run_two(self, decode_ms, tag):
        self.fake = FakeTarget(decode_ms=decode_ms)
        out = str(self.out_dir / tag)
        code, blob = self.run_cli(["--class", "ladder",
                                   "--contexts", "512",
                                   "--cache", "cold,warm-prefix",
                                   "--db", str(self.db),
                                   "--out-dir", out])
        doc = json.loads(blob)
        return code, doc["run_id"]


class TestCliRun(CliBase):

    def test_valid_run_exit_0(self):
        code, run_a = self.run_two(500.0, "a")
        self.assertEqual(code, 0)
        store = open_store(self.db)
        rows = store.query_runs()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["run_id"], run_a)
        self.assertEqual(rows[0]["verdict"], "valid")
        store.close()

    def test_invalid_run_exit_2(self):
        self.fake = FakeTarget(decode_ms=500.0, cached_for_warm=False)
        code, blob = self.run_cli(["--class", "ladder",
                                   "--contexts", "512",
                                   "--cache", "cold,warm-prefix",
                                   "--db", str(self.db),
                                   "--out-dir", str(self.out_dir / "bad")])
        self.assertEqual(code, 2)
        doc = json.loads(blob)
        self.assertEqual(doc["verdict"], "invalid")

    def test_non_dry_run_acquires_and_releases_target(self):
        class LeaseTarget(FakeTarget):
            def __init__(self):
                super().__init__()
                self.acquired = 0
                self.closed = 0

            def acquire(self):
                self.acquired += 1

            def close(self):
                self.closed += 1

        self.fake = LeaseTarget()
        code, _ = self.run_cli([
            "--class", "ladder",
            "--contexts", "512",
            "--cache", "cold",
            "--db", str(self.db),
            "--out-dir", str(self.out_dir / "lease"),
        ])
        self.assertEqual(code, 0)
        self.assertEqual(self.fake.acquired, 1)
        self.assertEqual(self.fake.closed, 1)

    def test_dry_run_writes_nothing(self):
        code, blob = self.run_cli(["--class", "ladder", "--dry-run",
                                   "--db", str(self.db),
                                   "--out-dir", str(self.out_dir)])
        self.assertEqual(code, 0)
        self.assertFalse(self.db.exists())
        self.assertFalse(self.out_dir.exists())

    def test_unknown_target_rejected(self):
        with self.assertRaises(ValueError) as ctx:
            cli._resolve_target("nope", model=None, host=None,
                                lease_token=None, out_dir=None)
        self.assertIn("known:", str(ctx.exception))


class TestCliQuery(CliBase):

    def _populate(self):
        code, run_a = self.run_two(500.0, "a")
        self.assertEqual(code, 0)
        return run_a

    def test_query_preset_runs(self):
        run_a = self._populate()
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli.query(["--preset", "runs", "--db", str(self.db)])
        self.assertEqual(code, 0)
        rows = [json.loads(x) for x in buf.getvalue().splitlines()]
        self.assertEqual([r["run_id"] for r in rows], [run_a])

    def test_query_rejects_non_select(self):
        with self.assertRaises(SystemExit):
            cli.query(["--sql", "DELETE FROM runs", "--db", str(self.db)])

    def test_query_sql_read_only(self):
        run_a = self._populate()
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli.query(["--sql", "SELECT run_id, verdict FROM runs",
                              "--db", str(self.db)])
        self.assertEqual(code, 0)
        rows = [json.loads(x) for x in buf.getvalue().splitlines()]
        self.assertEqual(rows[0]["run_id"], run_a)
        self.assertEqual(rows[0]["verdict"], "valid")


class TestCliCompare(CliBase):

    def test_paired_compare_and_gate(self):
        _, run_a = self.run_two(500.0, "a")
        _, run_b = self.run_two(400.0, "b")
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli.compare([run_a, run_b, "--db", str(self.db)])
        self.assertEqual(code, 0)
        doc = json.loads(buf.getvalue())
        self.assertGreaterEqual(doc["paired_cells"], 1)
        self.assertGreater(doc["paired_delta_pct_mean"], 0.0)
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli.compare([run_a, run_b, "--gate",
                                "--db", str(self.db)])
        self.assertEqual(code, 0)
        doc = json.loads(buf.getvalue())
        self.assertEqual(doc["decision"], "promote")

    def test_compare_missing_run_fails(self):
        _, run_a = self.run_two(500.0, "a")
        with self.assertRaises(SystemExit):
            cli.compare([run_a, "ladder.no-such-run", "--db",
                         str(self.db)])

    def test_compare_output_target_mismatch_fails(self):
        _, run_a = self.run_two(500.0, "a")
        run_b_blob = self.run_cli(
            ["--class", "ladder", "--contexts", "512",
             "--cache", "cold,warm-prefix", "--output-target", "128",
             "--db", str(self.db), "--out-dir", str(self.out_dir / "b")])[1]
        run_b = json.loads(run_b_blob)["run_id"]
        with self.assertRaises(SystemExit) as ctx:
            cli.compare([run_a, run_b, "--db", str(self.db)])
        self.assertIn("output_target", str(ctx.exception))

    def test_dry_run_extended_profile_adds_128k(self):
        code, blob = self.run_cli(["--class", "ladder", "--dry-run",
                                   "--profile", "extended",
                                   "--db", str(self.db),
                                   "--out-dir", str(self.out_dir)])
        self.assertEqual(code, 0)
        doc, _rest = json.JSONDecoder().raw_decode(blob)
        self.assertIn("128k", doc["contexts"])
        self.assertEqual(doc["profile"], "extended")

    # -- repetition evidence: what a paired comparison may claim ----------

    def _run_cold(self, decode_ms, *, purpose=None, reps=None, tag="x"):
        self.fake = FakeTarget(decode_ms=decode_ms)
        argv = ["--class", "ladder", "--contexts", "512", "--cache", "cold",
                "--db", str(self.db), "--out-dir", str(self.out_dir / tag)]
        if purpose:
            argv += ["--purpose", purpose]
        if reps:
            argv += ["--reps", str(reps)]
        return json.loads(self.run_cli(argv)[1])["run_id"]

    def _compare(self, run_a, run_b, *extra):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli.compare([run_a, run_b, "--db", str(self.db), *extra])
        return code, json.loads(buf.getvalue())

    def test_one_rep_screen_pair_reports_deltas_without_inference(self):
        # A 1-rep screen is a legitimate plan but not evidence of a gain: it
        # ranks, and the inferential claims are withheld (§2 rules 4 and 10).
        run_a = self._run_cold(500.0, purpose="screen", reps=1, tag="s1")
        run_b = self._run_cold(250.0, purpose="screen", reps=1, tag="s2")
        code, doc = self._compare(run_a, run_b, "--gate")
        self.assertEqual(code, 0)
        self.assertEqual(doc["decision"], "screen-only (rank)")
        self.assertEqual(doc["screen_runs"], sorted([run_a, run_b]))
        self.assertFalse(doc["reps"]["inferential"])
        self.assertEqual(doc["reps"]["paired_reps_min"], 1)
        # not assessable from one rep, so nothing is claimed either way
        self.assertIsNone(doc["would_meet_margin"])
        self.assertIsNone(doc["bootstrap_ci_pct"])
        self.assertIsNone(doc["paired_se"])
        self.assertIsNone(doc["z"])
        self.assertIsNone(doc["wins"])
        self.assertIsNone(doc["binomial_p"])
        # what it did measure stays on the record, plainly labeled
        self.assertGreater(doc["paired_delta_pct_mean"], 0.0)
        self.assertIn("min_reps_per_arm", doc["descriptive_only"])

    def test_confirm_pair_below_the_class_minimum_is_descriptive(self):
        # Both sides planned as 4-rep confirm runs; a contention failure
        # leaves one valid paired rep per group, so the promotion claim is
        # withheld even though both purposes are promotable.
        run_a = self._run_cold(500.0, purpose="baseline", tag="f1")
        run_b = self._run_cold(250.0, purpose="candidate", tag="f2")
        store = open_store(self.db)
        try:
            store.conn.execute(
                "UPDATE cells SET verdict='invalid', "
                "invalid_reason='contention (test)' WHERE run_id=? "
                "AND rep_index > 1", [run_b])
            store.conn.commit()
        finally:
            store.close()
        _, doc = self._compare(run_a, run_b, "--gate")
        self.assertEqual(doc["decision"],
                         "insufficient reps (descriptive only)")
        self.assertFalse(doc["reps"]["inferential"])
        self.assertEqual(doc["paired_cells"], 1)
        self.assertIsNone(doc["bootstrap_ci_pct"])
        self.assertGreater(doc["paired_delta_pct_mean"], 0.0)

    def test_four_rep_screen_is_evidence_but_still_cannot_promote(self):
        # Purpose, not repetition count, is what bars the promotion here: the
        # measurement is thick enough to quote as a ranked number.
        run_a = self._run_cold(500.0, purpose="baseline", tag="b4")
        run_b = self._run_cold(250.0, purpose="screen", tag="s4")
        _, doc = self._compare(run_a, run_b, "--gate")
        self.assertTrue(doc["reps"]["inferential"])
        self.assertIsNotNone(doc["bootstrap_ci_pct"])
        self.assertEqual(doc["decision"], "screen-only (rank)")
        self.assertIs(doc["would_meet_margin"], True)
        self.assertEqual(doc["screen_runs"], [run_b])

    def test_screen_on_the_baseline_side_also_blocks_promotion(self):
        run_a = self._run_cold(250.0, purpose="screen", tag="s0")
        run_b = self._run_cold(500.0, purpose="baseline", tag="b0")
        _, doc = self._compare(run_a, run_b, "--gate")
        self.assertEqual(doc["decision"], "screen-only (rank)")
        self.assertEqual(doc["screen_runs"], [run_a])


class TestCliDoctor(CliBase):

    def test_doctor_last(self):
        _, run_a = self.run_two(500.0, "a")
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli.doctor(["--last", "--db", str(self.db)])
        doc = json.loads(buf.getvalue())
        self.assertEqual(doc["run_id"], run_a)
        self.assertIn(code, (0, 3))

    def test_doctor_requires_selector(self):
        with self.assertRaises(SystemExit):
            cli.doctor(["--db", str(self.db)])

    def test_doctor_missing_run(self):
        with self.assertRaises(RunNotFound):
            audit_run(open_store(self.db), "no-such-run")


class TestCliMain(CliBase):

    def test_main_dispatch_query(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli.main(["query", "--preset", "runs",
                             "--db", str(self.db)])
        self.assertEqual(code, 0)

    def test_main_dispatch_unknown(self):
        with self.assertRaises(SystemExit):
            cli.main(["frobnicate"])


if __name__ == "__main__":
    unittest.main()


class TestCliDryRunAndOptions(CliBase):

    def setUp(self):
        super().setUp()
        # The tmp corpus carries only the docqa tier; spec-decode plans the
        # specmix kinds by default.
        kinds = mock.patch(
            "benchlib.workloads.spec_decode.DEFAULT_CONTENT_KINDS",
            ["docqa"])
        kinds.start()
        self.addCleanup(kinds.stop)

    def test_dry_run_plans_every_store_backed_class_without_writing(self):
        # These classes used to load fixtures from the store before any
        # dry-run check (AttributeError on None) and had no plan-only path.
        for wclass, extra in (("concurrency", ["--concurrency", "1,2"]),
                              ("spec-decode", ["--arm", "mtp"]),
                              ("quality-gate", []),
                              ("compaction", [])):
            with self.subTest(wclass=wclass):
                self.fake.sent = []
                code, blob = self.run_cli(
                    ["--class", wclass, "--dry-run", "--contexts", "512",
                     "--db", str(self.db), "--out-dir", str(self.out_dir),
                     *extra])
                self.assertEqual(code, 0)
                doc, _rest = json.JSONDecoder().raw_decode(blob)
                self.assertTrue(doc["dry_run"])
                self.assertEqual(doc["workload"], wclass)
                self.assertTrue(doc["cells"])
                self.assertEqual(getattr(self.fake, "sent", []), [])
                self.assertFalse(self.db.exists())
                self.assertFalse(self.out_dir.exists())

    def test_arm_model_and_thinking_policy_reach_the_workload(self):
        code, blob = self.run_cli(
            ["--class", "spec-decode", "--dry-run", "--contexts", "512",
             "--arm", "mtp", "--db", str(self.db),
             "--out-dir", str(self.out_dir)])
        doc, _rest = json.JSONDecoder().raw_decode(blob)
        self.assertEqual(doc["arms"], ["mtp"])
        self.assertEqual({c["arm"] for c in doc["cells"]}, {"mtp"})
        code, blob = self.run_cli(
            ["--class", "quality-gate", "--dry-run", "--contexts", "512",
             "--model", "qwen3.8-27b", "--thinking-policy", "instruct",
             "--db", str(self.db), "--out-dir", str(self.out_dir)])
        doc, _rest = json.JSONDecoder().raw_decode(blob)
        self.assertEqual(doc["thinking_policy"]["class"], "instruct")

    def test_dry_run_screen_may_plan_a_thin_lane(self):
        for reps in (1, 2):
            with self.subTest(reps=reps):
                code, blob = self.run_cli(
                    ["--class", "ladder", "--dry-run", "--contexts", "512",
                     "--cache", "cold", "--purpose", "screen",
                     "--reps", str(reps), "--db", str(self.db),
                     "--out-dir", str(self.out_dir)])
                self.assertEqual(code, 0)
                doc, _rest = json.JSONDecoder().raw_decode(blob)
                self.assertEqual(doc["reps"], reps)
                # cold warmup + one measured cell per rep
                self.assertEqual(len(doc["cells"]), reps + 1)
                self.assertFalse(doc["reps_policy"]["promotable"])
                self.assertFalse(doc["reps_policy"]["reaches_class_minimum"])
                self.assertEqual(doc["reps_policy"]["class_min_reps_per_arm"], 4)
                self.assertFalse(self.db.exists())

    def test_dry_run_rejects_confirm_reps_below_the_class_minimum(self):
        for purpose in ("baseline", "candidate"):
            for reps in (1, 2):
                with self.subTest(purpose=purpose, reps=reps):
                    err = io.StringIO()
                    with self.assertRaises(SystemExit) as ctx, \
                            redirect_stderr(err):
                        self.run_cli(
                            ["--class", "ladder", "--dry-run",
                             "--contexts", "512", "--purpose", purpose,
                             "--reps", str(reps), "--db", str(self.db),
                             "--out-dir", str(self.out_dir)])
                    self.assertEqual(ctx.exception.code, 2)
                    self.assertIn("min_reps_per_arm=4", err.getvalue())
                    self.assertFalse(self.db.exists())

    def test_dry_run_default_reps_stay_at_the_class_minimum(self):
        from benchlib.core import protocol
        minimum = protocol.WORKLOAD_CLASSES["ladder"].min_reps_per_arm
        code, blob = self.run_cli(["--class", "ladder", "--dry-run",
                                   "--contexts", "512", "--db", str(self.db),
                                   "--out-dir", str(self.out_dir)])
        doc, _rest = json.JSONDecoder().raw_decode(blob)
        self.assertEqual(code, 0)
        self.assertEqual(doc["reps"], minimum)
        self.assertTrue(doc["reps_policy"]["reaches_class_minimum"])
        self.assertTrue(doc["reps_policy"]["promotable"])
        # the screen profile is a screen: same default reps, never promotable
        code, blob = self.run_cli(["--class", "ladder", "--dry-run",
                                   "--profile", "screen", "--contexts", "512",
                                   "--content-kinds", "docqa",
                                   "--db", str(self.db),
                                   "--out-dir", str(self.out_dir)])
        doc, _rest = json.JSONDecoder().raw_decode(blob)
        self.assertEqual(code, 0)
        self.assertEqual(doc["purpose"], "screen")
        self.assertEqual(doc["reps"], minimum)
        self.assertFalse(doc["reps_policy"]["promotable"])


if __name__ == "__main__":
    unittest.main()
