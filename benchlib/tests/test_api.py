"""The Python API: open_target, run_workload, compare_runs, audit_run."""
from __future__ import annotations

import unittest

import benchlib
from benchlib.adapters.openai import OpenAITarget
from benchlib.tests.test_cli import CliBase
from benchlib.tests.test_workload_ladder import FakeTarget


class TestApi(CliBase):

    def _run(self, decode_ms, **kw):
        return benchlib.run_workload("ladder", FakeTarget(decode_ms=decode_ms),
                                     db=str(self.db), contexts=["512"],
                                     out_dir=str(self.out_dir), **kw)

    def test_run_compare_audit(self):
        a = self._run(500.0, purpose="baseline")
        b = self._run(400.0, purpose="candidate")
        self.assertEqual((a.verdict, b.verdict), ("valid", "valid"))
        self.assertTrue(a.run_id.startswith("ladder."))
        store = benchlib.open_store(str(self.db))
        try:
            doc = benchlib.compare_runs(store, a.run_id, b.run_id, gate=True)
            self.assertEqual(doc["decision"], "promote")
            self.assertIsInstance(benchlib.audit_run(store, a.run_id), list)
            with self.assertRaises(benchlib.RunNotFound):
                benchlib.audit_run(store, "no-such-run")
            with self.assertRaises(benchlib.CompareError):
                benchlib.compare_runs(store, a.run_id, "no-such-run")
        finally:
            store.close()

    def test_options_object(self):
        opts = benchlib.RunOptions(contexts=["512"], out_dir=str(self.out_dir))
        run = benchlib.run_workload("ladder", FakeTarget(), db=str(self.db), options=opts)
        self.assertEqual(run.verdict, "valid")

    def test_dry_run_writes_nothing(self):
        run = benchlib.run_workload("ladder", FakeTarget(), db=str(self.db),
                                    contexts=["512"], dry_run=True)
        self.assertEqual(run.verdict, "not-run")
        self.assertFalse(self.db.exists())

    def test_open_target(self):
        t = benchlib.open_target("openai", url="http://127.0.0.1:9", model="m")
        self.assertIsInstance(t, OpenAITarget)
        with self.assertRaises(ValueError):
            benchlib.open_target("no-such-target")


if __name__ == "__main__":
    unittest.main()
