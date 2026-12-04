"""`benchlib caveat`: accept a protocol-invalid run's cells, refuse hard failures
unless forced, and let caveated cells take part in `compare`."""
from __future__ import annotations

import io
import json
import sqlite3
import unittest
from contextlib import redirect_stdout

from benchlib import cli
from benchlib.tests.test_cli import CliBase
from benchlib.tests.test_workload_ladder import FakeTarget


class NoisyTarget(FakeTarget):
    """Another model server shows up in every rep window (a soft failure)."""

    def contention_receipt(self):
        return {"quiet": False, "peer_processes": [4242]}


class TestCaveat(CliBase):

    def _run(self, target, tag):
        self.fake = target
        code, blob = self.run_cli(["--class", "ladder", "--contexts", "512",
                                   "--cache", "cold,warm-prefix", "--db", str(self.db),
                                   "--out-dir", str(self.out_dir / tag)])
        return code, json.loads(blob)["run_id"]

    def _cmd(self, fn, argv):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = fn(argv + ["--db", str(self.db)])
        return code, json.loads(buf.getvalue())

    def _invalid_cells(self, run_id):
        with sqlite3.connect(self.db) as conn:
            return conn.execute(
                "SELECT cell_id, invalid_reason FROM cells WHERE run_id=? AND "
                "verdict='invalid' AND is_warmup=0", (run_id,)).fetchall()

    def test_soft_failures_are_overridden_and_compared(self):
        code_a, run_a = self._run(FakeTarget(decode_ms=500.0), "a")
        code_b, run_b = self._run(NoisyTarget(decode_ms=400.0), "b")
        self.assertEqual((code_a, code_b), (0, 2))
        invalid = self._invalid_cells(run_b)
        self.assertTrue(invalid)
        self.assertTrue(all("contention" in r for _, r in invalid))

        with self.assertRaises(SystemExit) as ctx, redirect_stdout(io.StringIO()):
            cli.compare([run_a, run_b, "--db", str(self.db)])
        self.assertIn("no paired cells", str(ctx.exception.code))

        code, out = self._cmd(cli.caveat, [run_b, "--reason", "known idle peer",
                                           "--author", "test"])
        self.assertEqual(code, 0)
        self.assertEqual(self._invalid_cells(run_b), [])

        code, after = self._cmd(cli.compare, [run_a, run_b, "--gate"])
        self.assertEqual(code, 0)
        self.assertGreaterEqual(after["paired_cells"], 1)
        self.assertGreater(after["paired_delta_pct_mean"], 0.0)

    def test_hard_failures_need_force(self):
        _, run_b = self._run(NoisyTarget(), "b")
        cell_id = self._invalid_cells(run_b)[0][0]
        with sqlite3.connect(self.db) as conn:
            conn.execute("UPDATE cells SET invalid_reason='HTTP 500 from engine' "
                         "WHERE run_id=? AND cell_id=?", (run_b, cell_id))
        code, out = self._cmd(cli.caveat, [run_b, "--reason", "r"])
        self.assertEqual(code, 2)
        self.assertIn("refused", out)
        self.assertIn(cell_id, json.dumps(out["cells"]))
        self.assertTrue(self._invalid_cells(run_b))

        code, _ = self._cmd(cli.caveat, [run_b, "--reason", "r", "--force"])
        self.assertEqual(code, 0)
        self.assertEqual(self._invalid_cells(run_b), [])

    def test_selected_cells_only(self):
        _, run_b = self._run(NoisyTarget(), "b")
        cells = [c for c, _ in self._invalid_cells(run_b)]
        code, _ = self._cmd(cli.caveat, [run_b, "--reason", "r", "--cells", cells[0]])
        self.assertEqual(code, 0)
        self.assertEqual(sorted(c for c, _ in self._invalid_cells(run_b)),
                         sorted(cells[1:]))

    def test_nothing_to_override(self):
        _, run_a = self._run(FakeTarget(), "a")
        code, out = self._cmd(cli.caveat, [run_a, "--reason", "r"])
        self.assertEqual(code, 2)
        self.assertIn("no invalid measured cells", out["error"])


if __name__ == "__main__":
    unittest.main()
