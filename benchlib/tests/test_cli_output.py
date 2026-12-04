"""CLI output: short text on a terminal, JSON for pipes or with --json; the
`corpus` and `fidelity` subcommands."""
from __future__ import annotations

import io
import json
import os
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from benchlib import cli
from benchlib.tests.test_cli import CliBase
from benchlib.tests.test_workload_ladder import FakeTarget


class Tty(io.StringIO):
    def isatty(self):
        return True


class OutputBase(CliBase):
    def call(self, fn, argv, tty=True):
        buf = Tty() if tty else io.StringIO()
        with mock.patch.object(cli, "_resolve_target", return_value=self.fake), \
                redirect_stdout(buf):
            code = fn(argv)
        return code, buf.getvalue()

    def two_runs(self):
        ids = []
        for tag, decode_ms in (("a", 500.0), ("b", 400.0)):
            self.fake = FakeTarget(decode_ms=decode_ms)
            _, out = self.call(cli.run, ["--class", "ladder", "--contexts", "512",
                                         "--db", str(self.db), "--out-dir",
                                         str(self.out_dir / tag), "--json"])
            ids.append(json.loads(out)["run_id"])
        return ids


class TestRunOutput(OutputBase):
    def test_terminal_summary(self):
        code, out = self.call(cli.run, ["--class", "ladder", "--contexts", "512",
                                        "--db", str(self.db), "--out-dir", str(self.out_dir)])
        self.assertEqual(code, 0)
        first = out.splitlines()[0]
        self.assertTrue(first.startswith("valid  ladder."), out)
        self.assertIn("receipt", out)
        with self.assertRaises(ValueError):
            json.loads(out)

    def test_json_flag_on_a_terminal(self):
        code, out = self.call(cli.run, ["--class", "ladder", "--contexts", "512", "--json",
                                        "--db", str(self.db), "--out-dir", str(self.out_dir)])
        self.assertEqual(json.loads(out)["verdict"], "valid")

    def test_pipe_gets_json(self):
        _, out = self.call(cli.run, ["--class", "ladder", "--contexts", "512",
                                     "--db", str(self.db), "--out-dir", str(self.out_dir)],
                           tty=False)
        self.assertEqual(json.loads(out)["verdict"], "valid")


class TestCompareDoctorQueryOutput(OutputBase):
    def test_compare_text_and_json(self):
        a, b = self.two_runs()
        code, out = self.call(cli.compare, [a, b, "--gate", "--db", str(self.db)])
        self.assertEqual(code, 0)
        self.assertTrue(out.startswith(f"promote  {a} -> {b}"), out)
        self.assertIn("mean delta +25.00%", out)
        self.assertIn("95% CI", out)
        _, out = self.call(cli.compare, [a, b, "--gate", "--json", "--db", str(self.db)])
        self.assertEqual(json.loads(out)["decision"], "promote")

    def test_doctor_checklist(self):
        a, _ = self.two_runs()
        code, out = self.call(cli.doctor, ["--run-id", a, "--db", str(self.db)])
        doc_code, doc = self.call(cli.doctor, ["--run-id", a, "--db", str(self.db), "--json"])
        self.assertEqual(code, doc_code)
        findings = json.loads(doc)["findings"]
        if findings:
            self.assertIn(f"{len(findings)} finding(s) for {a}", out)
            self.assertIn(f"  - {findings[0]}", out)
        else:
            self.assertTrue(out.startswith("OK"))

    def test_query_table(self):
        a, b = self.two_runs()
        code, out = self.call(cli.query, ["--sql", "SELECT run_id, verdict FROM runs "
                                          "ORDER BY run_id", "--db", str(self.db)])
        self.assertEqual(code, 0)
        lines = out.splitlines()
        self.assertEqual(lines[0].split(), ["run_id", "verdict"])
        self.assertTrue(set(lines[1]) <= {"-", " "})
        self.assertEqual(len(lines), 4)
        _, out = self.call(cli.query, ["--sql", "SELECT run_id FROM runs", "--json",
                                       "--db", str(self.db)])
        self.assertEqual(len([json.loads(x) for x in out.splitlines()]), 2)


class TestCorpusAndFidelityCommands(unittest.TestCase):
    def test_corpus_vision_build(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as td, \
                mock.patch.dict(os.environ, {"BENCHLIB_RUNTIME": td}), \
                redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(["corpus", "vision", "build"]), 0)
            self.assertTrue((Path(td) / "corpus" / "vision" / "manifest.json").exists())

    def test_corpus_usage(self):
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(cli.main(["corpus"]), 0)
        self.assertIn("seed", out.getvalue())
        with redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(["corpus", "nope"]), 2)

    def test_fidelity_dispatch(self):
        with mock.patch("benchlib.fidelity.__main__.main", return_value=0) as fid:
            self.assertEqual(cli.main(["fidelity", "report", "--spec", "x.json"]), 0)
        fid.assert_called_once_with(["report", "--spec", "x.json"])


if __name__ == "__main__":
    unittest.main()
