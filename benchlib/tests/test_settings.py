"""Offline unit tests for benchlib.core.settings + automatic capture wiring."""
from __future__ import annotations

import io
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from benchlib import cli
from benchlib.core.doctor import RunNotFound, audit_run
from benchlib.core import settings as settings_mod
from benchlib.core import store as store_mod
from benchlib.core.model import Run
from benchlib.workloads.runner import make_run

QWEN38_ARGS = [
    "--model", "/srv/models/ddalcu/Qwen3.8-Flash-Next-MLX-Serve-4bit",
    "--serve", "--host", "127.0.0.1", "--ctx-size", "262144",
    "--prefix-cache-disk", "40GB", "--port", "11241", "--no-safety",
    "--mtp", "--no-warmup-eager", "--no-pld", "--mtp-depth", "3",
    "--metrics",
]

DS4_DFLASH_ARGS = [
    "-m", "/srv/models/DeepSeek-V4-Flash.gguf",
    "--mtp", "--mtp-model", "/models/draft.gguf", "--mtp-draft", "5",
    "--mtp-margin", "3.0", "--dflash", "/models/DeepSeek-V4-Flash-DFlash-Q8.gguf",
    "--dspark", "--kv-disk-dir", "/tmp/kv", "-c", "131072",
]


class TestParseLaunchArgs(unittest.TestCase):

    def test_qwen38_mtp_depth(self):
        out = settings_mod.parse_launch_args(QWEN38_ARGS)
        self.assertEqual(out["mtp"], True)
        self.assertEqual(out["mtp-depth"], 3)
        self.assertEqual(out["no-pld"], True)
        self.assertEqual(out["ctx-size"], 262144)
        self.assertNotIn("host", out)
        self.assertNotIn("port", out)
        spec = settings_mod.derive_spec(out)
        self.assertEqual(spec["mtp"], True)
        self.assertEqual(spec["mtp_depth"], 3)
        self.assertEqual(spec["pld_disabled"], True)
        self.assertEqual(settings_mod.spec_arms_from(out), ["mtp"])

    def test_ds4_dflash_draft5(self):
        out = settings_mod.parse_launch_args(DS4_DFLASH_ARGS)
        self.assertEqual(out["mtp-draft"], 5)
        self.assertEqual(out["dflash"],
                         "/models/DeepSeek-V4-Flash-DFlash-Q8.gguf")
        self.assertEqual(out["kv-disk-dir"], "/tmp/kv")
        self.assertEqual(settings_mod.spec_arms_from(out),
                         ["dflash", "dspark", "mtp"])
        spec = settings_mod.derive_spec(out)
        self.assertEqual(spec["mtp_draft_tokens"], 5)
        self.assertEqual(spec["mtp_margin"], 3.0)
        self.assertEqual(spec["dspark"], True)

    def test_string_form_and_repeats(self):
        out = settings_mod.parse_launch_args(
            "--mtp --mtp-draft 5 --kv-disk-dir /a /b --mtp-draft 7")
        self.assertEqual(out["mtp-draft"], 7)
        self.assertEqual(out["kv-disk-dir"], "/a")
        self.assertEqual(out["mtp"], True)

    def test_flag_equals_form(self):
        out = settings_mod.parse_launch_args(
            ["--mtp-draft=5", "--dflash=/x.gguf", "--mtp"])
        self.assertEqual(out["mtp-draft"], 5)
        self.assertEqual(out["dflash"], "/x.gguf")

    def test_vllm_speculative_config(self):
        out = settings_mod.parse_launch_args([
            '--speculative-config={"method":"mtp","num_speculative_tokens":5}',
            "-cc.cudagraph_mode=NONE",
        ])
        self.assertEqual(settings_mod.derive_spec(out), {
            "method": "mtp", "num_speculative_tokens": 5})
        self.assertEqual(settings_mod.spec_arms_from(out), ["mtp"])
        self.assertEqual(out["cc.cudagraph-mode"], "NONE")

    def test_explicit_pld_enable_and_disable_precedence(self):
        self.assertEqual(settings_mod.spec_arms_from({"pld": True}), ["pld"])
        self.assertEqual(settings_mod.spec_arms_from(
            {"pld": True, "no-pld": True}, engine="mlx-serve"), [])
        self.assertEqual(settings_mod.spec_arms_from({"pld": False}), [])


class TestProcessArgs(unittest.TestCase):

    def test_lsof_ps_pipeline(self):
        def runner(cmd):
            if cmd[0] == "lsof":
                return ("COMMAND  PID\n"
                        "ds4-serv 4242 alex 12u IPv4 0x1 0x2 "
                        "TCP 127.0.0.1:8095-> (LISTEN)\n")
            assert cmd[:2] == ["ps", "-o"]
            return ("-m /models/ds4.gguf --mtp --dflash /x.gguf "
                    "--mtp-draft 5 --kv-disk-dir /tmp/kv --host 127.0.0.1 "
                    "--port 8095")

        got = settings_mod.process_args_for_url(
            "http://127.0.0.1:8095", runner=runner)
        self.assertIsNotNone(got)
        settings, source = got
        self.assertEqual(source, "process-args:ps")
        self.assertEqual(settings["spec"]["mtp_draft_tokens"], 5)
        self.assertEqual(settings["spec_arms"], ["dflash", "mtp"])

    def test_no_listener_none(self):
        got = settings_mod.process_args_for_url(
            "http://127.0.0.1:1", runner=lambda cmd: "")
        self.assertIsNone(got)


class FakeCfgTarget:
    name = "fake"
    model_id = "fake-model"
    host_id = None

    def __init__(self, settings, source="fake-source", raise_exc=None):
        self._settings = settings
        self._source = source
        self._raise = raise_exc

    def settings_receipt(self):
        if self._raise is not None:
            raise self._raise
        return self._settings, self._source

    def close(self):
        pass


class TestHarvest(unittest.TestCase):

    def test_tuple_receipt_used(self):
        settings, source = settings_mod.harvest_settings(
            FakeCfgTarget({"mtp": True}, "test-src"))
        self.assertEqual(settings, {"mtp": True})
        self.assertEqual(source, "test-src")
    def test_dict_receipt_target_source(self):
        class DictTarget:
            def settings_receipt(self):
                return {"mtp": True}
            def close(self):
                pass
        settings, source = settings_mod.harvest_settings(DictTarget())
        self.assertEqual(settings, {"mtp": True})
        self.assertEqual(source, "target")

    def test_missing_hook_unknown(self):
        settings, source = settings_mod.harvest_settings(object())
        self.assertIsNone(settings)
        self.assertEqual(source, "unknown")

    def test_error_degraded(self):
        settings, source = settings_mod.harvest_settings(
            FakeCfgTarget(None, raise_exc=RuntimeError("boom")))
        self.assertIsNone(settings)
        self.assertIn("error: RuntimeError: boom", source)


class TestMakeRunWiring(unittest.TestCase):

    def _args(self):
        return SimpleNamespace(out_dir=None, purpose="baseline",
                               model_id="fake", host_id=None,
                               detector=None, decision_margin=None)

    def test_settings_recorded_on_run(self):
        run = make_run("ladder", FakeCfgTarget({"args": {}, "spec_arms":
                                                  ["mtp"]}, "test-src"),
                       self._args(), arms=["a", "b"], cache_states=["cold"],
                       context_buckets=["4k"], concurrency=1,
                       temperature=0.0, seed=1, corpus_id="default",
                       fixtures_used=[], output_target=512)
        self.assertEqual(run.settings, {"args": {}, "spec_arms": ["mtp"]})
        self.assertEqual(run.settings_source, "test-src")
        self.assertNotIn("settings-missing", run.notes)

    def test_settings_missing_noted(self):
        run = make_run("ladder", object(), self._args(), arms=["a", "b"],
                       cache_states=["cold"], context_buckets=["4k"],
                       concurrency=1, temperature=0.0, seed=1,
                       corpus_id="default", fixtures_used=[],
                       output_target=512)
        self.assertIsNone(run.settings)
        self.assertEqual(run.settings_source, "unknown")
        self.assertIn("settings-missing", run.notes)

    def test_settings_error_recorded(self):
        run = make_run("ladder",
                       FakeCfgTarget(None, raise_exc=ValueError("no")),
                       self._args(), arms=["a", "b"], cache_states=["cold"],
                       context_buckets=["4k"], concurrency=1,
                       temperature=0.0, seed=1, corpus_id="default",
                       fixtures_used=[], output_target=512)
        self.assertIsNone(run.settings)
        self.assertIn("error: ValueError", run.settings_source)

    def test_artifact_identity_cannot_be_reused_for_another_target(self):
        from benchlib.core.model import HostIdentity, ModelIdentity
        target = FakeCfgTarget({})
        target.host_id = "host-b"
        target.host_identity = HostIdentity(host_id="host-a")
        kwargs = dict(arms=["measure"], cache_states=["cold"],
                      context_buckets=["4k"], concurrency=1, temperature=0.0,
                      seed=1, corpus_id="default", fixtures_used=[])
        with self.assertRaises(ValueError):
            make_run("ladder", target, self._args(), **kwargs)
        target.host_identity = HostIdentity(host_id="host-b")
        target.model_identity = ModelIdentity(
            requested_id="another-model", sha256="a" * 64)
        with self.assertRaises(ValueError):
            make_run("ladder", target, self._args(), **kwargs)

    def test_final_provenance_keeps_real_gaps_not_registered_manifest_gap(self):
        from benchlib.workloads.runner import begin_run, finish_run
        run = make_run(
            "ladder", FakeCfgTarget({}), self._args(), arms=["measure"],
            cache_states=["cold"], context_buckets=["4k"], concurrency=1,
            temperature=0.0, seed=1, corpus_id="default", fixtures_used=[])
        begin_run("ladder", run, self._args(), arms=["measure"],
                  plans=[], reps=1, seed=1)
        with tempfile.TemporaryDirectory() as td:
            store = store_mod.open_store(Path(td) / "bench.sqlite")
            try:
                finish_run(store, run, [], [])
                stored = store.query_runs()[0]
            finally:
                store.close()
        notes = stored["notes_json"]
        self.assertNotIn("provenance-missing:manifest_sha256", notes)
        self.assertIn("provenance-missing:model.sha256", notes)
        self.assertEqual(stored["provenance_completeness"], "partial")


class TestStoreMigration(unittest.TestCase):

    def _v2_store(self, path):
        conn = sqlite3.connect(str(path))
        conn.executescript("""
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE runs (
  run_id TEXT PRIMARY KEY, schema_version INTEGER NOT NULL,
  created_utc TEXT NOT NULL, purpose TEXT NOT NULL, host_id TEXT NOT NULL,
  host_json TEXT NOT NULL, model_json TEXT NOT NULL, engine_json TEXT NOT NULL,
  gateway_json TEXT NOT NULL, workload_json TEXT NOT NULL,
  decision_margin_json TEXT, manifest_sha256 TEXT, verdict TEXT NOT NULL,
  provenance_completeness TEXT NOT NULL, receipt_path TEXT, dir_path TEXT,
  notes_json TEXT NOT NULL);
""")
        conn.execute("INSERT INTO meta VALUES ('schema_version', '2')")
        conn.execute(
            "INSERT INTO runs VALUES ('r-old', 2, '2026-01-01', 'baseline',"
            " 'h', '{}', '{}', '{}', '{}', '{}', NULL, NULL, 'valid',"
            " 'partial', NULL, NULL, '[]')")
        conn.commit()
        conn.close()

    def test_v2_gains_settings_columns(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "bench.sqlite"
            self._v2_store(path)
            st = store_mod.open_store(path)
            cols = {r["name"] for r in st.conn.execute(
                "PRAGMA table_info(runs)")}
            self.assertIn("settings_json", cols)
            self.assertIn("settings_source", cols)
            meta = st.conn.execute(
                "SELECT value FROM meta WHERE key='schema_version'").fetchone()
            self.assertEqual(int(meta["value"]), store_mod.SCHEMA_VERSION)
            rows = st.query("SELECT run_id FROM runs")
            self.assertEqual(rows, [{"run_id": "r-old"}])
            # new runs with settings write + read back decoded
            run = Run(run_id="r-new", created_utc="2026-09-24T00:00:00Z",
                      purpose="baseline", verdict="valid",
                      provenance_completeness="partial",
                      settings={"spec_arms": ["mtp"]},
                      settings_source="test-src")
            st.write_run(run)
            got = st.query_runs()
            by_id = {r["run_id"]: r for r in got}
            self.assertEqual(by_id["r-new"]["settings_json"],
                             {"spec_arms": ["mtp"]})
            self.assertEqual(by_id["r-new"]["settings_source"], "test-src")
            self.assertEqual(by_id["r-new"]["schema_version"],
                             store_mod.SCHEMA_VERSION)
            st.close()

    def test_migration_idempotent(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "bench.sqlite"
            self._v2_store(path)
            st1 = store_mod.open_store(path)
            st1.close()
            st2 = store_mod.open_store(path)   # re-open: ALTERs must no-op
            cols = {r["name"] for r in st2.conn.execute(
                "PRAGMA table_info(runs)")}
            self.assertIn("settings_json", cols)
            st2.close()

    def test_newer_store_refused(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "bench.sqlite"
            conn = sqlite3.connect(str(path))
            conn.executescript(
                "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);")
            conn.execute("INSERT INTO meta VALUES ('schema_version', '99')")
            conn.commit()
            conn.close()
            with self.assertRaises(RuntimeError):
                store_mod.open_store(path)


class TestQueryAndDoctor(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.store = store_mod.open_store(Path(self._tmp.name) / "b.sqlite")
        run = Run(run_id="r-cfg", created_utc="2026-09-24T01:00:00Z",
                  purpose="baseline", verdict="valid",
                  provenance_completeness="partial",
                  settings={"args": {"mtp": True}, "spec_arms": ["mtp"]},
                  settings_source="test-src")
        self.store.write_run(run)
        run2 = Run(run_id="r-bare", created_utc="2026-09-24T02:00:00Z",
                   purpose="baseline", verdict="valid",
                   provenance_completeness="partial")
        self.store.write_run(run2)

    def tearDown(self):
        self.store.close()

    def test_query_preset_settings(self):
        buf = io.StringIO()
        from contextlib import redirect_stdout
        with redirect_stdout(buf):
            code = cli.query(["--preset", "settings",
                              "--db", str(self.store.path)])
        self.assertEqual(code, 0)
        rows = [json.loads(x) for x in buf.getvalue().splitlines()]
        by_id = {r["run_id"]: r for r in rows}
        self.assertEqual(by_id["r-cfg"]["settings"]["spec_arms"], ["mtp"])
        self.assertEqual(by_id["r-cfg"]["settings_source"], "test-src")
        self.assertIsNone(by_id["r-bare"]["settings"])

    def test_doctor_flags_missing_settings(self):
        findings = audit_run(self.store, "r-bare")
        self.assertTrue(any(f.startswith("settings: engine/launch config")
                            for f in findings))
        findings = audit_run(self.store, "r-cfg")
        self.assertFalse(any(f.startswith("settings: engine/launch config")
                             for f in findings))


if __name__ == "__main__":
    unittest.main()
