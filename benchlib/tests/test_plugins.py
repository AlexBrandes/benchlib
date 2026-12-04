"""Offline tests for benchlib.plugins and the CLI hooks it feeds."""
from __future__ import annotations

import io
import json
import os
import sys
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from benchlib import cli, plugins
from benchlib.tests.fakes import build_docqa_corpus
from benchlib.tests.test_workload_ladder import FakeTarget


def fake_plugin(**attrs):
    mod = types.ModuleType("benchlib_test_plugin")
    for k, v in attrs.items():
        setattr(mod, k, v)
    return mod


class PluginsBase(unittest.TestCase):
    def setUp(self):
        plugins.reset()
        self.addCleanup(plugins.reset)


class TestLoading(PluginsBase):
    def test_env_named_module_is_loaded(self):
        mod = fake_plugin(TARGETS={"lab-x": "benchlib.adapters.openai"})
        with mock.patch.dict(sys.modules, {"benchlib_test_plugin": mod}), \
                mock.patch.dict(os.environ, {"BENCHLIB_PLUGINS": "benchlib_test_plugin"}):
            self.assertIn(mod, plugins.loaded())
            self.assertEqual(plugins.targets()["lab-x"], "benchlib.adapters.openai")

    def test_builtin_targets_present(self):
        with mock.patch.object(plugins, "loaded", return_value=[]):
            table = plugins.targets()
        for name in ("openai", "llamacpp", "omlx", "mtplx", "mlxserve", "ds4"):
            self.assertIn(name, table)

    def test_first_returns_first_non_none(self):
        a = fake_plugin(forced_purpose=lambda args: None)
        b = fake_plugin(forced_purpose=lambda args: "screen")
        with mock.patch.object(plugins, "loaded", return_value=[a, b]):
            self.assertEqual(plugins.first("forced_purpose", None), "screen")
            self.assertEqual(plugins.first("missing", default=7), 7)

    def test_runtime_dir_hook(self):
        p = fake_plugin(default_runtime_dir=lambda: "/srv/bench")
        env = {k: v for k, v in os.environ.items() if k != "BENCHLIB_RUNTIME"}
        from benchlib.corpus.builder import default_runtime_dir
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch.object(plugins, "loaded", return_value=[p]):
            self.assertEqual(default_runtime_dir(), Path("/srv/bench"))
        with mock.patch.dict(os.environ, {**env, "XDG_DATA_HOME": "/xdg"}, clear=True), \
                mock.patch.object(plugins, "loaded", return_value=[]):
            self.assertEqual(default_runtime_dir(), Path("/xdg/benchlib"))


class TestAliases(PluginsBase):
    def test_workload_version_and_corpus_aliases(self):
        from benchlib.core import protocol
        from benchlib.corpus import builder
        from benchlib.workloads import resolve_class
        plugin = fake_plugin(WORKLOAD_ALIASES={"my-ladder": "ladder"},
                             VERSION_ALIASES={("ladder", "3-old"): "3"},
                             CORPUS_ALIASES={"my-corpus": "default"})
        with mock.patch.object(plugins, "loaded", return_value=[plugin]):
            self.assertEqual(protocol.canonical_workload("my-ladder"), "ladder")
            self.assertIs(resolve_class("my-ladder"), protocol.WORKLOAD_CLASSES["ladder"])
            self.assertEqual(protocol.workload_names("ladder"), ["ladder", "my-ladder"])
            self.assertEqual(protocol.canonical_version("my-ladder", "3-old"), "3")
            self.assertEqual(builder.corpus_names("default"), ["default", "my-corpus"])
            with TemporaryDirectory() as td:
                (Path(td) / "corpus" / "my-corpus").mkdir(parents=True)
                self.assertEqual(builder.corpus_root("default", td),
                                 Path(td) / "corpus" / "my-corpus")
        with mock.patch.object(plugins, "loaded", return_value=[]):
            self.assertEqual(protocol.canonical_workload("my-ladder"), "my-ladder")
            self.assertEqual(builder.corpus_names("default"), ["default"])


class TestCliHooks(PluginsBase):
    def setUp(self):
        super().setUp()
        td = TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.tmp = Path(td.name)
        build_docqa_corpus(self.tmp)
        env = mock.patch.dict(os.environ, {"BENCHLIB_RUNTIME": str(self.tmp)})
        env.start()
        self.addCleanup(env.stop)

    def test_plugin_options_reach_target_and_after_run(self):
        seen, after = {}, []

        def add(p):
            p.add_argument("--rack", default=None)

        def validate(args, p, target=None):
            if args.rack == "bad":
                p.error("bad rack")

        plugin = fake_plugin(
            TARGETS={"lab-x": "benchlib_test_target"},
            add_run_arguments=add, validate_run_args=validate,
            target_options=lambda args: {"rack": args.rack},
            forced_purpose=lambda args: "screen" if args.target == "lab-x" else None,
            after_run=lambda args, result: after.append(result.purpose))
        target_mod = fake_plugin(open_target=lambda **kw: (seen.update(kw), FakeTarget())[1])
        with mock.patch.object(plugins, "loaded", return_value=[plugin]), \
                mock.patch.dict(sys.modules, {"benchlib_test_target": target_mod}), \
                redirect_stdout(io.StringIO()) as out:
            code = cli.run(["--class", "ladder", "--dry-run", "--target", "lab-x",
                            "--rack", "r7", "--db", str(self.tmp / "b.sqlite"),
                            "--out-dir", str(self.tmp / "runs")])
        self.assertEqual(code, 0)
        self.assertEqual(seen["rack"], "r7")
        self.assertEqual(after, ["screen"])
        self.assertIn('"purpose": "screen"', out.getvalue())
        with mock.patch.object(plugins, "loaded", return_value=[plugin]), \
                redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
            cli.run(["--target", "lab-x", "--rack", "bad", "--dry-run"])

    def test_openai_options_rejected_for_other_targets(self):
        with mock.patch.object(plugins, "loaded", return_value=[]), \
                mock.patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
            cli.run(["--target", "llamacpp", "--timing-mode", "client-mono", "--dry-run"])

    def test_url_reaches_every_target(self):
        seen = {}

        def resolve(name, **kw):
            seen.update(kw)
            return FakeTarget()
        with mock.patch.object(plugins, "loaded", return_value=[]), \
                mock.patch.object(cli, "_resolve_target", side_effect=resolve), \
                redirect_stdout(io.StringIO()):
            cli.run(["--class", "ladder", "--dry-run", "--target", "llamacpp",
                     "--url", "http://127.0.0.1:8081",
                     "--db", str(self.tmp / "b.sqlite"),
                     "--out-dir", str(self.tmp / "runs")])
        self.assertEqual(seen["url"], "http://127.0.0.1:8081")

    def test_default_target_is_openai_without_plugins(self):
        seen = {}

        def resolve(name, **kw):
            seen["name"] = name
            return FakeTarget()
        with mock.patch.object(plugins, "loaded", return_value=[]), \
                mock.patch.object(cli, "_resolve_target", side_effect=resolve), \
                redirect_stdout(io.StringIO()):
            cli.run(["--class", "ladder", "--dry-run",
                     "--db", str(self.tmp / "b.sqlite"),
                     "--out-dir", str(self.tmp / "runs")])
        self.assertEqual(seen["name"], "openai")


if __name__ == "__main__":
    unittest.main()
