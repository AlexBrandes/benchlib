"""Offline unit tests for benchlib.core.host (generic behavior)."""
import json
import os
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from benchlib.core import host as hostmod


class HostEnv(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        env = {k: v for k, v in os.environ.items()
               if k not in ("BENCHLIB_HOST_ID", "BENCHLIB_CMP_HOST")}
        env["BENCHLIB_RUNTIME"] = str(self.tmp)
        self._env = mock.patch.dict(os.environ, env, clear=True)
        self._env.start()
        self.addCleanup(self._env.stop)

    def write_hosts(self, doc):
        (self.tmp / "hosts.json").write_text(json.dumps(doc))


class TestRegistry(HostEnv):
    def test_hosts_file_entries_are_registered(self):
        self.write_hosts({"rig-a": {"platform": "linux", "gpu": "2x RTX 4090",
                                    "memory_gb": 64}})
        h = hostmod.registry()["rig-a"]
        self.assertEqual(h.host_id, "rig-a")
        self.assertEqual(h.gpu, "2x RTX 4090")

    def test_forced_host_id(self):
        self.write_hosts({"rig-a": {"platform": "linux", "memory_gb": 64}})
        os.environ["BENCHLIB_HOST_ID"] = "rig-a"
        h = hostmod.detect_host()
        self.assertEqual(h.host_id, "rig-a")
        self.assertIsNotNone(h.os_build)

    def test_unknown_forced_id_raises(self):
        os.environ["BENCHLIB_HOST_ID"] = "nonexistent-box"
        with self.assertRaises(KeyError):
            hostmod.detect_host()


class TestLocalHost(HostEnv):
    def test_local_host_is_stable_and_described(self):
        a, b = hostmod.local_host(), hostmod.local_host()
        self.assertEqual(a.host_id, b.host_id)
        self.assertTrue(a.host_id.startswith("local-"))
        self.assertTrue(a.extra["detected"])
        self.assertIsNotNone(a.platform)

    def test_detect_falls_back_to_local_host(self):
        with mock.patch("benchlib.plugins.loaded", return_value=[]):
            self.assertEqual(hostmod.detect_host().host_id,
                             hostmod.local_host().host_id)

    def test_plugin_detect_host_wins_over_local(self):
        plugin = types.SimpleNamespace(
            detect_host=lambda env: hostmod.HostIdentity(host_id="lab-box"))
        with mock.patch("benchlib.plugins.loaded", return_value=[plugin]):
            self.assertEqual(hostmod.detect_host().host_id, "lab-box")


class TestMakeRunHost(HostEnv):
    def _run(self, target):
        from benchlib.workloads.runner import make_run
        args = types.SimpleNamespace(host_id=None, model_id=None,
                                     purpose="baseline",
                                     decision_margin=None)
        return make_run(
            "ladder", target, args, arms=["measure"],
            cache_states=["cold"], context_buckets=["4k"], concurrency=1,
            temperature=0.0, seed=7, corpus_id="default",
            fixtures_used=[])

    def test_unregistered_declared_host_is_recorded(self):
        class FakeHostTarget:
            host_id = "test"
            engine = None
            model_id = "fake-model"
        run = self._run(FakeHostTarget())
        self.assertEqual(run.host.host_id, "test")
        self.assertIn("host-id-unregistered:test", run.notes)

    def test_registry_host_stays_exact(self):
        self.write_hosts({"rig-a": {"platform": "linux", "memory_gb": 64}})

        class RegistryHostTarget:
            host_id = "rig-a"
            engine = None
            model_id = "fake-model"
        run = self._run(RegistryHostTarget())
        self.assertEqual(run.host.host_id, "rig-a")
        self.assertEqual(run.host.memory_gb, 64)
        self.assertFalse(
            any(n.startswith("host-id-unregistered") for n in run.notes))


if __name__ == "__main__":
    unittest.main()
