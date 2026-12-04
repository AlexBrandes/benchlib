"""Offline unit tests for benchlib.core.contention (stubbed ps)."""
import os
import tempfile
import unittest

from benchlib.core import contention
from benchlib.core.contention import (ContentionReceipt, _cputime_to_seconds,
                                      local_detector,
                                      memory_priced_skip)

_PS_STUB = """#!/bin/sh
d=$(dirname "$0")
if [ ! -f "$d/counter" ]; then echo 0 > "$d/counter"; fi
n=$(cat "$d/counter")
echo $((n+1)) > "$d/counter"
if [ "$n" = "0" ]; then
  printf '  4242  1:00.00  /usr/local/bin/mtplx-serve\\n    77  0:01.00  /bin/ls\\n'
else
  printf '  4242  1:01.50  /usr/local/bin/mtplx-serve\\n'
fi
"""

_PS_STUB_QUIET = """#!/bin/sh
printf '    77  0:01.00  /bin/ls\\n    78  0:02.00  /usr/sbin/syslogd\\n'
"""

#: Engine (100) + its child (101) on the benchmarked port; 200 is a foreign server.
_PS_TREE_STUB = """#!/bin/sh
printf '  100  1  0:10.00  /usr/bin/mlx-serve\\n  101  100  0:05.00  /usr/bin/mlx-serve\\n  200  1  0:02.00  /usr/bin/mtplx-serve\\n'
"""

#: oMLX-style stack: .app supervisor (90) -> listening server (100) -> child (101).
_PS_APP_STACK_STUB = """#!/bin/sh
printf '   90   1  0:01.00  /Applications/oMLX.app/Contents/MacOS/oMLX\\n  100  90  0:10.00  /usr/bin/omlx-server\\n  101 100  0:05.00  /usr/bin/omlx-server\\n  200   1  0:02.00  /usr/bin/mtplx-serve\\n'
"""

_LSOF_STUB = """#!/bin/sh
printf '100\\n'
"""

_LSOF_STUB_NONE = """#!/bin/sh
exit 1
"""


class TestCputimeParsing(unittest.TestCase):
    def test_formats(self):
        self.assertAlmostEqual(_cputime_to_seconds("12.34"), 12.34)
        self.assertAlmostEqual(_cputime_to_seconds("1:23.45"), 83.45)
        self.assertAlmostEqual(_cputime_to_seconds("1:02:03"), 3723.0)
        self.assertIsNone(_cputime_to_seconds(""))
        self.assertIsNone(_cputime_to_seconds("junk"))


class TestMacDetector(unittest.TestCase):
    def _stub(self, body):
        d = tempfile.mkdtemp()
        path = os.path.join(d, "ps")
        with open(path, "w") as fp:
            fp.write(body)
        os.chmod(path, 0o755)
        return path

    def test_foreign_burner_detected(self):
        ps = self._stub(_PS_STUB)
        r = local_detector(ours=(), window_s=0.01, ps_bin=ps,
                         sleep=lambda s: None)
        self.assertEqual(r.peer_processes, [4242])       # /bin/ls not a model server
        self.assertAlmostEqual(r.cpu_seconds_delta, 1.5)  # 1:00.00 -> 1:01.50
        self.assertFalse(r.quiet)
        self.assertEqual(r.source, "local-ps-cputime")

    def test_quiet_when_no_model_peers(self):
        ps = self._stub(_PS_STUB_QUIET)
        r = local_detector(ours=(), window_s=0.01, ps_bin=ps, sleep=lambda s: None)
        self.assertEqual(r.peer_processes, [])
        self.assertTrue(r.quiet)

    def test_own_pids_excluded(self):
        ps = self._stub(_PS_STUB)
        r = local_detector(ours=(4242,), window_s=0.01, ps_bin=ps,
                         sleep=lambda s: None)
        self.assertEqual(r.peer_processes, [])
        self.assertTrue(r.quiet)

    def test_env_override(self):
        ps = self._stub(_PS_STUB_QUIET)
        old = os.environ.get("BENCHLIB_PS_BIN")
        os.environ["BENCHLIB_PS_BIN"] = ps
        try:
            r = local_detector(window_s=0.01, sleep=lambda s: None)
            self.assertTrue(r.quiet)
        finally:
            if old is None:
                del os.environ["BENCHLIB_PS_BIN"]
            else:
                os.environ["BENCHLIB_PS_BIN"] = old


class TestMemoryPricedSkip(unittest.TestCase):
    def test_skip_when_estimate_exceeds_effective_budget(self):
        skip, receipt = memory_priced_skip(30.0, 100.0, 22.0)   # free is binding
        self.assertTrue(skip)
        self.assertEqual(receipt["effective_budget_gb"], 22.0)

    def test_run_when_fits(self):
        skip, receipt = memory_priced_skip(20.0, 100.0, 22.0)
        self.assertFalse(skip)
        self.assertEqual(receipt["cell_estimate_gb"], 20.0)

    def test_missing_input_raises(self):
        with self.assertRaises(ValueError):
            memory_priced_skip(None, 100.0, 50.0)

    def test_receipt_roundtrip(self):
        r = ContentionReceipt(peer_processes=["x"], quiet=False, source="s")
        d = r.to_dict()
        self.assertEqual(d["peer_processes"], ["x"])
        self.assertFalse(d["quiet"])
        self.assertEqual(d["source"], "s")


class TestServingStackExemption(unittest.TestCase):
    """The engine under benchmark must not count as its own contention.

    Regression: on a single-host Mac the measured serving stack (engine plus the
    gateway's tokenizer children) matches FOREIGN_MODEL_RE, so every gateway
    -target ladder cell failed the contention gate on its own infrastructure.
    """

    def _stub(self, name, body):
        path = os.path.join(tempfile.mkdtemp(), name)
        with open(path, "w") as fp:
            fp.write(body)
        os.chmod(path, 0o755)
        return path

    def test_ports_from_urls_and_bare_ports(self):
        self.assertEqual(contention.serving_stack_ports(
            ["http://127.0.0.1:8080", "http://127.0.0.1:11241/foo", 9000, "", None]),
            [8080, 11241, 9000])

    def test_stack_resolves_listener_and_children(self):
        ps = self._stub("ps", _PS_TREE_STUB)
        lsof = self._stub("lsof", _LSOF_STUB)
        pids = contention.serving_stack_pids(["http://127.0.0.1:11241"],
                                             ps_bin=ps, lsof_bin=lsof)
        self.assertEqual(pids, {100, 101})          # listener + its own children

    def test_unresolvable_port_exempts_nothing(self):
        ps = self._stub("ps", _PS_TREE_STUB)
        lsof = self._stub("lsof", _LSOF_STUB_NONE)   # nothing listening
        self.assertEqual(contention.serving_stack_pids(["http://127.0.0.1:11241"],
                                                       ps_bin=ps, lsof_bin=lsof),
                         set())

    def test_exempted_stack_is_quiet(self):
        ps = self._stub("ps", _PS_TREE_STUB)
        r = local_detector(window_s=0.01, sleep=lambda s: None, ps_bin=ps,
                         exempt=(100, 101, 200))
        self.assertEqual(r.peer_processes, [])
        self.assertTrue(r.quiet)
        self.assertEqual(r.extra["exempt_pids"], [100, 101, 200])

    def test_foreign_server_still_fails_beside_exempt_stack(self):
        ps = self._stub("ps", _PS_TREE_STUB)
        lsof = self._stub("lsof", _LSOF_STUB)
        r = local_detector(window_s=0.01, sleep=lambda s: None, ps_bin=ps,
                         exempt=lambda: contention.serving_stack_pids(
                             ["http://127.0.0.1:11241"], ps_bin=ps, lsof_bin=lsof))
        self.assertEqual(r.peer_processes, [200])
        self.assertFalse(r.quiet)
        self.assertEqual(r.extra["exempt_pids"], [100, 101])

    def test_app_supervisor_of_listener_is_exempt(self):
        """Regression: measuring oMLX failed its own contention gate because the
        .app process supervising the listening server child counted as foreign."""
        ps = self._stub("ps", _PS_APP_STACK_STUB)
        lsof = self._stub("lsof", _LSOF_STUB)          # listener is 100
        self.assertEqual(
            contention.serving_stack_pids(["http://127.0.0.1:8000"],
                                          ps_bin=ps, lsof_bin=lsof),
            {90, 100, 101})

    def test_supervisor_exemption_still_flags_real_competitor(self):
        ps = self._stub("ps", _PS_APP_STACK_STUB)
        lsof = self._stub("lsof", _LSOF_STUB)
        r = local_detector(window_s=0.01, sleep=lambda s: None, ps_bin=ps,
                         exempt=lambda: contention.serving_stack_pids(
                             ["http://127.0.0.1:8000"], ps_bin=ps, lsof_bin=lsof))
        self.assertEqual(r.peer_processes, [200])      # init is never exempted
        self.assertFalse(r.quiet)
        self.assertEqual(r.extra["exempt_pids"], [90, 100, 101])

    def test_ps_binary_default_resolves_without_explicit_arg(self):
        """Regression: the live call passes no ps_bin, and the supervisor walk
        crashed on None instead of honoring BENCHLIB_PS_BIN like its siblings."""
        ps = self._stub("ps", _PS_APP_STACK_STUB)
        lsof = self._stub("lsof", _LSOF_STUB)
        os.environ["BENCHLIB_PS_BIN"] = ps
        try:
            self.assertEqual(
                contention.serving_stack_pids(["http://127.0.0.1:8000"],
                                              lsof_bin=lsof),
                {90, 100, 101})
        finally:
            os.environ.pop("BENCHLIB_PS_BIN", None)


if __name__ == "__main__":
    unittest.main()


class TestLinuxHelpers(unittest.TestCase):
    def test_proc_listener_pids(self):
        root = tempfile.mkdtemp()
        os.makedirs(os.path.join(root, "net"))
        with open(os.path.join(root, "net", "tcp"), "w") as fh:
            fh.write("  sl  local_address rem_address   st tx_queue rx_queue tr tm->when "
                     "retrnsmt   uid  timeout inode\n"
                     "   0: 0100007F:1F40 00000000:0000 0A 00000000:00000000 00:00000000 "
                     "00000000  1000        0 424242 1\n"
                     "   1: 0100007F:1F41 00000000:0000 01 00000000:00000000 00:00000000 "
                     "00000000  1000        0 515151 1\n")
        for pid, inode in (("77", "424242"), ("78", "515151")):
            os.makedirs(os.path.join(root, pid, "fd"))
            os.symlink(f"socket:[{inode}]", os.path.join(root, pid, "fd", "3"))
        self.assertEqual(contention._proc_listener_pids(8000, proc=root), {77})
        self.assertEqual(contention._proc_listener_pids(8001, proc=root), set())

    def test_container_pids_from_docker(self):
        d = tempfile.mkdtemp()
        stub = os.path.join(d, "docker")
        with open(stub, "w") as fh:
            fh.write('#!/bin/sh\nif [ "$1" = ps ]; then echo abc123; '
                     'else printf "PID\\n501\\n502\\n"; fi\n')
        os.chmod(stub, 0o755)
        self.assertEqual(contention.container_pids(8000, docker_bin=stub), {501, 502})
        self.assertEqual(contention.container_pids(8000, docker_bin=os.path.join(d, "none")),
                         set())

    def test_own_ancestry_covers_wrappers(self):
        chain = contention.own_ancestry()
        self.assertIn(os.getpid(), chain)
        self.assertIn(os.getppid(), chain)

    def test_own_process_is_never_a_peer(self):
        d = tempfile.mkdtemp()
        stub = os.path.join(d, "ps")
        with open(stub, "w") as fh:
            fh.write(f'#!/bin/sh\necho "{os.getpid()} 0:01.00 vllm-bench"\n')
        os.chmod(stub, 0o755)
        r = contention.local_detector(window_s=0.0, sleep=lambda s: None, ps_bin=stub)
        self.assertEqual(r.peer_processes, [])
        self.assertTrue(r.quiet)
