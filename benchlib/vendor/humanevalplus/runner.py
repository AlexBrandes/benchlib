# The MIT License
#
# Copyright (c) OpenAI (https://openai.com)
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
#
# Port of EvalPlus (Apache-2.0, https://github.com/evalplus/evalplus at
# 26d6d00bb1fd0fa37f39c99d5290da67891d1c5e): evalplus/eval/__init__.py
# (is_floats, unsafe_execute), evalplus/eval/utils.py (swallow_io, time_limit,
# create_tempdir, chdir, WriteOnlyStringIO, redirect_stdin,
# reliability_guard), evalplus/eval/_special_oracle.py (_poly) and
# evalplus/gen/util/__init__.py (trusted_exec). Local modifications are listed
# in SOURCE.md. This file is not imported by benchlib: it is copied into a
# sandbox-exec temp dir and run as a script by
# benchlib.workloads.evals_humanevalplus.
#
#   python -I -B runner.py groundtruth payload.json
#   python -I -B runner.py check payload.json
#
# Results are written to the real stdout as lines prefixed with the payload's
# marker; everything the executed code prints is swallowed (check) or ignored.

import builtins
import contextlib
import copy
import faulthandler
import io
import itertools
import json
import math
import os
import platform
import resource
import signal
import sys
import tempfile
import time

# ---------------------------------------------------------------------------
# typed JSON: exact Python values across the process boundary (EvalPlus uses
# pickle). list/str/int/float/bool/None are plain JSON (json keeps int vs
# float, and NaN/Infinity); every other type, and ints over 3,000 bits, is a
# tagged object.


def _key(x):
    return json.dumps(x, sort_keys=True)


def encode(x):
    t = type(x)
    if t is int and x.bit_length() > 3000:
        # json writes ints in decimal, which Python >= 3.11 refuses past 4,300
        # digits; hex is not limited.
        return {"__t": "int", "v": hex(x)}
    if x is None or t in (bool, int, float, str):
        return x
    if t is list:
        return [encode(i) for i in x]
    if t is tuple:
        return {"__t": "tuple", "v": [encode(i) for i in x]}
    # Sets and dicts are written in a canonical order so the encoding (and
    # the hash of the expected outputs) does not depend on hash seeds.
    if t is set or t is frozenset:
        return {"__t": t.__name__, "v": sorted((encode(i) for i in x), key=_key)}
    if t is dict:
        return {"__t": "dict", "v": sorted(([encode(k), encode(v)]
                                            for k, v in x.items()), key=_key)}
    if t is complex:
        return {"__t": "complex", "v": [x.real, x.imag]}
    if t is bytes:
        return {"__t": "bytes", "v": x.hex()}
    raise TypeError(f"unsupported output type {t.__name__}")


def decode(x):
    if isinstance(x, list):
        return [decode(i) for i in x]
    if isinstance(x, dict):
        tag, v = x["__t"], x["v"]
        if tag == "int":
            return int(v, 16)
        if tag == "tuple":
            return tuple(decode(i) for i in v)
        if tag == "set":
            return {decode(i) for i in v}
        if tag == "frozenset":
            return frozenset(decode(i) for i in v)
        if tag == "dict":
            return {decode(k): decode(val) for k, val in v}
        if tag == "complex":
            return complex(v[0], v[1])
        if tag == "bytes":
            return bytes.fromhex(v)
        raise ValueError(f"unknown tag {tag!r}")
    return x


# ---------------------------------------------------------------------------
# evalplus/eval/utils.py


@contextlib.contextmanager
def swallow_io():
    stream = WriteOnlyStringIO()
    with contextlib.redirect_stdout(stream):
        with contextlib.redirect_stderr(stream):
            with redirect_stdin(stream):
                yield


@contextlib.contextmanager
def time_limit(seconds: float):
    def signal_handler(signum, frame):
        raise TimeoutException("Timed out!")

    signal.setitimer(signal.ITIMER_REAL, seconds)
    signal.signal(signal.SIGALRM, signal_handler)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


@contextlib.contextmanager
def create_tempdir():
    with tempfile.TemporaryDirectory() as dirname:
        with chdir(dirname):
            yield dirname


@contextlib.contextmanager
def chdir(root):
    if root == ".":
        yield
        return
    cwd = os.getcwd()
    os.chdir(root)
    try:
        yield
    except BaseException as exc:
        raise exc
    finally:
        os.chdir(cwd)


class TimeoutException(Exception):
    pass


class WriteOnlyStringIO(io.StringIO):
    """StringIO that throws an exception when it's read from"""

    def read(self, *args, **kwargs):
        raise IOError

    def readline(self, *args, **kwargs):
        raise IOError

    def readlines(self, *args, **kwargs):
        raise IOError

    def readable(self, *args, **kwargs):
        """Returns True if the IO object can be read."""
        return False


class redirect_stdin(contextlib._RedirectStream):  # type: ignore
    _stream = "stdin"


def reliability_guard(maximum_memory_bytes=None):
    # Modified: macOS rejects RLIMIT_AS / RLIMIT_DATA ("current limit exceeds
    # maximum limit"), so a failed setrlimit is skipped instead of crashing
    # the child (EvalPlus's own macOS workaround is
    # EVALPLUS_MAX_MEMORY_BYTES=-1, i.e. no limit). ``__builtins__["help"]``
    # becomes ``builtins.help`` (this file runs as __main__).
    if maximum_memory_bytes is not None:
        underlying_platform = platform.uname().system

        if underlying_platform != "Windows":
            for lim in (resource.RLIMIT_AS, resource.RLIMIT_DATA):
                try:
                    resource.setrlimit(lim, (maximum_memory_bytes, maximum_memory_bytes))
                except (ValueError, OSError):
                    pass
            if not underlying_platform == "Darwin":
                resource.setrlimit(
                    resource.RLIMIT_STACK, (maximum_memory_bytes, maximum_memory_bytes)
                )

    faulthandler.disable()

    builtins.exit = None
    builtins.quit = None

    os.environ["OMP_NUM_THREADS"] = "1"

    os.kill = None
    os.system = None
    os.putenv = None
    os.remove = None
    os.removedirs = None
    os.rmdir = None
    os.fchdir = None
    os.setuid = None
    os.fork = None
    os.forkpty = None
    os.killpg = None
    os.rename = None
    os.renames = None
    os.truncate = None
    os.replace = None
    os.unlink = None
    os.fchmod = None
    os.fchown = None
    os.chmod = None
    os.chown = None
    os.chroot = None
    os.fchdir = None
    os.lchflags = None
    os.lchmod = None
    os.lchown = None
    os.getcwd = None
    os.chdir = None
    builtins.open = None

    import shutil

    shutil.rmtree = None
    shutil.move = None
    shutil.chown = None

    import subprocess

    subprocess.Popen = None  # type: ignore

    builtins.help = None

    sys.modules["ipdb"] = None
    sys.modules["joblib"] = None
    sys.modules["resource"] = None
    sys.modules["psutil"] = None
    sys.modules["tkinter"] = None


# ---------------------------------------------------------------------------
# evalplus/eval/_special_oracle.py


def _poly(xs: list, x: float):
    """
    Evaluates polynomial with coefficients xs at point x.
    return xs[0] + xs[1] * x + xs[1] * x^2 + .... xs[n] * x^n
    """
    return sum([coeff * math.pow(x, i) for i, coeff in enumerate(xs)])


# ---------------------------------------------------------------------------
# np.allclose(a, b, rtol, atol) without numpy (numpy 2.x ``isclose``):
# both sides become numeric arrays (ragged or non-numeric -> TypeError, as
# numpy raises), shapes broadcast, and each pair is close when
# ``abs(x - y) <= atol + rtol * abs(y)`` with finite ``y``, or ``x == y``
# (equal infinities); NaN is never close (equal_nan=False).

_NUMERIC = (bool, int, float, complex)


def _as_array(x):
    if isinstance(x, _NUMERIC):
        return (), [x]
    if isinstance(x, (list, tuple)):
        if not x:
            return (0,), []
        parts = [_as_array(i) for i in x]
        shape = parts[0][0]
        if any(p[0] != shape for p in parts):
            raise ValueError("inhomogeneous shape")
        return (len(x),) + shape, [v for p in parts for v in p[1]]
    raise TypeError(f"non-numeric value {type(x).__name__}")


def _broadcast(sa, sb):
    n = max(len(sa), len(sb))
    sa, sb = (1,) * (n - len(sa)) + sa, (1,) * (n - len(sb)) + sb
    out = []
    for a, b in zip(sa, sb):
        if a != b and a != 1 and b != 1:
            raise ValueError("shapes cannot be broadcast")
        out.append(b if a == 1 else a)
    return sa, sb, tuple(out)


def _flat_index(idx, shape):
    k = 0
    for i, n in zip(idx, shape):
        k = k * n + (0 if n == 1 else i)
    return k


def _isfinite(v):
    if isinstance(v, complex):
        return math.isfinite(v.real) and math.isfinite(v.imag)
    return math.isfinite(v)


def allclose(a, b, rtol=1e-05, atol=1e-08):
    sa, fa = _as_array(a)
    sb, fb = _as_array(b)
    sa, sb, shape = _broadcast(sa, sb)
    for idx in itertools.product(*(range(n) for n in shape)):
        x = fa[_flat_index(idx, sa)]
        y = fb[_flat_index(idx, sb)]
        y = complex(y) if isinstance(y, complex) else float(y)
        if not ((abs(x - y) <= atol + rtol * abs(y) and _isfinite(y)) or x == y):
            return False
    return True


# ---------------------------------------------------------------------------
# evalplus/eval/__init__.py


def is_floats(x) -> bool:
    # check if it is float; List[float]; Tuple[float]
    if isinstance(x, float):
        return True
    if isinstance(x, (list, tuple)) and x:
        return all(isinstance(i, float) for i in x)
    return False


def unsafe_execute(dataset, entry_point, code, inputs, expected, time_limits,
                   atol, fast_check, emit, maximum_memory_bytes):
    # Modified: the shared-memory ``stat``/``details``/``progress`` become
    # ``emit`` lines on the real stdout ("D <i> <0|1>" per input, then
    # "STAT pass|fail"); a child that dies without a STAT line is a timeout,
    # as EvalPlus maps an unset stat to TIMEOUT.
    with create_tempdir():
        # These system calls are needed when cleaning up tempdir.
        import os
        import shutil

        rmtree = shutil.rmtree
        rmdir = os.rmdir
        chdir = os.chdir
        reliability_guard(maximum_memory_bytes=maximum_memory_bytes)
        exec_globals = {}
        try:
            with swallow_io():
                exec(code, exec_globals)
                fn = exec_globals[entry_point]

            for i, inp in enumerate(inputs):
                try:
                    with time_limit(time_limits[i]):
                        with swallow_io():
                            out = fn(*inp)

                    exp = expected[i]
                    exact_match = out == exp

                    # ================================================ #
                    # ============== special oracles ================= #
                    if dataset == "humaneval":
                        if "find_zero" == entry_point:
                            assert abs(_poly(*inp, out)) <= atol
                            emit(f"D {i} 1")
                            continue
                    # ============== special oracles ================= #
                    # ================================================ #

                    if atol == 0 and is_floats(exp):
                        atol = 1e-6  # enforce atol for float comparison
                    if not exact_match and atol != 0:
                        # explicitly set rtol=1e-07
                        # to match `np.testing.assert_allclose`'s default values
                        assert type(out) == type(exp)
                        if isinstance(exp, (list, tuple)):
                            assert len(out) == len(exp)
                        assert allclose(out, exp, rtol=1e-07, atol=atol)
                    else:
                        assert exact_match
                except BaseException:
                    emit(f"D {i} 0")
                    if fast_check:
                        raise
                    continue

                emit(f"D {i} 1")

            emit("STAT pass")
        except BaseException:
            emit("STAT fail")
        # Needed for cleaning up.
        shutil.rmtree = rmtree
        os.rmdir = rmdir
        os.chdir = chdir


# ---------------------------------------------------------------------------
# evalplus/gen/util/__init__.py (record_time=True, output_not_none=False)


def trusted_exec(code, inputs, entry_point):
    """Execute trusted code in place."""
    exec_globals = {}
    exec(code, exec_globals)
    fn = exec_globals[entry_point]

    rtime = []
    ret = []
    for inp in inputs:
        inp = copy.deepcopy(inp)
        start = time.time()
        ret.append(fn(*inp))
        rtime.append(time.time() - start)
    return ret, rtime


# ---------------------------------------------------------------------------


def main():
    mode, payload_path = sys.argv[1], sys.argv[2]
    with open(payload_path, encoding="utf-8") as f:
        payload = json.load(f)
    marker = payload["marker"]
    real_out = sys.__stdout__
    cpu = int(payload.get("cpu_limit_s") or 0)
    if cpu:
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 20, 1 << 20))

    def emit(line):
        real_out.write(marker + line + "\n")
        real_out.flush()

    if mode == "groundtruth":
        result = {}
        for split in ("base", "plus"):
            out, rtime = trusted_exec(payload["code"], payload[split + "_input"],
                                      payload["entry_point"])
            result[split] = [encode(o) for o in out]
            result[split + "_time"] = rtime
        emit("GT " + json.dumps(result))
    elif mode == "check":
        unsafe_execute(payload["dataset"], payload["entry_point"], payload["code"],
                       payload["inputs"], decode(payload["expected"]),
                       payload["time_limits"], payload["atol"],
                       payload["fast_check"], emit,
                       payload.get("maximum_memory_bytes"))
    else:
        raise SystemExit(f"unknown mode {mode!r}")


if __name__ == "__main__":
    main()
