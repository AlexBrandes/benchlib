"""benchlib core.contention — contention detectors + memory-priced cell skip.

Design rule (design doc §2, qwen27b RESEARCH_LOG EXP-3): a contaminated rep
is DISCARDED and recorded, never averaged. Detectors therefore return a
receipt; the caller fails the cell via protocol.gate_contention.

Host detectors:
* ``local_detector`` — samples ``ps`` cputime across a
  window and sums the CPU-time delta of FOREIGN model processes (anything
  matching the model-server pattern that is not part of the serving stack under
  test or of this benchmark process). macOS matches the executable path, Linux
  the full command line (``comm`` is cut to 15 characters there). The binary is
  overridable via env ``BENCHLIB_PS_BIN`` (tests stub it).
* ``memory_priced_skip`` — ds4 session-bench discipline: price each cell's
  memory footprint against the available budget and skip (with receipt)
  rather than OOM/thrash.
"""
from __future__ import annotations

import os
import shutil
import sys
import re
import subprocess
import time
import urllib.parse
from dataclasses import dataclass, field

__all__ = [
    "ContentionReceipt", "FOREIGN_MODEL_RE", "local_detector",
    "listener_pids", "serving_stack_pids", "serving_stack_ports",
]

#: Process-name pattern considered a model-serving peer on this machine.
FOREIGN_MODEL_RE = re.compile(
    r"(ds4[-_]server|mlx[-_]serve|mlx_server|mtplx|omlx|llama[-_]server"
    r"|vllm|ollama|llmserver|llama\.cpp)", re.IGNORECASE)


@dataclass
class ContentionReceipt:
    """Outcome of one contention sampling window."""
    peer_processes: list = field(default_factory=list)
    cpu_seconds_delta: float = 0.0
    quiet: bool = True
    source: str = ""
    window_s: float | None = None
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "peer_processes": list(self.peer_processes),
            "cpu_seconds_delta": self.cpu_seconds_delta,
            "quiet": self.quiet,
            "source": self.source,
            "window_s": self.window_s,
            "extra": dict(self.extra),
        }


# --------------------------------------------------------------------------
# mac detector (ps cputime sampling)
# --------------------------------------------------------------------------

def _cputime_to_seconds(spec: str) -> float | None:
    """Parse ``ps -o cputime`` values: ``12.34``, ``1:23.45``, ``1:02:03``."""
    spec = spec.strip()
    if not spec:
        return None
    parts = spec.split(":")
    try:
        nums = [float(p) for p in parts]
    except ValueError:
        return None
    total = 0.0
    for n in nums:
        total = total * 60.0 + n
    return total


def serving_stack_ports(urls=()) -> list[int]:
    """TCP ports from urls or bare port numbers."""
    ports = []
    for entry in urls:
        port = entry
        if isinstance(entry, str) and entry:
            port = urllib.parse.urlsplit(entry).port
        if port:
            ports.append(int(port))
    return ports


def _ps_rows(ps_bin: str) -> list[tuple[int, int, str, str]]:
    """[(pid, ppid, cputime, comm)] from one ps run."""
    out = subprocess.run(
        [ps_bin, "-axo", "pid=,ppid=,cputime=,comm="],
        capture_output=True, text=True, timeout=30,
    )
    if out.returncode != 0:
        raise RuntimeError(f"ps exited {out.returncode}: {out.stderr.strip()[:200]}")
    rows = []
    for line in out.stdout.splitlines():
        cols = line.split(None, 3)
        if len(cols) < 4:
            continue
        try:
            pid = int(cols[0])
            ppid = int(cols[1])
        except ValueError:
            continue
        rows.append((pid, ppid, cols[2], cols[3]))
    return rows


def descendant_pids(roots, ps_bin: str | None = None) -> set[int]:
    """``roots`` plus every process below them in the current process tree."""
    ps_bin = ps_bin or os.environ.get("BENCHLIB_PS_BIN") or "ps"
    seeds = {int(p) for p in roots}
    if not seeds:
        return set()
    children: dict[int, list[int]] = {}
    for pid, ppid, _cpu, _comm in _ps_rows(ps_bin):
        children.setdefault(ppid, []).append(pid)
    seen = set(seeds)
    frontier = list(seeds)
    while frontier:
        for kid in children.get(frontier.pop(), ()):
            if kid not in seen:
                seen.add(kid)
                frontier.append(kid)
    return seen

def ancestor_pids(roots, ps_bin: str | None = None) -> set[int]:
    """``roots`` plus every supervisor above them in the current process tree.

    An engine's supervisor is part of its serving stack: oMLX serves from a child
    of the .app bundle process, so exempting only the listener's subtree leaves the
    GUI/keeper parent looking like a foreign model server.
    """
    seeds = {int(p) for p in roots}
    if not seeds:
        return set()
    ps_bin = ps_bin or os.environ.get("BENCHLIB_PS_BIN") or "ps"
    parent: dict[int, int] = {}
    for pid, ppid, _cpu, _comm in _ps_rows(ps_bin):
        parent[pid] = ppid
    out = set(seeds)
    for seed in seeds:
        cur, hops = seed, 0
        while hops < 64:                     # bounded: never walk into init
            nxt = parent.get(cur)
            if not nxt or nxt <= 1 or nxt in out:
                break
            out.add(nxt)
            cur = nxt
            hops += 1
    return out


def listener_pids(port, lsof_bin: str | None = None) -> set[int]:
    """Pids listening on a TCP port — the engine itself, however it was launched."""
    lsof_bin = lsof_bin or os.environ.get("BENCHLIB_LSOF_BIN") or "lsof"
    if not port:
        return set()
    try:
        out = subprocess.run(
            [lsof_bin, "-nP", f"-iTCP:{int(port)}", "-sTCP:LISTEN", "-t"],
            capture_output=True, text=True, timeout=20,
        )
    except (OSError, subprocess.SubprocessError):
        return _proc_listener_pids(port)
    pids = set()
    for line in out.stdout.splitlines():
        try:
            pids.add(int(line.strip()))
        except ValueError:
            continue
    return pids or _proc_listener_pids(port)


def _proc_listener_pids(port, proc: str = "/proc") -> set[int]:
    """Linux without ``lsof``: listening sockets on ``port`` from
    ``/proc/net/tcp{,6}``, matched to the pids holding them. Processes this
    user may not inspect stay invisible (fail-closed: they are not exempted)."""
    inodes = set()
    for name in ("net/tcp", "net/tcp6"):
        try:
            with open(os.path.join(proc, name)) as fh:
                lines = fh.read().splitlines()[1:]
        except OSError:
            continue
        for line in lines:
            cols = line.split()
            if len(cols) < 10 or cols[3] != "0A":          # 0A = LISTEN
                continue
            try:
                if int(cols[1].rsplit(":", 1)[1], 16) == int(port):
                    inodes.add(cols[9])
            except ValueError:
                continue
    pids: set[int] = set()
    if not inodes:
        return pids
    for entry in os.listdir(proc) if os.path.isdir(proc) else ():
        if not entry.isdigit():
            continue
        fd_dir = os.path.join(proc, entry, "fd")
        try:
            fds = os.listdir(fd_dir)
        except OSError:
            continue
        for fd in fds:
            try:
                link = os.readlink(os.path.join(fd_dir, fd))
            except OSError:
                continue
            if link.startswith("socket:[") and link[8:-1] in inodes:
                pids.add(int(entry))
                break
    return pids


def container_pids(port, docker_bin: str | None = None) -> set[int]:
    """Host pids of a Docker container that publishes ``port``: a containerized
    server's processes are not below any host listener (docker-proxy or NAT
    forwards the port), so they are exempted through the container instead."""
    docker_bin = docker_bin or os.environ.get("BENCHLIB_DOCKER_BIN") or shutil.which("docker")
    if not docker_bin or not port:
        return set()
    try:
        ids = subprocess.run([docker_bin, "ps", "-q", "--filter", f"publish={int(port)}"],
                             capture_output=True, text=True, timeout=20).stdout.split()
    except (OSError, subprocess.SubprocessError):
        return set()
    pids: set[int] = set()
    for cid in ids:
        try:
            out = subprocess.run([docker_bin, "top", cid, "-eo", "pid"],
                                 capture_output=True, text=True, timeout=20).stdout
        except (OSError, subprocess.SubprocessError):
            continue
        for line in out.splitlines()[1:]:
            if line.strip().isdigit():
                pids.add(int(line.strip()))
    return pids


def serving_stack_pids(urls=(), *, ps_bin: str | None = None,
                       lsof_bin: str | None = None) -> set[int]:
    """Every pid that legitimately serves the model under benchmark.

    A benchmarked engine IS a model-serving process, so presence-based
    contention detection cannot tell the engine under test from a competitor:
    exempt the stack that serves it — each target port's listener (engine,
    whether launched by the gateway, launchd, or an operator) plus its children
    and its supervisors. Fail-closed: an unresolvable port exempts nothing.
    """
    roots: set[int] = set()
    containers: set[int] = set()
    for port in serving_stack_ports(urls):
        roots |= listener_pids(port, lsof_bin=lsof_bin)
        containers |= container_pids(port)
    roots |= containers
    if not roots:
        return set()
    return (descendant_pids(roots, ps_bin=ps_bin)
            | ancestor_pids(roots, ps_bin=ps_bin))


_OWN_ANCESTRY: frozenset | None = None


def _parent_of(pid: int) -> int | None:
    try:
        with open(f"/proc/{pid}/stat") as fh:          # Linux
            return int(fh.read().rsplit(")", 1)[1].split()[1])
    except (OSError, ValueError, IndexError):
        pass
    try:                                                # macOS: the system ps
        out = subprocess.run(["ps", "-o", "ppid=", "-p", str(pid)],
                             capture_output=True, text=True, timeout=10).stdout
        return int(out.strip())
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def own_ancestry() -> frozenset:
    """This process and every ancestor up to init (computed once)."""
    global _OWN_ANCESTRY
    if _OWN_ANCESTRY is None:
        seen, cur = {os.getpid()}, os.getpid()
        for _ in range(64):
            nxt = _parent_of(cur)
            if not nxt or nxt <= 1 or nxt in seen:
                break
            seen.add(nxt)
            cur = nxt
        _OWN_ANCESTRY = frozenset(seen)
    return _OWN_ANCESTRY


def _ps_snapshot(ps_bin: str, pattern: re.Pattern, ours: set[int],
                 exempt=frozenset(), names: dict | None = None) -> dict[int, float]:
    """{pid: cpu_seconds} for foreign model processes visible in one ps run
    (``names``, when given, receives {pid: matched command} so a failing
    receipt says what the peer was)."""
    name_col = "args" if sys.platform.startswith("linux") else "comm"
    out = subprocess.run(
        # -ww: never cut long (virtualenv/container) command lines at 80 columns.
        [ps_bin, "-axww", "-o", f"pid=,cputime=,{name_col}="],
        capture_output=True, text=True, timeout=30,
    )
    if out.returncode != 0:
        raise RuntimeError(f"ps exited {out.returncode}: {out.stderr.strip()[:200]}")
    # This benchmark process and its wrappers (shell, uv, ...) never count:
    # their command lines name the server (e.g. ``--timing-mode vllm-request``).
    skip = set(ours) | {int(p) for p in exempt} | own_ancestry()
    snap: dict[int, float] = {}
    for line in out.stdout.splitlines():
        cols = line.split(None, 2)
        if len(cols) < 3:
            continue
        try:
            pid = int(cols[0])
        except ValueError:
            continue
        if pid in skip:
            continue
        if not pattern.search(cols[2]):
            continue
        secs = _cputime_to_seconds(cols[1])
        if secs is None:
            continue
        snap[pid] = snap.get(pid, 0.0) + secs
        if names is not None:
            names[pid] = cols[2][:200]
    return snap


def local_detector(ours=(), window_s: float = 1.0, interval_s: float | None = None,
                 pattern: re.Pattern = FOREIGN_MODEL_RE, quiet_eps: float = 0.05,
                 sleep=time.sleep, ps_bin: str | None = None,
                 exempt=()) -> ContentionReceipt:
    """Sample foreign-model CPU time across ``window_s`` on macOS/Linux hosts.

    ``ours`` — pids belonging to the process under benchmark (excluded).
    ``exempt`` — pids of the serving stack under benchmark, or a zero-arg
    callable returning them (recomputed per snapshot, so children spawned
    mid-window are covered). Exempted pids are recorded in the receipt.
    A peer that exists and BURNS cpu in the window fails; a peer that merely
    exists also fails (recorded in peer_processes — gate_contention is
    presence-based, cpu delta is evidence). Deterministic and offline-safe:
    tests override the ps binary via ``ps_bin`` or env ``BENCHLIB_PS_BIN``.
    """
    ps_bin = ps_bin or os.environ.get("BENCHLIB_PS_BIN") or "ps"
    ours_set = {int(p) for p in ours}
    exempt_fn = exempt if callable(exempt) else (lambda: exempt)
    exempt_start = {int(p) for p in exempt_fn()}
    names: dict = {}
    start = _ps_snapshot(ps_bin, pattern, ours_set, exempt_start, names)
    t0 = time.monotonic()
    if interval_s is not None:
        sleep(interval_s)
    else:
        sleep(window_s)
    exempt_end = {int(p) for p in exempt_fn()}
    end = _ps_snapshot(ps_bin, pattern, ours_set, exempt_end, names)
    window = time.monotonic() - t0
    peers = sorted(set(start) | set(end))
    delta = 0.0
    for pid in set(end) & set(start):
        delta += max(0.0, end[pid] - start[pid])
    # a peer that appeared mid-window is also contention
    fresh = sorted(set(end) - set(start))
    receipt = ContentionReceipt(
        peer_processes=peers,
        cpu_seconds_delta=delta,
        quiet=(not peers) and delta <= quiet_eps,
        source="local-ps-cputime",
        window_s=window,
        extra={"fresh_pids": fresh, "quiet_eps": quiet_eps,
               "exempt_pids": sorted(exempt_start | exempt_end),
               "peer_commands": {str(p): names[p] for p in peers if p in names}},
    )
    return receipt




# --------------------------------------------------------------------------
# memory-priced skip
# --------------------------------------------------------------------------

def memory_priced_skip(cell_estimate_gb: float, budget_gb: float,
                       free_gb: float) -> tuple[bool, dict]:
    """Decide whether a cell fits the memory budget BEFORE running it.

    skip=True iff the cell's priced footprint exceeds the effective budget,
    the smaller of budget_gb and current free_gb (free already carries any
    reserve, e.g. the ds4 8 GiB reserve — caller subtracts it). The returned
    receipt must be persisted so a skipped cell is auditable, not silent.
    """
    if cell_estimate_gb is None or budget_gb is None or free_gb is None:
        raise ValueError("memory_priced_skip: all three inputs are required")
    estimate = float(cell_estimate_gb)
    effective = min(float(budget_gb), float(free_gb))
    skip = estimate > effective
    receipt = {
        "cell_estimate_gb": estimate,
        "budget_gb": float(budget_gb),
        "free_gb": float(free_gb),
        "effective_budget_gb": effective,
        "skip": skip,
    }
    return skip, receipt
