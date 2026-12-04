"""benchlib core.host — host identity: which machine a run measured.

Comparisons across machines are rejected unless ``host_id`` matches, so the
identity is a correctness surface, not cosmetic metadata.

``registry()`` merges hosts declared by plugins (``HOSTS``) with the optional
``<runtime dir>/hosts.json`` (``{"<host_id>": {HostIdentity fields}}``).
``detect_host()`` resolves the current machine:

1. ``BENCHLIB_HOST_ID`` (the CLI's ``--host``) names a registry entry;
2. else a plugin's ``detect_host(env)``;
3. else ``local_host()`` describes this machine (platform, GPUs, memory) under a
   stable id derived from its hostname. Declare the machine in ``hosts.json`` to
   give it a readable id.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import replace

from benchlib.core.model import HostIdentity
from benchlib.corpus.builder import default_runtime_dir
from benchlib import plugins

__all__ = ["HOSTS", "HostIdentity", "registry", "detect_host", "local_host", "os_build"]

#: Built-in hosts (none); plugins and hosts.json add the rest (``registry()``).
HOSTS: dict[str, HostIdentity] = {}


def os_build() -> str | None:
    try:
        if sys.platform == "darwin":
            mac = platform.mac_ver()[0]
            return f"macOS {mac}" if mac else None
        return f"{platform.system()} {platform.release()}"
    except Exception:
        return None


def _hosts_file() -> dict:
    path = default_runtime_dir() / "hosts.json"
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text())
    return {hid: HostIdentity(**{**fields, "host_id": hid})
            for hid, fields in raw.items()}


def registry() -> dict[str, HostIdentity]:
    out = dict(HOSTS)
    for table in plugins.hooks("HOSTS"):
        out.update(table)
    out.update(_hosts_file())
    return out


def _nvidia_gpus() -> list[str]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        out = subprocess.run([exe, "--query-gpu=name,memory.total",
                              "--format=csv,noheader"], capture_output=True,
                             text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return []
    return [line.strip() for line in out.stdout.splitlines() if line.strip()]


def _memory_gb() -> int | None:
    try:
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30)
    except (ValueError, OSError, AttributeError):
        return None


def local_host() -> HostIdentity:
    """Describe this machine under a stable, hostname-derived id."""
    node = platform.node() or "unknown"
    host_id = "local-" + hashlib.sha256(node.encode()).hexdigest()[:10]
    gpus = _nvidia_gpus()
    if gpus:
        gpu = gpus[0] if len(set(gpus)) == 1 and len(gpus) == 1 else \
            f"{len(gpus)}x " + "; ".join(sorted(set(gpus)))
    elif sys.platform == "darwin":
        gpu = platform.processor() or platform.machine()
        try:
            gpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                 capture_output=True, text=True,
                                 timeout=5).stdout.strip() or gpu
        except (OSError, subprocess.SubprocessError):
            pass
    else:
        gpu = None
    return HostIdentity(
        host_id=host_id,
        platform="mac" if sys.platform == "darwin" else sys.platform,
        gpu=gpu, memory_gb=_memory_gb(), os_build=os_build(),
        extra={"arch": platform.machine(), "detected": True,
               "gpus": gpus or None})


def detect_host() -> HostIdentity:
    """Resolve the current host identity (see the module docstring)."""
    hosts = registry()
    forced = os.environ.get("BENCHLIB_HOST_ID")
    if forced:
        try:
            base = hosts[forced]
        except KeyError:
            raise KeyError(
                f"BENCHLIB_HOST_ID={forced!r} not in the host registry "
                f"({sorted(hosts)})") from None
        return replace(base, os_build=base.os_build or os_build())
    found = plugins.first("detect_host", os.environ)
    if found is not None:
        return found
    return local_host()
