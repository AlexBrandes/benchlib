"""Workload class registry: class id (or legacy alias) -> class and module."""
from __future__ import annotations

import importlib

from benchlib.core import protocol

__all__ = ["WORKLOAD_MODULES", "for_class", "resolve_class"]

#: workload class id -> module name (lazy import; CLI entry lookup).
WORKLOAD_MODULES = {
    "ladder": "benchlib.workloads.ladder",
    "agent-turns": "benchlib.workloads.agent_turns",
    "concurrency": "benchlib.workloads.concurrency",
    "compaction": "benchlib.workloads.compaction",
    "spec-decode": "benchlib.workloads.spec_decode",
    "quality-gate": "benchlib.evals.gate",
    "sparkdash": "benchlib.workloads.sparkdash",
    "correctness": "benchlib.workloads.correctness",
    "mixed": "benchlib.workloads.mixed",
    "quality-trial": "benchlib.evals.trial",
    "vision": "benchlib.workloads.vision",
}


def for_class(workload_id: str):
    """Import and return the workload module implementing ``workload_id``."""
    try:
        modname = WORKLOAD_MODULES[protocol.canonical_workload(workload_id)]
    except KeyError:
        raise KeyError(
            f"no workload module for class {workload_id!r}; "
            f"known: {sorted(WORKLOAD_MODULES)}") from None
    return importlib.import_module(modname)


def resolve_class(workload):
    """Normalize a WorkloadClass | id | None-passed-module-default lookup."""
    if isinstance(workload, protocol.WorkloadClass):
        return workload
    if isinstance(workload, str):
        try:
            return protocol.WORKLOAD_CLASSES[protocol.canonical_workload(workload)]
        except KeyError:
            raise KeyError(f"unknown workload class {workload!r}; known: "
                           f"{sorted(protocol.WORKLOAD_CLASSES)}") from None
    raise TypeError(f"workload must be WorkloadClass or id, got {workload!r}")
