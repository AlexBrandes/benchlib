"""benchlib — reproducible benchmarks for LLM inference servers.

Python API (see ``benchlib.api``): ``open_target``, ``run_workload``,
``compare_runs``, ``audit_run``, ``apply_caveat``, ``open_store``,
``RunOptions``.

Core records are re-exported eagerly (stdlib-only, no side effects); the API
is loaded on first use. The command-line entry points live in ``benchlib.cli``.
"""

from __future__ import annotations

from .core.model import (  # noqa: F401
    CACHE_STATES,
    PURPOSES,
    SCHEMA_ID_CELL,
    SCHEMA_ID_RUN,
    SCHEMA_ID_SAMPLE,
    VERDICTS,
    Cell,
    DecisionMargin,
    EngineIdentity,
    Fixture,
    GatewayIdentity,
    HostIdentity,
    ModelIdentity,
    Run,
    Sample,
    WorkloadIdentity,
)
from .core.store import BenchStore, open_store  # noqa: F401

__all__ = [
    "run_workload",
    "compare_runs",
    "audit_run",
    "apply_caveat",
    "open_target",
    "RunOptions",
    "CompareError",
    "RunNotFound",
    "Cell",
    "DecisionMargin",
    "EngineIdentity",
    "Fixture",
    "GatewayIdentity",
    "HostIdentity",
    "ModelIdentity",
    "Run",
    "Sample",
    "WorkloadIdentity",
    "BenchStore",
    "open_store",
    "SCHEMA_ID_RUN",
    "SCHEMA_ID_CELL",
    "SCHEMA_ID_SAMPLE",
    "CACHE_STATES",
    "PURPOSES",
    "VERDICTS",
]

# Command entry points implemented by benchlib.cli (CLI slice).
#: The Python API (``benchlib.api``), loaded on first use.
_API = frozenset({"run_workload", "compare_runs", "audit_run", "apply_caveat",
                  "open_target", "RunOptions", "CompareError", "RunNotFound"})


def __getattr__(name: str):
    if name in _API:
        from . import api
        return getattr(api, name)
    raise AttributeError(f"module 'benchlib' has no attribute {name!r}")
