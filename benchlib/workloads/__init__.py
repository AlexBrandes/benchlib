"""benchlib.workloads — serving performance and correctness workloads.

Every workload module exposes the same surface::

    WORKLOAD  protocol.WorkloadClass (the class constant)
    Options   dataclass of the module's run options
    run(workload, target, store, args) -> benchlib.core.model.Run

``workload`` may be a WorkloadClass or its id (legacy ids resolve too).
``args`` is any object with matching attributes (the CLI passes
``benchlib.cli.RunOptions``); missing attributes use the module's defaults.

Modules: ``sparkdash`` (+ ``sparkdash_protocol``), ``ladder``, ``concurrency``,
``mixed``, ``agent_turns``, ``compaction``, ``spec_decode``, ``correctness``,
``vision``. Quality workloads live in ``benchlib.evals``. The shared engine is
``benchlib.workloads.runner``; the registry is ``benchlib.workloads.registry``.
"""
from __future__ import annotations

from benchlib.workloads.registry import WORKLOAD_MODULES, for_class, resolve_class
from benchlib.workloads.runner import (  # noqa: F401
    plan_workload,
    bucket_tokens,
    select_fixture,
    corpus_sha256,
    make_run,
    begin_run,
    run_exec,
    finish_run,
    ExecSpec,
    OptionsBase,
    opt,
    run_purpose,
    reps_policy,
    utc_now,
    new_run_id,
    finish_sample,
    cold_clear,
    memory_pricing,
    aggregate_streams,
    resolve_profile,
    load_fixtures,
    dry_run_plan,
    SPECMIX_KINDS,
    specmix_pools,
    specmix_fixture,
    specmix_payload,
)

__all__ = [
    "WORKLOAD_MODULES",
    "for_class",
    "resolve_class",
    "plan_workload",
    "bucket_tokens",
    "select_fixture",
    "corpus_sha256",
    "make_run",
    "begin_run",
    "run_exec",
    "finish_run",
    "ExecSpec",
    "OptionsBase",
    "opt",
    "run_purpose",
    "reps_policy",
    "utc_now",
    "new_run_id",
    "finish_sample",
    "cold_clear",
    "memory_pricing",
    "aggregate_streams",
    "resolve_profile",
    "load_fixtures",
    "dry_run_plan",
    "SPECMIX_KINDS",
    "specmix_pools",
    "specmix_fixture",
    "specmix_payload",
]
