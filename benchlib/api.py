"""benchlib.api — run, compare and audit benchmarks from Python.

    import benchlib

    target = benchlib.open_target("openai", url="http://127.0.0.1:8000")
    target.acquire()
    try:
        run = benchlib.run_workload("ladder", target, contexts=["4k"], reps=4,
                                    purpose="baseline")
    finally:
        target.close()
    print(run.run_id, run.verdict)

    store = benchlib.open_store()
    comparison = benchlib.compare_runs(store, baseline_id, candidate_id, gate=True)
    findings = benchlib.audit_run(store, run.run_id)

``run_workload`` takes the same options as ``benchlib run`` (as keyword
arguments named like ``benchlib.core.options.RunOptions`` fields, or a
``RunOptions``). It applies the same pre-flight checks as the CLI and returns
the recorded ``benchlib.core.model.Run``.
"""
from __future__ import annotations

from benchlib.core.compare import CompareError, compare_runs
from benchlib.core.doctor import RunNotFound, apply_caveat, audit_run
from benchlib.core.model import Run
from benchlib.core.options import RunOptions
from benchlib.core.store import open_store
from benchlib.workloads.registry import for_class, resolve_class

__all__ = ["run_workload", "compare_runs", "audit_run", "apply_caveat",
           "open_store", "open_target", "RunOptions", "CompareError", "RunNotFound"]

#: Classes that stream and time their own requests (``target.send`` is not
#: called concurrently), so the target's timing mode does not limit them.
OWN_STREAMING_CLASSES = ("sparkdash", "mixed")


def open_target(name: str = "openai", **options):
    """An unacquired target; call ``acquire()`` before a run and ``close()`` after."""
    from benchlib.adapters import open_target as _open
    return _open(name, **options)


def check_concurrency(target, workload, options: RunOptions) -> None:
    """Raise when the plan sends concurrent requests the target cannot time."""
    from benchlib.workloads.concurrency import DEFAULT_LADDER
    cls = resolve_class(workload)
    check = getattr(target, "check_concurrency", None)
    if not callable(check) or options.dry_run or cls.id in OWN_STREAMING_CLASSES:
        return
    check(options.concurrency or (DEFAULT_LADDER if cls.id == "concurrency" else [1]))


def run_workload(workload, target, *, store=None, db: str | None = None,
                 options: RunOptions | dict | None = None, **kwargs) -> Run:
    """Run one workload class against an acquired target and record it.

    ``store``: an open store (left open); otherwise one is opened at ``db``
    (default: the runtime directory's ``benchlib.sqlite``) and closed again.
    A dry run (``dry_run=True``) plans only and writes nothing.
    """
    if isinstance(options, RunOptions):
        opts = options
        for key, value in kwargs.items():
            setattr(opts, key, value)
    else:
        opts = RunOptions.from_dict({**(options or {}), **kwargs})
    cls = resolve_class(workload)
    check_concurrency(target, cls, opts)
    own_store = store is None and not opts.dry_run
    if own_store:
        store = open_store(db)
    try:
        result = for_class(cls.id).run(cls, target, store, opts)
    finally:
        if own_store:
            store.close()
    if result.verdict is None:
        result.verdict = "not-run"
    return result
