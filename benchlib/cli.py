"""benchlib CLI — run / report / compare / query / doctor / caveat / corpus /
fidelity / trial (plugins may add commands, e.g. import).

Each subcommand is a function taking ``argv`` and returning an exit code;
``benchlib`` (or ``python -m benchlib.cli``) dispatches to them. The Python API
is ``benchlib.api``.

Exit codes: 0 valid / completed; 2 invalid-or-stop run; 3 doctor failure.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import os
import signal
import sys
import threading
from pathlib import Path
from typing import Any

#: core.protocol is the single source for the purpose-aware repetition
#: policy: the planner enforces it, compare --gate honors it.
from benchlib import plugins
from benchlib.adapters import open_target
from benchlib.api import OWN_STREAMING_CLASSES, check_concurrency  # noqa: F401
from benchlib.core import protocol
from benchlib.core.compare import COMPARE_METRICS, CompareError, compare_runs
from benchlib.core.doctor import RunNotFound, apply_caveat, audit_run
from benchlib.core.model import CACHE_STATES
from benchlib.core.options import RunOptions
from benchlib.core.profile import PROFILES
from benchlib.core.protocol import SCREEN_PURPOSES
from benchlib.core.provenance import validate_provenance
from benchlib.core.store import open_store
from benchlib.corpus.builder import default_runtime_dir
from benchlib.evals import trial_planning as planning
from benchlib.evals.gate import THINKING_POLICIES
from benchlib.workloads.registry import for_class, resolve_class

__all__ = ["run", "query", "compare", "import_records", "doctor", "trial",
           "main"]


def _default_db() -> str:
    """Canonical record store: <runtime root>/benchlib.sqlite
    (``benchlib.corpus.builder.default_runtime_dir``)."""
    return str(default_runtime_dir() / "benchlib.sqlite")

def _default_runs_dir() -> str:
    return str(default_runtime_dir() / "runs")



# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _jline(value: Any) -> None:
    print(json.dumps(value, indent=2, sort_keys=True, default=str))


def _want_json(flag: bool) -> bool:
    """JSON when asked, or when stdout is not a terminal (pipes, agents, tests)."""
    return bool(flag) or not sys.stdout.isatty()


def _emit(doc: Any, as_json: bool, render) -> None:
    """Print ``doc`` as JSON, or as ``render(doc)`` text on a terminal."""
    if _want_json(as_json):
        _jline(doc)
    else:
        print(render(doc))

def _open_store(path: str | None = None):
    return open_store(path or _default_db())




def _resolve_target(name: str, *, model, host, lease_token, out_dir, **extra):
    """The target ``--target`` names (``benchlib.adapters.open_target``)."""
    return open_target(name, model=model, host=host, lease_token=lease_token,
                       out_dir=out_dir, **extra)


def _args_ns(values: dict) -> RunOptions:
    """Run options from a plain dict (unknown keys stay readable as attributes)."""
    return RunOptions.from_dict(values)


def _load_run(store, run_id: str):
    rows = store.query("SELECT * FROM runs WHERE run_id=?", [run_id])
    if not rows:
        raise SystemExit(f"doctor: run_id {run_id!r} not found")
    return rows[0]


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------

def _build_run_parser() -> argparse.ArgumentParser:
    """``benchlib run``'s options, grouped by the workloads that read them."""
    p = argparse.ArgumentParser(prog="benchlib run", add_help=True)
    t = p.add_argument_group("target")
    t.add_argument("--target", default=plugins.first("DEFAULT_TARGET", default="openai"),
                   help="target adapter: " + ", ".join(sorted(plugins.targets())))
    t.add_argument("--url", default=None,
                   help="the server's base URL (openai: or BENCHLIB_URL; the engine "
                        "targets also read their own environment variable)")
    t.add_argument("--model", default=None, help="model id (default: the only served one)")
    t.add_argument("--host", default=None,
                   help="host id from the host registry (default: detected)")
    t.add_argument("--timing-mode", default=None,
                   choices=("auto", "vllm-metrics", "vllm-request", "client-mono"),
                   help="openai: per-request timing source (default auto)")
    t.add_argument("--server-settings", default=None, metavar="JSON",
                   help="openai: file describing the server launch, recorded "
                        "in every receipt (or BENCHLIB_SERVER_SETTINGS)")
    t.add_argument("--contention", default=None, choices=("local", "attested"),
                   help="openai: how the contention gate is satisfied (default "
                        "local for a loopback URL)")

    r = p.add_argument_group("run plan")
    r.add_argument("--class", dest="wclass", default="ladder",
                   help="workload class: " + ", ".join(sorted(protocol.WORKLOAD_CLASSES)))
    r.add_argument("--profile", default="standard",
                   choices=("standard", "extended", "screen"),
                   help="named sizes: standard (4k/16k/32k/64k, 512 output tokens), "
                        "extended (adds 128k), screen (4k/32k cold, every content "
                        "kind, recorded as a screen)")
    r.add_argument("--purpose", default=None,
                   help="baseline | candidate | quality | resource | screen "
                        "| exploratory (default baseline; the screen profile "
                        "and some plugin targets force screen). Screen and "
                        "exploratory runs may plan fewer reps and never support "
                        "a decision")
    r.add_argument("--contexts", default=None,
                   help="comma list of context buckets (e.g. 512,32k,128k)")
    r.add_argument("--cache", dest="cache_states", default=None,
                   help="comma list of cache states (cold,warm-prefix)")
    r.add_argument("--concurrency", default=None, help="comma list, e.g. 1,4")
    r.add_argument("--reps", type=int, default=None,
                   help="paired reps per arm (default: the class minimum; only "
                        "--purpose screen|exploratory may plan below it)")
    r.add_argument("--arm", action="append", default=None)
    r.add_argument("--seed", type=int, default=None)
    r.add_argument("--temperature", type=float, default=None)
    r.add_argument("--output-target", type=int, default=None,
                   help="output tokens per request")
    r.add_argument("--corpus", dest="corpus_id", default=None)
    r.add_argument("--decision-margin", default=None,
                   help="JSON dict overriding the class's decision margin")

    lad = p.add_argument_group("ladder, spec-decode, agent-turns")
    lad.add_argument("--content-kinds", default=None,
                     help="comma list: docqa and/or specmix kinds reasoning,"
                          "code,structured,prose")
    lad.add_argument("--prompt-namespace",
                     help="ladder: fixed nonce for paired runs; requires fresh "
                          "engines or independent cache isolation")
    lad.add_argument("--transcript-jsonl", default=None,
                     help="agent-turns: session JSONL to render")

    sd = p.add_argument_group("sparkdash")
    sd.add_argument("--sizes", default=None,
                    help="prefill/depth sizes in tokens, e.g. 4096,131072")
    sd.add_argument("--phases", default=None, help="subset of decode,prefill,depth-decode")
    sd.add_argument("--decode-types", default=None,
                    help="decode prompt types: structured,prose,code,json")

    c = p.add_argument_group("correctness")
    c.add_argument("--reference-run", default=None,
                   help="the reference correctness run to check agreement and "
                        "acceptance against")
    c.add_argument("--residue-sweep", type=int, default=None, metavar="N",
                   help="verbatim sweep over N observed consecutive prompt "
                        "lengths; use the resolved cache block for full coverage")
    c.add_argument("--weights-change", action="store_true",
                   help="the target serves requantized weights; greedy "
                        "agreement is reported, and the short-probe paragraph "
                        "NLL must stay within the class limit of the reference's")
    c.add_argument("--report-only", default=None, metavar="CHECKS",
                   help="comma list of checks reported instead of gated "
                        "('prefix-consistency'; 'weights-change-nll' with "
                        "--weights-change, when a fidelity-v1 receipt judges "
                        "the new weights)")
    c.add_argument("--leak-check", action="store_true",
                   help="probe outputs must not depend on the previous request")
    c.add_argument("--long-prompt", type=int, default=None, metavar="TOKENS",
                   help="add one long-prompt survival probe")

    m = p.add_argument_group("mixed")
    m.add_argument("--background-tokens", type=int, default=None,
                   help="background stream max_tokens (default 4096); a longer "
                        "budget also sets ignore_eos and stops the streams once "
                        "the arrival has finished")
    m.add_argument("--top-p", dest="top_p", type=float, default=None,
                   help="nucleus sampling for every request")
    m.add_argument("--structured-outputs", dest="structured_outputs", action="store_true",
                   help="a permissive structured_outputs regex on every request")

    v = p.add_argument_group("vision")
    v.add_argument("--vision-modalities", dest="vision_modalities", default=None,
                   help="add modalities to the model's profile (comma list of "
                        "text,image,multi-image,video); dropping one the model "
                        "serves is refused")

    q = p.add_argument_group("quality-gate")
    q.add_argument("--scorer", default=None,
                   choices=("needle-retrieval", "gsm8k", "humaneval",
                            "gpqa", "context-window", "ifeval",
                            "humaneval-plus", "mmlu", "ruler", "fidelity"),
                   help="scorer (default needle-retrieval); the eval scorers' "
                        "arms are modes: completion, chat")
    q.add_argument("--thinking-policy", default=None, choices=("instruct", "reasoning"),
                   help="thinking-budget policy when the model id does not "
                        "classify (fail-closed otherwise)")
    q.add_argument("--thinking-budget", type=int, default=None,
                   help="replace the policy's thinking budget (tokens; needs "
                        "--thinking-policy)")
    q.add_argument("--sampling", default=None,
                   help="JSON sampling fields for chat requests, e.g. "
                        "'{\"temperature\": 1.0, \"top_p\": 0.95}' (needs "
                        "--thinking-policy)")
    q.add_argument("--repeats", type=int, default=None,
                   help="gpqa: passes over the questions, each with its own "
                        "choice order (default 1)")
    q.add_argument("--limit", type=int, default=None,
                   help="mmlu, ruler, ifeval: the first N items per subject/task "
                        "(recorded in the receipt)")
    q.add_argument("--fill-from", default=None, metavar="RUN_ID",
                   help="reuse RUN_ID's valid cells and rerun only its failed "
                        "requests (same scorer, policy, model and engine)")

    qt = p.add_argument_group("quality-trial")
    qt.add_argument("--arms", default=None,
                    help="arm labels <ref>,<cand> (default baseline,candidate)")
    qt.add_argument("--models", default=None,
                    help="two served model ids <reference>,<candidate>")
    qt.add_argument("--suite", default=None, help="frozen suite JSON (content-hashed)")
    qt.add_argument("--split", default=None,
                    help="optional pre-registered split manifest JSON")
    qt.add_argument("--per-kind", type=int, default=None,
                    help="registered tasks per kind (e.g. 60 pilot)")
    qt.add_argument("--arm-order", default=None, choices=("alternating", "sequential"),
                    help="pair order (default alternating; sequential is "
                         "recorded as a departure)")
    qt.add_argument("--envelope-seconds", type=float, default=None,
                    help="declared wall budget (default 5400)")

    o = p.add_argument_group("records and output")
    o.add_argument("--dry-run", action="store_true",
                   help="print the plan; send nothing, write nothing")
    o.add_argument("--json", action="store_true",
                   help="print JSON (the default when stdout is not a terminal)")
    o.add_argument("--out-dir", default=_default_runs_dir())
    o.add_argument("--db", default=_default_db())

    for add in plugins.hooks("add_run_arguments"):
        add(p)
    return p


def _split(raw: str | None) -> list[str] | None:
    return [x.strip() for x in raw.split(",") if x.strip()] if raw else None


def _validate_run_args(args, p, target) -> str:
    """Reject inconsistent options; returns the run's purpose."""
    if args.target not in plugins.targets():
        p.error(f"unknown --target {args.target!r} (known: "
                f"{', '.join(sorted(plugins.targets()))}); a plugin's targets need "
                "the plugin loaded (BENCHLIB_PLUGINS or an installed entry point)")
    if args.prompt_namespace is not None and args.wclass != "ladder":
        p.error("--prompt-namespace requires --class ladder")
    if ((args.timing_mode or args.server_settings or args.contention)
            and args.target != "openai"):
        p.error("--timing-mode/--server-settings/--contention require --target openai")
    if (args.thinking_budget is not None or args.sampling) and not args.thinking_policy:
        p.error("--thinking-budget/--sampling require --thinking-policy")
    if ((args.models or args.suite or args.split or args.per_kind
         or args.arm_order or args.envelope_seconds) and args.wclass != "quality-trial"):
        p.error("--models/--suite/--split/--per-kind/--arm-order/"
                "--envelope-seconds require --class quality-trial")
    for validate in plugins.hooks("validate_run_args"):
        validate(args, p, target=target)
    prof = PROFILES[args.profile]
    forced = prof.purpose or plugins.first("forced_purpose", args)
    if forced and args.purpose not in (None, forced):
        who = f"the {args.profile} profile" if prof.purpose else f"the {args.target} target"
        p.error(f"--purpose {args.purpose} is not allowed here: {who} records "
                f"runs as {forced!r} (screens rank, confirm runs claim)")
    purpose = forced or args.purpose or "baseline"
    # Purpose-aware repetition minimum (METHODOLOGY §2 rule 4): fail before
    # anything is planned or written.
    try:
        protocol.validate_reps(args.wclass, args.reps, purpose)
    except ValueError as exc:
        p.error(str(exc))
    return purpose


def _run_options(args, p, purpose: str) -> RunOptions:
    prof = PROFILES[args.profile]
    thinking_policy = None
    if args.thinking_policy:
        thinking_policy = dict(THINKING_POLICIES[args.thinking_policy])
        if args.thinking_budget is not None:
            thinking_policy["thinking_budget"] = args.thinking_budget
        if args.sampling:
            sampling = json.loads(args.sampling)
            if not isinstance(sampling, dict) or not sampling:
                p.error("--sampling must be a non-empty JSON object")
            thinking_policy["sampling"] = sampling
    cache_states = _split(args.cache_states)
    if cache_states is None and prof.cache_states:
        cache_states = list(prof.cache_states)
    content_kinds = _split(args.content_kinds)
    if content_kinds is None and prof.content_kinds:
        content_kinds = list(prof.content_kinds)
    return RunOptions(
        purpose=purpose, profile=args.profile, model=args.model,
        contexts=_split(args.contexts), cache_states=cache_states,
        concurrency=_split(args.concurrency), reps=args.reps, arm=args.arm,
        seed=args.seed, temperature=args.temperature,
        output_target=args.output_target, corpus_id=args.corpus_id,
        decision_margin=json.loads(args.decision_margin) if args.decision_margin else None,
        content_kinds=content_kinds, prompt_namespace=args.prompt_namespace,
        transcript_jsonl=args.transcript_jsonl,
        sizes=_split(args.sizes), phases=_split(args.phases),
        decode_types=_split(args.decode_types),
        reference_run=args.reference_run, residue_sweep=args.residue_sweep,
        long_prompt=args.long_prompt, leak_check=args.leak_check,
        weights_change=args.weights_change, report_only=args.report_only,
        background_tokens=args.background_tokens, top_p=args.top_p,
        structured_outputs=args.structured_outputs,
        vision_modalities=args.vision_modalities,
        scorer=args.scorer, thinking_policy=thinking_policy,
        repeats=args.repeats, limit=args.limit, fill_from=args.fill_from,
        arms=args.arms, models=args.models, suite=args.suite, split=args.split,
        per_kind=args.per_kind, arm_order=args.arm_order,
        envelope_seconds=args.envelope_seconds,
        db=args.db, out_dir=args.out_dir, dry_run=args.dry_run)


def _open_run_target(args):
    options = {"url": args.url, "timing_mode": args.timing_mode,
               "server_settings": args.server_settings, "contention": args.contention}
    for extra in plugins.hooks("target_options"):
        options.update({k: v for k, v in (extra(args) or {}).items() if v is not None})
    target = _resolve_target(args.target, model=args.model, host=args.host,
                             lease_token=getattr(args, "lease_token", None),
                             out_dir=args.out_dir, **options)
    if not args.dry_run and hasattr(target, "acquire"):
        target.acquire()
    return target


def _preflight(target, cls, options: RunOptions, p) -> None:
    """Refuse, before anything is written, a plan the target cannot time."""
    try:
        check_concurrency(target, cls, options)
    except Exception as exc:  # noqa: BLE001 - reported as a usage error
        p.error(str(exc))


def _render_run(doc: dict) -> str:
    lines = [f"{doc['verdict']}  {doc['run_id']}  (purpose {doc['purpose']}, "
             f"provenance {doc['provenance']})"]
    if doc.get("receipt"):
        lines.append(f"receipt  {doc['receipt']}")
    lines += [f"note     {n}" for n in doc.get("notes") or []]
    return "\n".join(lines)


def _term_raises():
    """Make SIGTERM raise SystemExit in the main thread; returns the undo."""
    if threading.current_thread() is not threading.main_thread():
        return lambda: None
    def _term(signum, _frame):
        raise SystemExit(f"signal {signum}")
    prev = signal.signal(signal.SIGTERM, _term)
    return lambda: signal.signal(signal.SIGTERM, prev)


@contextlib.contextmanager
def _signals_deferred():
    """Ignore SIGINT/SIGTERM for the duration (main thread only)."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    prev = {sig: signal.signal(sig, signal.SIG_IGN) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield
    finally:
        for sig, h in prev.items():
            signal.signal(sig, h)


def run(argv=None, *, target=None) -> int:
    """Plan and execute one benchmark run; prints the finalized verdict.

    ``target``: an already acquired target to reuse (a suite runner that holds
    one lease across classes); the caller owns its lifecycle."""
    p = _build_run_parser()
    args = p.parse_args(argv)
    args.wclass = protocol.canonical_workload(args.wclass)
    purpose = _validate_run_args(args, p, target)
    options = _run_options(args, p, purpose)
    cls = resolve_class(args.wclass)
    store = None
    shared = target is not None
    # SIGTERM (a supervisor stopping the run) must unwind through `finally` so
    # the target releases what it holds (a gateway lease otherwise stays
    # stranded until its TTL); the default action would exit at once.
    restore_term = _term_raises()
    try:
        if not shared:
            target = _open_run_target(args)
        _preflight(target, cls, options, p)
        if not options.dry_run:
            store = _open_store(args.db)
        result = for_class(cls.id).run(cls, target, store, options)
    finally:
        if store is not None:
            store.close()
        if not shared and target is not None and hasattr(target, "close"):
            with _signals_deferred():     # a second Ctrl-C / SIGTERM must not cut the release short
                try:
                    target.close()
                except Exception:  # noqa: BLE001 - closing must not mask the result
                    pass
        restore_term()
    if result.verdict is None:
        result.verdict = "not-run"  # a dry run never executes
    _emit({"run_id": result.run_id, "verdict": result.verdict,
           "purpose": result.purpose, "provenance": result.provenance_completeness,
           "receipt": result.receipt_path, "notes": list(result.notes)},
          args.json, _render_run)
    for after in plugins.hooks("after_run"):
        after(args, result)
    return 0 if result.verdict in ("valid", "not-run") else 2


# ---------------------------------------------------------------------------
# query
# ---------------------------------------------------------------------------

_PRESETS = {
    "runs": lambda store, run_id: store.query_runs(),
    "cells": lambda store, run_id: (
        store.query_cells(run_id) if run_id
        else store.query("SELECT * FROM cells ORDER BY run_id")),
    "samples": lambda store, run_id: (
        store.query_samples(run_id) if run_id
        else store.query("SELECT * FROM samples ORDER BY run_id, cell_id")),
    "cold_vs_warm": lambda store, run_id: store.query_cold_vs_warm(),
    "settings": lambda store, run_id: _settings_rows(store, run_id),
}


def _settings_rows(store, run_id: str | None) -> list[dict]:
    """One row per run: what the engine was ACTUALLY configured as when
    the run executed (spec arms/knobs, KV placement, ctx size, ...) and
    where that config came from. This is the historical query for
    "dflash at length 5", "MTP depth 3", etc."""
    rows = store.query_runs() if run_id is None else store.query_runs()
    rows = [r for r in rows
            if run_id is None or r["run_id"] == run_id]
    out = []
    for r in rows:
        model = (r.get("model_json") or {}).get("resolved_id")
        engine = (r.get("engine_json") or {}).get("name")
        out.append({
            "run_id": r["run_id"], "created_utc": r["created_utc"],
            "purpose": r["purpose"], "model": model, "engine": engine,
            "settings": r.get("settings_json") or r.get("settings"),
            "settings_source": r.get("settings_source"),
            "workload_class": (r.get("workload_json") or {}).get(
                "workload_class"),
            "context_bucket": (r.get("workload_json") or {}).get(
                "context_bucket"),
        })
    return out


def query(argv=None) -> int:
    p = argparse.ArgumentParser(prog="benchlib query")
    p.add_argument("--preset", default="runs",
                   choices=sorted(_PRESETS))
    p.add_argument("--sql", default=None,
                   help="single SELECT statement (read-only)")
    p.add_argument("--run-id", default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--host", dest="host_id", default=None)
    p.add_argument("--json", action="store_true",
                   help="one JSON object per row (the default when stdout is not a terminal)")
    p.add_argument("--db", default=_default_db())
    args = p.parse_args(argv)
    store = _open_store(args.db)
    try:
        if args.sql:
            sql = " ".join(args.sql.split())
            if not sql.lstrip().upper().startswith("SELECT"):
                raise SystemExit("query: only SELECT statements are allowed")
            rows = store.query(sql)
        else:
            rows = _PRESETS[args.preset](store, args.run_id)
            if args.preset == "cold_vs_warm":
                rows = store.query_cold_vs_warm(model=args.model,
                                                host_id=args.host_id)
    finally:
        store.close()
    if _want_json(args.json):
        for row in rows:
            print(json.dumps(row, sort_keys=True, default=str))
    else:
        print(_render_table(rows))
    return 0


def _render_table(rows: list[dict], max_width: int = 40) -> str:
    """Rows as an aligned text table (long values are cut, nested values elided)."""
    if not rows:
        return "(no rows)"
    cols = list(rows[0])

    def cell(value) -> str:
        text = "…" if isinstance(value, (dict, list)) else str(value)
        return text if len(text) <= max_width else text[:max_width - 1] + "…"

    table = [[cell(r.get(c)) for c in cols] for r in rows]
    widths = [max(len(c), *(len(row[i]) for row in table)) for i, c in enumerate(cols)]
    line = lambda vals: "  ".join(v.ljust(w) for v, w in zip(vals, widths)).rstrip()
    return "\n".join([line(cols), line(["-" * w for w in widths])] + [line(r) for r in table])


# ---------------------------------------------------------------------------
# compare
# ---------------------------------------------------------------------------

def compare(argv=None) -> int:
    p = argparse.ArgumentParser(prog="benchlib compare")
    p.add_argument("run_a")
    p.add_argument("run_b")
    p.add_argument("--gate", action="store_true",
                   help="apply the predeclared decision margin")
    p.add_argument("--metric", default=None, choices=sorted(COMPARE_METRICS),
                   help="per-sample metric to pair (default: the run's "
                        "decision-margin metric, decode_tps)")
    p.add_argument("--cache-state", choices=sorted(CACHE_STATES),
                   help="restrict paired cells; defaults to cold for cold_prefill_tps, "
                        "warm for cached_prefill_tps, otherwise all states")
    p.add_argument("--json", action="store_true",
                   help="print JSON (the default when stdout is not a terminal)")
    p.add_argument("--db", default=_default_db())
    args = p.parse_args(argv)
    store = _open_store(args.db)
    try:
        verdict = compare_runs(store, args.run_a, args.run_b, gate=args.gate,
                               metric=args.metric, cache_state=args.cache_state)
    except CompareError as exc:
        raise SystemExit(str(exc)) from None
    finally:
        store.close()
    _emit(verdict, args.json, _render_compare)
    return 0 if verdict.get("decision") != "reject" else 2


def _fmt_pct(value) -> str:
    return "n/a" if value is None else f"{value:+.2f}%"


def _render_compare(doc: dict) -> str:
    if doc.get("workload") == "mixed":
        return json.dumps(doc, indent=2, sort_keys=True, default=str)
    ci = doc.get("bootstrap_ci_pct")
    ci_txt = (f"[{_fmt_pct(ci[0])}, {_fmt_pct(ci[1])}]"
              if isinstance(ci, (list, tuple)) and len(ci) == 2 else "withheld")
    lines = [f"{doc.get('decision') or 'compared'}  {doc['run_a']} -> {doc['run_b']}",
             f"metric   {doc.get('metric')} ({doc.get('direction')} is better)",
             f"paired   {doc.get('paired_cells')} cells, mean delta "
             f"{_fmt_pct(doc.get('paired_delta_pct_mean'))}, 95% CI {ci_txt}"]
    if doc.get("descriptive_only"):
        lines.append(f"note     {doc['descriptive_only']}")
    for kind, k in sorted((doc.get("by_kind") or {}).items()):
        lines.append(f"  {kind:<12} {k['paired_cells']:>3} cells  "
                     f"mean {_fmt_pct(k['delta_pct_mean'])}  "
                     f"median {_fmt_pct(k['delta_pct_median'])}")
    for reason in doc.get("reasons") or []:
        lines.append(f"reason   {reason}")
    return "\n".join(lines)


def caveat(argv=None) -> int:
    """Override an invalid run (or some of its cells) to valid with a caveat.

    For runs that completed with data but failed a protocol technicality. The
    old reasons are kept per cell (cell_json caveats) and the override is
    appended to the store's overrides table."""
    p = argparse.ArgumentParser(prog="benchlib caveat")
    p.add_argument("run_id")
    p.add_argument("--reason", required=True,
                   help="why the data stands despite the failed check")
    p.add_argument("--cells", default=None,
                   help="comma list of cell ids (default: every invalid measured cell)")
    p.add_argument("--force", action="store_true",
                   help="also override cells whose reason is a hard failure")
    p.add_argument("--author", default=os.environ.get("USER"))
    p.add_argument("--json", action="store_true",
                   help="print JSON (the default when stdout is not a terminal)")
    p.add_argument("--db", default=_default_db())
    args = p.parse_args(argv)
    store = _open_store(args.db)
    try:
        out = apply_caveat(store, args.run_id, args.reason,
                           cells=args.cells.split(",") if args.cells else None,
                           force=args.force, author=args.author)
    finally:
        store.close()
    _emit(out, args.json, _render_caveat)
    return 2 if ("error" in out or "refused" in out) else 0


def _render_caveat(doc: dict) -> str:
    if "error" in doc:
        return f"nothing to do: {doc['error']}"
    if "refused" in doc:
        return "refused: " + doc["refused"] + "\n" + "\n".join(
            f"  {c}: {r}" for c, r in doc.get("cells") or [])
    return json.dumps(doc, indent=2, sort_keys=True, default=str)


# ---------------------------------------------------------------------------
# import
# ---------------------------------------------------------------------------

def _importers() -> list:
    """``[(path marker, "module:function")]`` from plugins (legacy formats)."""
    return [entry for table in plugins.hooks("IMPORTERS") for entry in table]


def _importer_for(path: str) -> str | None:
    p = str(Path(path).resolve())
    for marker, ref in _importers():
        if marker in p:
            return ref
    return None


def import_records(argv=None) -> int:
    p = argparse.ArgumentParser(prog="benchlib import")
    p.add_argument("paths", nargs="+")
    p.add_argument("--completeness", choices=["partial", "complete", "unknown"],
                   default=None, help="override the computed completeness")
    p.add_argument("--db", default=_default_db())
    args = p.parse_args(argv)
    store = _open_store(args.db)
    imported, skipped = 0, []
    try:
        for path in args.paths:
            ref = _importer_for(path)
            if ref is None:
                skipped.append({"path": path, "reason": "no importer matches"})
                continue
            module, _, func = ref.partition(":")
            fn = getattr(importlib.import_module(module), func)
            records = fn([path])
            for run, cells, samples in records:
                completeness = args.completeness
                if completeness is None:
                    completeness, _missing = validate_provenance(run.to_json())
                store.import_run(run, cells, samples, completeness)
                imported += 1
    finally:
        if hasattr(store, "close"):
            store.close()
    _jline({"imported": imported, "skipped": skipped})
    return 0


# ---------------------------------------------------------------------------
# doctor
# ---------------------------------------------------------------------------

def doctor(argv=None) -> int:
    p = argparse.ArgumentParser(prog="benchlib doctor")
    p.add_argument("--run-id", default=None)
    p.add_argument("--last", action="store_true")
    p.add_argument("--json", action="store_true",
                   help="print JSON (the default when stdout is not a terminal)")
    p.add_argument("--db", default=_default_db())
    args = p.parse_args(argv)
    store = _open_store(args.db)
    try:
        if args.run_id:
            run_id = args.run_id
        elif args.last:
            rows = store.query(
                "SELECT run_id FROM runs ORDER BY created_utc DESC LIMIT 1")
            if not rows:
                raise SystemExit("doctor: no runs recorded")
            run_id = rows[0]["run_id"]
        else:
            raise SystemExit("doctor: pass --run-id or --last")
        try:
            findings = audit_run(store, run_id)
        except RunNotFound as exc:
            raise SystemExit(f"doctor: {exc}") from None
    finally:
        if hasattr(store, "close"):
            store.close()
    _emit({"run_id": run_id, "findings": findings}, args.json, _render_doctor)
    return 0 if not findings else 3


def _render_doctor(doc: dict) -> str:
    if not doc["findings"]:
        return f"OK  {doc['run_id']}: nothing to report"
    return "\n".join([f"{len(doc['findings'])} finding(s) for {doc['run_id']}:"]
                     + [f"  - {f}" for f in doc["findings"]])


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def _report(argv=None) -> int:
    from benchlib.report import main as report_main
    return report_main(argv)


# ---------------------------------------------------------------------------
# trial (paired non-inferiority planning)
# ---------------------------------------------------------------------------

def trial(argv=None) -> int:
    """``benchlib trial plan`` — freeze the confirmatory sample size from a
    pilot/trial receipt (floor-only-grows). Stdlib, offline, no run."""
    argv = list(argv or [])
    if argv and argv[0] in ("-h", "--help"):
        return planning.plan_main(argv)
    if argv and argv[0] == "plan":
        return planning.plan_main(argv[1:])
    raise SystemExit("trial: subcommand required (try `benchlib trial plan "
                     "--pilot-receipt <file>`)")


# ---------------------------------------------------------------------------
# corpus / fidelity
# ---------------------------------------------------------------------------

#: ``benchlib corpus <name> ...`` -> (module with main(argv), argv prefix, help)
CORPUS_COMMANDS = {
    "seed": ("benchlib.corpus.seed", [], "build the default corpus (document-QA and coding prompts)"),
    "fetch": ("benchlib.corpus.evals", ["fetch"], "download and verify the pinned eval files"),
    "vision": ("benchlib.corpus.vision", [], "build or verify the vision media corpus"),
    "ruler": ("benchlib.evals.ruler", [], "build a frozen RULER set (essays, build)"),
    "specmix": ("benchlib.corpus.specmix", [], "build or sample the specmix corpus from agent sessions"),
}


def corpus(argv=None) -> int:
    """``benchlib corpus <seed|fetch|vision|ruler|specmix> ...``: the corpus
    builders (each also runs as ``python -m <module>``)."""
    argv = list(argv or [])
    if not argv or argv[0] in ("-h", "--help") or argv[0] not in CORPUS_COMMANDS:
        print("usage: benchlib corpus {" + ",".join(CORPUS_COMMANDS) + "} ...\n")
        for name, (_mod, _pre, text) in CORPUS_COMMANDS.items():
            print(f"  {name:<8} {text}")
        return 0 if argv[:1] in ([], ["-h"], ["--help"]) else 2
    module, prefix, _ = CORPUS_COMMANDS[argv[0]]
    result = importlib.import_module(module).main(prefix + argv[1:])
    return int(result or 0)


def fidelity(argv=None) -> int:
    """``benchlib fidelity ...``: the fidelity-pack commands (``python -m benchlib.fidelity``)."""
    from benchlib.fidelity.__main__ import main as fidelity_main
    return int(fidelity_main(list(argv or [])) or 0)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="benchlib")
    sub = parser.add_subparsers(dest="cmd", required=True)
    # add_help=False: `benchlib run …` owns its full option set in run();
    # the stub subparser would swallow `--help` before the real parser sees
    # it (e.g. `run --class quality-trial --help`).
    commands = [
        ("run", run, "plan and execute one benchmark run"),
        ("report", _report, "render a run's tables (sparkdash: the published layout)"),
        ("compare", compare, "pair two runs' cells; --gate applies the decision margin"),
        ("query", query, "read the record store (presets or one read-only SELECT)"),
        ("doctor", doctor, "check a run's provenance and comparability"),
        ("caveat", caveat, "accept an invalid run or cells as valid, with a recorded reason"),
        ("corpus", corpus, "build corpora and fetch eval data (seed, fetch, vision, ruler, specmix)"),
        ("fidelity", fidelity, "fidelity packs: build references, compare arms, render reports"),
    ]
    if _importers():
        commands.append(("import", import_records,
                         "import legacy result files (plugin importers)"))
    for name, fn, text in commands:
        sub.add_parser(name, add_help=False, help=text).set_defaults(func=fn)
    sub.add_parser("trial", add_help=False,
                   help="paired quality-trial planning "
                        "(benchlib trial plan --pilot-receipt ...)")\
        .set_defaults(func=trial)
    for table in plugins.hooks("COMMANDS"):
        for name, fn in table.items():
            sub.add_parser(name, add_help=False).set_defaults(func=fn)
    ns, rest = parser.parse_known_args(
        argv if argv is not None else sys.argv[1:])
    return ns.func(rest)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit as exc:
        sys.exit(exc.code if isinstance(exc.code, int) else 1)
