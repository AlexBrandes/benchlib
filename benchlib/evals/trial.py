"""benchlib.evals.trial — paired non-inferiority quality trials.

The reusable backport of the GLM-5.3 TC-decode study runtime
(``pilot_controller``/``pilot_client``/``pilot_receipt``), expressed as a first
class benchlib workload class. Two arms (two served model ids) answer the
SAME frozen schedule — same prompt bytes, same per-item seed, same sampling —
and every pair lands in one receipt: per-kind measured/passed tables,
discordance (b/c per kind + aggregate), invalid and infrastructure-failure
tables, the arm-order departure field, cost decomposition (envelope versus
actual, card-hours) and provenance hashes.

Pairing and dispatch:

* ``--models <ref>,<cand>`` (required, positionally paired with ``--arms
  baseline,candidate``) names the served model id per arm; the first arm is
  the reference.
* Default order **alternates** which arm answers each pair first; the
  explicitly allowed ``--arm-order sequential`` is recorded in the receipt as
  an ``arm_order_departure`` (the campaign pilot's registered departure),
  never silently.
* Per-item seed = ``suite.seed + pair_index``, identical across both arms —
  that identity is what makes the pairs paired.
* An infrastructure failure is retried at most once per pair per arm in the
  same order (the registered rule); a pair that still fails is an
  infrastructure failure — counted separately, excluded from discordance,
  never dropped from the denominator.

Envelope-bounded: ``--envelope-seconds`` (default 5400) is the wall budget and
the cleanup reserve (default 600 s) is never spent on work. A watchdog timer
— not just the dispatch loop — enforces the work deadline even if a step
blocks: after it no row dispatches, remaining rows checkpoint as
``unattempted``, and the run finalizes as partial evidence
(``envelope_expired``, ``complete: false``) — expiry never invents a
completion. Every row is checkpointed to the run's NDJSON transcript the
moment it completes. The target owns its own lifecycle (the CLI closes it),
and a crash or Ctrl-C finalizes the receipt before propagating.

Scoring (``benchlib.evals.trial_scoring``) is deterministic and keyed to the suite's
content hash; a wrong answer is a valid zero, while empty/truncated/
unattributable answers are recorded invalid zeros. Nothing is filtered out of
the denominators.

CLI: ``benchlib run --class quality-trial --models a,b --target openai
--url URL --suite suite.json [--split manifest.json] [--per-kind 60]``; the
receipt feeds ``benchlib trial plan`` for the frozen sample size.
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from benchlib.core import protocol, provenance
from benchlib.core.model import Cell, Sample
from benchlib.core.protocol import CellPlan
from benchlib.workloads.registry import resolve_class
from benchlib.workloads.runner import (
    begin_run,
    finish_run,
    make_run,
    opt,
)
from benchlib.evals import trial_planning as qtp
from benchlib.evals import trial_scoring as qts

WORKLOAD = protocol.QUALITY_TRIAL

ARM_ORDER_MODES = ("alternating", "sequential")
DEFAULT_ENVELOPE_S = 5400.0
DEFAULT_CLEANUP_RESERVE_S = 600.0
DEFAULT_CARDS = 1
DEFAULT_SAMPLING = {"max_tokens": 512, "temperature": 0.0,
                    "request_timeout_s": 600.0}
OUTPUT_KEEP_CHARS = 8000

__all__ = ["WORKLOAD", "Options", "load_suite", "select_tasks",
           "CompletionTransport", "Envelope", "run_trial", "run"]


@dataclass
class Options:
    """Run knobs for one trial (CLI names in brackets)."""
    models: object | None = None  # [--models] two served model ids, ref first
    arms: object | None = None  # [--arms] labels, default baseline,candidate
    suite: str | None = None  # [--suite] frozen suite JSON path
    split_manifest: str | None = None  # [--split] optional pre-registered manifest
    split_name: str | None = None  # default split when no manifest given
    per_kind: int | None = None  # [--per-kind] registered tasks per kind
    arm_order: str = "alternating"   # [--arm-order alternating|sequential]
    envelope_seconds: float = DEFAULT_ENVELOPE_S   # [--envelope-seconds]
    cleanup_reserve_s: float = DEFAULT_CLEANUP_RESERVE_S
    cards: int = DEFAULT_CARDS
    purpose: str = "quality"


def _comma_list(value) -> list:
    """Split a CLI string (or pass a list) into stripped non-empty parts."""
    if value is None:
        return []
    if isinstance(value, str):
        return [p.strip() for p in value.split(",") if p.strip()]
    out = []
    for part in value:
        out.extend(p.strip() for p in str(part).split(",") if p.strip())
    return out


# ---------------------------------------------------------------------------
# suite + split manifest
# ---------------------------------------------------------------------------

def load_suite(path) -> dict:
    """Read and verify a frozen suite (content hash must match)."""
    suite = json.loads(Path(path).read_text(encoding="utf-8"))
    qts.verify_suite(suite)
    return suite


def _verify_split_manifest(manifest: dict, suite: dict) -> list:
    """Validate the pre-registered split manifest; return registered tasks."""
    if manifest.get("suite_sha256") != suite["content_sha256"]:
        raise ValueError("split manifest suite_sha256 does not match the "
                         "frozen suite content hash")
    inventories = manifest.get("arms") or {}
    given = {str(a): [str(i) for i in ids] for a, ids in inventories.items()}
    if len(given) != 2:
        raise ValueError("split manifest must declare exactly two arm "
                         "inventories")
    first = list(given.values())[0]
    for arm, ids in given.items():
        if len(ids) != len(set(ids)):
            raise ValueError(f"split manifest arm {arm!r}: duplicate task ids")
        if ids != first:
            raise ValueError(f"split manifest arm {arm!r}: inventories must "
                             "be identical (paired design)")
    tasks = {t["id"]: t for t in suite["tasks"]}
    split = str(manifest.get("split") or "")
    registered = []
    for tid in first:
        task = tasks.get(tid)
        if task is None:
            raise ValueError(f"split manifest task not in suite: {tid}")
        if split and task.get("split") != split:
            raise ValueError(f"split manifest task {tid} is not in split "
                             f"{split!r}")
        registered.append(task)
    if manifest.get("task_count") not in (None, len(registered)):
        raise ValueError("split manifest task_count disagrees with inventory")
    return registered


def select_tasks(suite: dict, split_name=None, per_kind=None,
                 manifest_path=None) -> tuple[list, dict]:
    """The frozen registered inventory, in suite order.

    With a split manifest the manifest's inventory is binding (and verified);
    otherwise tasks are selected by their ``split`` field (default
    ``suite['default_split']`` or ``pilot``) and cut to ``per_kind`` in
    registration order. Returns (tasks, selection-receipt).
    """
    if manifest_path:
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        tasks = _verify_split_manifest(manifest, suite)
        receipt = {"mode": "manifest", "split": manifest.get("split"),
                   "manifest_sha256": qts.canonical_hash(manifest)}
        return tasks, receipt
    name = str(split_name or suite.get("default_split") or "pilot")
    per_kind = int(per_kind) if per_kind else None
    by_kind: dict = {}
    tasks = []
    for task in suite["tasks"]:
        if task.get("split") != name:
            continue
        kind = task["kind"]
        if per_kind and by_kind.get(kind, 0) >= per_kind:
            continue
        by_kind[kind] = by_kind.get(kind, 0) + 1
        tasks.append(task)
    shortfalls = {k: int(n) for k, n in by_kind.items()
                  if per_kind and n < per_kind}
    missing = [k for k in qts.KINDS if k not in by_kind]
    receipt = {"mode": "split", "split": name, "per_kind": per_kind,
               "counts_by_kind": dict(by_kind),
               "shortfalls": shortfalls or None,
               "kinds_absent": missing or None}
    if not tasks:
        raise ValueError(f"suite {suite['suite_id']} has no tasks in split "
                         f"{name!r}")
    return tasks, receipt


# ---------------------------------------------------------------------------
# transport and envelope
# ---------------------------------------------------------------------------

class CompletionTransport:
    """One completions channel over a benchlib target.

    Engine-direct targets expose ``raw_post``; HTTP/proxy targets carry an
    injectable ``transport`` and ``url`` (plus any custom headers). Anything
    else fails closed — the trial never invents a channel.
    """

    def __init__(self, target):
        self.target = target
        self._raw = getattr(target, "raw_post", None)
        self._transport = getattr(target, "transport", None)
        self._url = getattr(target, "url", None)
        if not callable(self._raw) and not (self._transport and self._url):
            raise ValueError(
                "quality-trial sends completions to the served model: the "
                "target needs raw_post (engine-direct) or transport+url "
                "(gateway)")
        self.mode = "raw_post" if callable(self._raw) else "transport"

    def _headers(self) -> dict:
        fn = getattr(self.target, "_headers", None)
        if callable(fn):
            return fn({"content-type": "application/json"})
        return {"content-type": "application/json"}

    def complete(self, model: str, prompt: str, seed: int,
                 sampling: dict, budget_s: float) -> dict:
        """One generation; returns the response record (``ok`` False with
        ``error`` set on any transport/protocol failure — an infrastructure
        event, never a model miss)."""
        body = {"model": model, "prompt": prompt,
                "max_tokens": int(sampling["max_tokens"]),
                "temperature": float(sampling["temperature"]),
                "seed": int(seed)}
        timeout = max(1.0, min(float(sampling["request_timeout_s"]),
                               float(budget_s)))
        started = time.perf_counter()
        try:
            if self.mode == "raw_post":
                status, out = self._raw("/v1/completions", body,
                                        timeout=timeout)
            else:
                resp = self._transport.request(
                    "POST", self._url.rstrip("/") + "/v1/completions",
                    headers=self._headers(),
                    body=json.dumps(body).encode(), timeout=timeout)
                status, out = resp.status, resp.json()
        except Exception as exc:  # noqa: BLE001 - infrastructure, recorded
            return {"ok": False,
                    "seconds": round(time.perf_counter() - started, 3),
                    "error": f"{type(exc).__name__}: {str(exc)[:160]}"}
        seconds = round(time.perf_counter() - started, 3)
        if status != 200 or not isinstance(out, dict) or not out.get("choices"):
            return {"ok": False, "seconds": seconds,
                    "error": f"HTTP {status}: {str(out)[:300]}"}
        choice = (out.get("choices") or [{}])[0]
        finish_reason, finish_source = qts.termination_provenance(
            choice, stop_param_sent=False)
        usage = out.get("usage") or {}
        return {"ok": True, "seconds": seconds,
                "text": choice.get("text") or "",
                "finish_reason": finish_reason, "finish_source": finish_source,
                "stop_reason_present": "stop_reason" in choice,
                "stop_reason_raw": repr(choice.get("stop_reason")),
                "completion_tokens": usage.get("completion_tokens"),
                "prompt_tokens": usage.get("prompt_tokens")}


class Envelope:
    """Declared wall budget with an unspent cleanup reserve.

    ``work_deadline`` is enforced by a timer, not only the dispatch loop: the
    watchdog fires even if the controller blocks, and the loop never starts a
    row past it. The reserve belongs to checkpoint finalization, receipt
    writing and lease release/restore verification.
    """

    def __init__(self, total_s: float = DEFAULT_ENVELOPE_S,
                 cleanup_reserve_s: float = DEFAULT_CLEANUP_RESERVE_S,
                 cards: int = DEFAULT_CARDS):
        if total_s <= cleanup_reserve_s:
            raise ValueError("envelope must exceed the cleanup reserve")
        self.total_s = float(total_s)
        self.cleanup_reserve_s = float(cleanup_reserve_s)
        self.cards = int(cards)
        self.start = time.monotonic()
        self.work_deadline = self.start + self.total_s - self.cleanup_reserve_s
        self.expired = threading.Event()
        delay = max(0.1, self.work_deadline - self.start)
        self._timer = threading.Timer(delay, self.expired.set)
        self._timer.daemon = True
        self._timer.start()

    def stop(self) -> None:
        self._timer.cancel()

    def work_s_remaining(self) -> float:
        return self.work_deadline - time.monotonic()

    def budget_for(self, request_timeout_s: float) -> float:
        return max(1.0, min(float(request_timeout_s),
                            self.work_s_remaining()))

    def wall_s(self) -> float:
        return round(time.monotonic() - self.start, 1)

    def cost(self) -> dict:
        wall = self.wall_s()
        return {"envelope_s": self.total_s,
                "cleanup_reserve_s": self.cleanup_reserve_s,
                "work_deadline_s": self.total_s - self.cleanup_reserve_s,
                "wall_s": wall,
                "reserve_used_s": round(max(
                    0.0, wall - (self.total_s - self.cleanup_reserve_s)), 1),
                "cards": self.cards,
                "card_hours_envelope": round(self.total_s / 3600
                                             * self.cards, 4),
                "card_hours_actual": round(wall / 3600 * self.cards, 4),
                "accounting": "card-hours = host-hours x cards, idle included"}


# ---------------------------------------------------------------------------
# the paired trial dispatch
# ---------------------------------------------------------------------------

def _pair_order(arm_count: int, index: int, mode: str) -> list:
    """Which arm answers pair ``index`` first (0 = reference)."""
    if mode == "sequential":
        return list(range(arm_count))
    off = index % arm_count
    return [(off + i) % arm_count for i in range(arm_count)]


def run_trial(tasks, arms, models, transport: CompletionTransport,
              envelope: Envelope, jsonl_path, sampling: dict,
              suite_seed: int, arm_order: str = "alternating") -> dict:
    """Dispatch the paired schedule with per-row NDJSON checkpointing.

    Returns the evidence (rows + interrupted flag). Refuses to overwrite an
    existing transcript: evidence files are immutable.
    """
    jsonl_path = Path(jsonl_path)
    if jsonl_path.exists():
        raise SystemExit(f"refusing to overwrite existing evidence: "
                         f"{jsonl_path}")
    rows: list = []
    interrupted = False
    with jsonl_path.open("x", encoding="utf-8") as handle:
        def emit(rec: dict) -> None:
            rows.append(rec)
            handle.write(json.dumps(rec, sort_keys=True) + "\n")
            handle.flush()

        try:
            for index, task in enumerate(tasks):
                seed = suite_seed + index
                for slot, arm_pos in enumerate(
                        _pair_order(len(arms), index, arm_order)):
                    arm = arms[arm_pos]
                    base = {"id": task["id"], "kind": task["kind"],
                            "arm": arm, "pair_index": index,
                            "order_index": slot, "seed": seed,
                            "model": models[arm_pos],
                            "prompt_sha256": provenance.sha256_text(
                                task["prompt"])}
                    if envelope.expired.is_set() \
                            or envelope.work_s_remaining() <= 1.0:
                        emit({**base, "status": "unattempted",
                              "unattempted_reason": "envelope_exhausted"})
                        continue
                    budget = envelope.budget_for(
                        sampling["request_timeout_s"])
                    res = transport.complete(models[arm_pos], task["prompt"],
                                             seed, sampling, budget)
                    retries = 0
                    if (not res["ok"] and not envelope.expired.is_set()
                            and envelope.work_s_remaining() > 1.0):
                        # registered rule: at most one retry per pair per
                        # arm, same order; both arms treated identically
                        retries = 1
                        budget = envelope.budget_for(
                            sampling["request_timeout_s"])
                        res = transport.complete(models[arm_pos],
                                                 task["prompt"], seed,
                                                 sampling, budget)
                    if not res["ok"]:
                        emit({**base, "status": "error",
                              "infrastructure_retries": retries,
                              "error": res["error"],
                              "seconds": res["seconds"]})
                        continue
                    scored = qts.score_task(task, res["text"],
                                            res["finish_reason"],
                                            res["finish_source"])
                    emit({**base, "status": "ok",
                          "infrastructure_retries": retries,
                          "finish_reason": res["finish_reason"],
                          "finish_source": res["finish_source"],
                          "stop_reason_present": res["stop_reason_present"],
                          "stop_reason_raw": res["stop_reason_raw"],
                          "chars": len(res["text"]),
                          "passed": bool(scored["success"]),
                          "invalid": bool(scored["invalid"]),
                          "score_reason": scored["reason"],
                          "completion_tokens": res["completion_tokens"],
                          "prompt_tokens": res["prompt_tokens"],
                          "response_sha256": provenance.sha256_text(
                              res["text"]),
                          "output_excerpt": res["text"][:OUTPUT_KEEP_CHARS],
                          "seconds": res["seconds"]})
        except KeyboardInterrupt:
            interrupted = True
    return {"rows": rows, "interrupted": interrupted}


# ---------------------------------------------------------------------------
# receipt tables
# ---------------------------------------------------------------------------

def _arm_tables(arms, tasks, rows) -> dict:
    by_arm = {}
    for arm in arms:
        arm_rows = [r for r in rows if r["arm"] == arm]
        by_id = {r["id"]: r for r in arm_rows}
        by_kind: dict = {}
        infra_rows, invalid_reasons = [], {}
        for task in tasks:
            bucket = by_kind.setdefault(task["kind"], {
                "registered": 0, "measured": 0, "passed": 0, "failed": 0,
                "infrastructure_failure": 0, "unattempted": 0,
                "truncated": 0, "invalid": 0})
            bucket["registered"] += 1
            row = by_id.get(task["id"])
            if row is None or row["status"] == "unattempted":
                bucket["unattempted"] += 1
            elif row["status"] == "error":
                bucket["infrastructure_failure"] += 1
                infra_rows.append({"id": task["id"], "kind": task["kind"],
                                   "arm": arm, "error": row["error"],
                                   "retries": row.get(
                                       "infrastructure_retries", 0)})
            else:
                bucket["measured"] += 1
                bucket["passed"] += int(bool(row.get("passed")))
                bucket["failed"] += int(not row.get("passed"))
                bucket["truncated"] += int(row.get("finish_reason")
                                           == "length")
                bucket["invalid"] += int(bool(row.get("invalid")))
                if row.get("invalid"):
                    key = str(row.get("score_reason") or "unspecified")
                    invalid_reasons[key] = invalid_reasons.get(key, 0) + 1
        totals = {k: sum(b[k] for b in by_kind.values())
                  for k in ("registered", "measured", "passed", "failed",
                            "infrastructure_failure", "unattempted",
                            "truncated", "invalid")}
        by_arm[arm] = {"by_kind": by_kind, "totals": totals,
                       "infrastructure_failures": infra_rows,
                       "invalid_reasons": invalid_reasons,
                       "complete": totals["measured"] == totals["registered"],
                       "seconds": round(sum(r.get("seconds", 0)
                                            for r in arm_rows), 1)}
    return by_arm


def _discordance(arms, tasks, rows) -> tuple:
    reference, candidate = arms[0], arms[1]
    by_id = {(r["arm"], r["id"]): r for r in rows}
    per_kind: dict = {}
    for task in tasks:
        bucket = per_kind.setdefault(task["kind"], {
            "paired": 0, "baseline_only": 0, "candidate_only": 0,
            "both_pass": 0, "neither": 0})
        ref = by_id.get((reference, task["id"]))
        cand = by_id.get((candidate, task["id"]))
        if not ref or not cand or ref["status"] != "ok" \
                or cand["status"] != "ok":
            continue
        rp, cp = bool(ref.get("passed")), bool(cand.get("passed"))
        bucket["paired"] += 1
        bucket["both_pass"] += int(rp and cp)
        bucket["baseline_only"] += int(rp and not cp)    # b_k: ref only
        bucket["candidate_only"] += int(cp and not rp)   # c_k: cand only
        bucket["neither"] += int(not rp and not cp)
    aggregate = {k: sum(b[k] for b in per_kind.values())
                 for k in ("paired", "baseline_only", "candidate_only",
                           "both_pass", "neither")}
    return per_kind, aggregate


def _bounds(per_kind: dict, margins=None):
    """Clopper-Pearson decision when every registered kind carries pairs;
    None otherwise (bounds on missing kinds would be invented)."""
    margins = dict(margins or qtp.DEFAULT_MARGINS)
    if not per_kind or any(row["paired"] <= 0 for row in per_kind.values()):
        return None
    counts = [(row["baseline_only"], row["candidate_only"], row["paired"])
              for row in per_kind.values()]
    return qtp.decision(counts, aggregate_margin=margins["aggregate"],
                        kind_margin=margins["per_kind"])


# ---------------------------------------------------------------------------
# workload entry
# ---------------------------------------------------------------------------

def _trial_inputs(args) -> dict:
    """The trial's arms, models, suite, selected tasks and envelope, checked."""
    models = _comma_list(opt(args, "models"))
    arms = _comma_list(opt(args, "arms", "arm")) or ["baseline", "candidate"]
    if len(models) != 2:
        raise ValueError("quality-trial requires exactly two models: "
                         "--models <reference>,<candidate>")
    if len(arms) != 2:
        raise ValueError("quality-trial requires exactly two arms")
    suite_path = opt(args, "suite")
    if not suite_path:
        raise ValueError("quality-trial requires --suite <frozen suite json>")
    arm_order = str(opt(args, "arm_order", default="alternating"))
    if arm_order not in ARM_ORDER_MODES:
        raise ValueError(f"arm_order must be one of {ARM_ORDER_MODES}")
    suite = load_suite(suite_path)
    tasks, selection = select_tasks(
        suite, split_name=opt(args, "split_name"), per_kind=opt(args, "per_kind"),
        manifest_path=opt(args, "split_manifest", "split"))
    return {
        "models": models, "arms": arms, "arm_order": arm_order, "suite": suite,
        "tasks": tasks, "selection": selection,
        "sampling": {**DEFAULT_SAMPLING, **(suite.get("sampling") or {})},
        "envelope_s": float(opt(args, "envelope_seconds", default=DEFAULT_ENVELOPE_S)),
        "reserve_s": float(opt(args, "cleanup_reserve_s", default=DEFAULT_CLEANUP_RESERVE_S)),
        "cards": int(opt(args, "cards", default=DEFAULT_CARDS)),
        "schedule_sha": qts.schedule_sha256(tasks),
    }


def _row_cell(run_id: str, task: dict, row: dict, max_tokens: int) -> Cell:
    state = row["status"]
    if state == "ok":
        verdict, reason = "valid", None
    elif state == "unattempted":
        verdict, reason = "not-run", row.get("unattempted_reason")
    else:
        verdict, reason = "invalid", f"infrastructure_failure: {row['error']}"
    return Cell(run_id=run_id, cell_id=f"trial.{task['id']}.{row['arm']}",
                arm=row["arm"], cache_state="unknown", context_bucket=None,
                output_target=max_tokens, concurrency=1, order_seed=row["seed"],
                rep_index=row["pair_index"], is_warmup=False,
                verdict=verdict, invalid_reason=reason,
                cell_json={"task_kind": task["kind"], "model": row["model"],
                           "prompt_sha256": row["prompt_sha256"], "status": state,
                           "finish_reason": row.get("finish_reason"),
                           "finish_source": row.get("finish_source"),
                           "passed": row.get("passed"), "invalid": row.get("invalid"),
                           "score_reason": row.get("score_reason")})


def _row_sample(run_id: str, cell_id: str, row: dict) -> Sample:
    return Sample(
        run_id=run_id, cell_id=cell_id, sample_idx=0, status="ok",
        timing_source="client-mono", total_ms=row["seconds"] * 1000.0,
        prompt_tokens=row.get("prompt_tokens"),
        completion_tokens=row.get("completion_tokens"),
        output_sha256=row.get("response_sha256"),
        correctness_json={"passed": row.get("passed"), "invalid": row.get("invalid"),
                          "score_reason": row.get("score_reason"),
                          "finish_reason": row.get("finish_reason"),
                          "finish_source": row.get("finish_source"),
                          "seed": row["seed"], "output_text": row.get("output_excerpt")},
        engagement_json={"phase": "trial", "pair_index": row["pair_index"]})


def _trial_receipt(inp: dict, run_obj, rows: list, tables: dict, envelope, *,
                   transcript_sha: str, endpoint: str, envelope_expired: bool,
                   interrupted: bool) -> dict:
    arms, models, suite = inp["arms"], inp["models"], inp["suite"]
    per_kind, aggregate = _discordance(arms, inp["tasks"], rows)
    trial = {
        "suite": {"id": suite["suite_id"], "sha256": suite["content_sha256"],
                  "seed": int(suite["seed"])},
        "selection": inp["selection"],
        "schedule_sha256": inp["schedule_sha"],
        "scorer_sha256": qts.module_sha256(),
        "sampling": inp["sampling"],
        "reference_arm": arms[0], "candidate_arm": arms[1],
        "arm_models": dict(zip(arms, models)),
        "arm_order": inp["arm_order"],
        "arm_order_departure": ("sequential arms, not alternated"
                                if inp["arm_order"] == "sequential" else None),
        "arms": tables,
        "discordance": per_kind,
        "discordance_aggregate": aggregate,
        "bounds": _bounds(per_kind),
        "cost": envelope.cost(),
        "envelope_expired": bool(envelope_expired),
        "interrupted": bool(interrupted),
        "claim": ("paired discordance, truncation, invalid and cost evidence; "
                  "non-inferiority is judged only against the registered "
                  "margins and the frozen n from `benchlib trial plan`"),
        "provenance": {"manifest_sha256": run_obj.manifest_sha256,
                       "transcript_sha256": transcript_sha, "endpoint": endpoint},
    }
    trial["complete"] = all(t["complete"] for t in tables.values())
    return trial


def run(workload, target, store, args):
    """Run one paired quality trial; returns the benchlib Run."""
    cls = resolve_class(workload)
    inp = _trial_inputs(args)
    arms, models, tasks, sampling = inp["arms"], inp["models"], inp["tasks"], inp["sampling"]
    seed, max_tokens = int(inp["suite"]["seed"]), int(sampling["max_tokens"])
    if (opt(args, "model") is None and opt(args, "model_id") is None
            and getattr(target, "model_id", None) is None):
        try:
            args.model_id = "+".join(models)  # the identity names both arms
        except Exception:  # noqa: BLE001 - read-only bag: identity stays as-is
            pass

    run_obj = make_run(
        cls, target, args, arms=arms, cache_states=["unknown"], context_buckets=[],
        concurrency=1, temperature=float(sampling["temperature"]), seed=seed,
        corpus_id=str(inp["suite"]["suite_id"]), fixtures_used=[],
        output_target=max_tokens, purpose=opt(args, "purpose", default="quality"))
    if opt(args, "dry_run"):
        print(json.dumps({
            "dry_run": True, "workload": cls.id, "class_version": cls.version,
            "run_id": run_obj.run_id, "purpose": run_obj.purpose,
            "suite": {"id": inp["suite"]["suite_id"], "sha256": inp["suite"]["content_sha256"]},
            "selection": inp["selection"], "registered_tasks": len(tasks),
            "kinds": sorted({t["kind"] for t in tasks}), "sampling": sampling,
            "arm_models": dict(zip(arms, models)), "arm_order": inp["arm_order"],
            "envelope": {"seconds": inp["envelope_s"], "cleanup_reserve_s": inp["reserve_s"],
                         "work_s": inp["envelope_s"] - inp["reserve_s"], "cards": inp["cards"]},
            "schedule_sha256": inp["schedule_sha"], "pairs": len(tasks) * 2,
        }, indent=2, sort_keys=True))
        return run_obj
    if store is None:
        raise ValueError("quality-trial: store required outside dry-run")

    run_obj.notes.append("trial-arm-models:"
                         + json.dumps(dict(zip(arms, models)), sort_keys=True))
    begin_run(cls, run_obj, args, arms=arms,
              plans=[CellPlan(cell_id=f"trial.{t['id']}.{a}", arm=a,
                              cache_state="unknown", context_bucket=None,
                              output_target=max_tokens, concurrency=1, rep_index=i,
                              is_warmup=False, fixture_id=t["id"], order_seed=seed + i)
                     for i, t in enumerate(tasks) for a in arms],
              reps=1, seed=seed)

    transport = CompletionTransport(target)
    envelope = Envelope(inp["envelope_s"], inp["reserve_s"], inp["cards"])
    jsonl_path = Path(run_obj.dir_path or ".") / "trial-transcript.jsonl"
    try:
        evidence = run_trial(tasks, arms, models, transport, envelope, jsonl_path,
                             sampling, seed, inp["arm_order"])
    finally:
        envelope.stop()
    rows = evidence["rows"]

    by_id = {t["id"]: t for t in tasks}
    cells, samples = [], []
    for row in rows:
        cell = _row_cell(run_obj.run_id, by_id[row["id"]], row, max_tokens)
        cells.append(cell)
        if row["status"] == "ok":
            samples.append(_row_sample(run_obj.run_id, cell.cell_id, row))
    tables = _arm_tables(arms, tasks, rows)
    for pos, arm in enumerate(arms):
        tables[arm]["model"] = models[pos]
    interrupted = evidence["interrupted"]
    envelope_expired = envelope.expired.is_set() or any(
        r["status"] == "unattempted" for r in rows)
    if envelope_expired:
        run_obj.notes.append("trial-envelope-expired: partial evidence")
    if interrupted:
        run_obj.notes.append("trial-interrupted: partial evidence")
    trial = _trial_receipt(inp, run_obj, rows, tables, envelope,
                           transcript_sha=provenance.sha256_bytes(jsonl_path.read_bytes()),
                           endpoint=transport.mode, envelope_expired=envelope_expired,
                           interrupted=interrupted)
    pass_rate = {arm: {k: tables[arm]["totals"][k] for k in ("passed", "measured", "registered")}
                 for arm in arms}
    finished = finish_run(store, run_obj, cells, samples,
                          receipt_extras={"trial": trial, "pass_rate": pass_rate})
    if interrupted:
        raise KeyboardInterrupt
    return finished
