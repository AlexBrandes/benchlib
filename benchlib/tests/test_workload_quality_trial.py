"""Offline behavioral tests for the quality-trial workload (no network, no GPU).

Run: ``python -m unittest benchlib.tests.test_workload_quality_trial``

Covers, against a local OpenAI-compatible stub served on loopback and the
committed fixture suite (``benchlib/tests/fixtures/quality_trial_suite.json``):

* scorer discrimination: correct vs wrong answers through every real scorer
  (numeric / python_tests via the real sandbox-exec path / json_object /
  controlled_summary), termination provenance fail-closed cases;
* suite identity: a tampered suite fails the content-hash gate;
* controller lifecycle over a fake target: pre-registration manifest, NDJSON
  per-row checkpointing, cell/sample/store writes, receipt tables
  (per-kind measured/passed, invalid + infrastructure-failure tables with the
  one-retry rule, discordance b/c per kind + aggregate, bounds, cost
  decomposition, provenance hashes), overwrite refusal;
* deadline and truncation: stub-forced ``length`` finishes score as invalid
  zeros, and an envelope expiry leaves partial evidence (unattempted rows
  checkpointed, ``complete: false``, no invented completion);
* arm order: default alternating dispatch, and the sequential departure field;
* ``benchlib trial plan``: floor-only-grows (pilot discordance may only
  raise the frozen n), the increased and infeasible endpoints, and campaign
  ``PILOT-RECEIPT.json`` shape compatibility;
* determinism: the identical stub schedule replayed in a second run dir
  yields byte-identical hashes and tables.

The scenarios run once, in order (later ones reuse earlier receipts); each
test method then checks one scenario's predicates, one subtest per predicate.
"""
from __future__ import annotations

import copy
import io
import json
import sys
import tempfile
import threading
import time
import types
import urllib.error
import urllib.request
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from benchlib.core import protocol, provenance
from benchlib.core.model import EngineIdentity
from benchlib.core.store import open_store
from benchlib.evals import trial_planning as qtp
from benchlib.evals import trial_scoring as qts
from benchlib.evals import trial as qtv

HERE = Path(__file__).resolve().parent
SUITE_PATH = HERE / "fixtures" / "quality_trial_suite.json"
REF_MODEL = "qtrial-selftest-ref"
CAND_MODEL = "qtrial-selftest-cand"

SUITE = json.loads(SUITE_PATH.read_text(encoding="utf-8"))
BY_PROMPT = {t["prompt"]: t for t in SUITE["tasks"]}


# ---------------------------------------------------------------------------
# stub server: deterministic per (model, prompt)
# ---------------------------------------------------------------------------

class Stub(BaseHTTPRequestHandler):
    delay = 0.0

    def _send(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/v1/models"):
            self._send(200, {"data": [{"id": REF_MODEL}, {"id": CAND_MODEL}]})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if not self.path.startswith("/v1/completions"):
            self._send(404, {"error": "not found"})
            return
        if self.delay:
            time.sleep(self.delay)
        request = json.loads(self.rfile.read(
            int(self.headers.get("content-length", 0))) or b"{}")
        prompt = request.get("prompt") or ""
        task = BY_PROMPT.get(prompt)
        if task is None:
            self._send(200, {"choices": [{"text": "", "finish_reason": "stop",
                                          "stop_reason": None}]})
            return
        text, finish = qts.gold_answer(task), "stop"
        if request.get("model") == CAND_MODEL:
            tid = task["id"]
            if tid == "prose-0000":       # deterministic 5xx → infra path
                self._send(500, {"error": "stub infrastructure failure"})
                return
            if tid == "numeric-0001":     # wrong number (valid miss)
                text = "Counting yields nine hundred ninety nine.\nANSWER: 999"
            elif tid == "json-0000":      # wrong value (valid miss)
                text = json.dumps({"city": "Paris", "population": 9999})
            elif tid == "prose-0001":     # truncation (invalid zero)
                text, finish = text[:24], "length"
            elif tid == "code-0000":      # wrong body (assertion miss)
                text = "    return True"
            elif tid == "code-0001":      # candidate raises (distinct)
                text = '    raise RuntimeError("boom")'
        self._send(200, {"choices": [{"text": text, "finish_reason": finish,
                                      "stop_reason": None}],
                         "usage": {"completion_tokens": len(text.split())}})

    def log_message(self, *args):
        pass


class FakeTarget:
    """Duck-typed served target: engine-direct raw_post over loopback."""

    name = "qtrial-stub"
    host_id = "qtrial-selftest"
    model_id = None
    engine = EngineIdentity(name="qtrial-stub", revision="selftest")

    def __init__(self, base):
        self.base = base

    def raw_post(self, path, body, timeout=None):
        req = urllib.request.Request(
            self.base + path, data=json.dumps(body).encode(),
            headers={"content-type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as err:
            return err.code, {"error": err.read().decode()[:200]}


def _args(out_dir, **over):
    values = {"models": f"{REF_MODEL},{CAND_MODEL}",
              "arms": "baseline,candidate",
              "suite": str(SUITE_PATH), "split": None, "per_kind": None,
              "arm_order": None, "envelope_seconds": 600.0,
              "cleanup_reserve_s": 60.0, "purpose": "quality",
              "dry_run": False, "out_dir": str(out_dir), "cards": 1}
    values.update(over)
    return types.SimpleNamespace(**values)


def _full_run(base, work, name, store, **over):
    """One trial run with captured stdout; returns (run, receipt, rows)."""
    out = work / name
    out.mkdir(parents=True, exist_ok=True)
    args = _args(out, **over)
    buf = io.StringIO()
    with redirect_stdout(buf):
        run = qtv.run(protocol.QUALITY_TRIAL, FakeTarget(base), store, args)
    receipt = json.loads(Path(run.receipt_path).read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in
            Path(run.dir_path, "trial-transcript.jsonl").read_text().splitlines()]
    return run, receipt, rows, buf.getvalue()


def _stable_view(receipt, rows):
    """Deterministic parts of a receipt/transcript (timing/ids removed)."""
    trial = copy.deepcopy(receipt["trial"])
    trial.pop("cost")
    trial["provenance"].pop("manifest_sha256")
    trial["provenance"].pop("transcript_sha256")
    for arm in trial["arms"].values():
        arm.pop("seconds")
    clean_rows = [{k: v for k, v in r.items() if k != "seconds"}
                  for r in rows]
    return trial, clean_rows


# ---------------------------------------------------------------------------
# scenarios
# ---------------------------------------------------------------------------

def scenario_scorers(checks):
    tasks = {t["id"]: t for t in SUITE["tasks"]}

    def sc(tid, answer, reason="stop", source="eos"):
        return qts.score_task(tasks[tid], answer, reason, source)

    good = sc("numeric-0000", "There are 5 cars in total.\nANSWER: 5")
    checks["numeric_gold_passes"] = good["success"] and not good["invalid"]
    bad = sc("numeric-0000", "ANSWER: 4")
    checks["numeric_wrong_fails"] = (not bad["success"] and not bad["invalid"]
                                     and bad["reason"] == "wrong_number")
    two = sc("numeric-0000", "ANSWER: 5\nANSWER: 5")
    checks["numeric_two_answer_lines_invalid"] = (
        two["invalid"] and two["reason"] == "final_answer_count_not_one")
    notfinal = sc("numeric-0000", "ANSWER: 5\nextra text after")
    checks["numeric_answer_must_be_final_line"] = (
        notfinal["invalid"]
        and notfinal["reason"] == "answer_not_final_line")

    jg = sc("json-0000", json.dumps({"city": "Paris", "population": 2161}))
    checks["json_gold_passes"] = jg["success"]
    jd = sc("json-0000", '{"city": "Paris", "city": "Lyon", "population": 2161}')
    checks["json_duplicate_keys_rejected"] = (jd["invalid"] and "invalid_json"
                                              in jd["reason"])
    jn = sc("json-0000", '{"city": NaN, "population": 2161}')
    checks["json_nan_rejected"] = jn["invalid"]
    jv = sc("json-0000", json.dumps({"city": "Paris", "population": 2162}))
    checks["json_value_mismatch_fails"] = (not jv["success"]
                                           and jv["reason"] == "value_mismatch:population")

    pg = sc("prose-0000", "Clinic opens at 09:00, closes at 17:00, is "
                           "located on High Street, and employs 12 people.")
    checks["summary_gold_passes"] = pg["success"]
    pn = sc("prose-0000", "Clinic does not open at 09:00, closes at 17:00, "
                          "is located on High Street, and employs 12 people.")
    checks["summary_negation_rejected"] = (
        not pn["success"] and pn["reason"] == "negation_present")
    pr = sc("prose-0000", "Clinic opens at 17:00, closes at 09:00, is "
                          "located on High Street, and employs 12 people.")
    checks["summary_role_swap_fails"] = (not pr["success"]
                                         and pr["reason"]
                                         in ("role_mismatch:open",
                                             "role_mismatch:close"))
    pgs = sc("prose-0000", "Clinic opens at 09:00, closes at 17:00, is "
                           "located on Maple Street, and employs 12 people.")
    checks["summary_location_role_fails"] = (not pgs["success"]
                                             and pgs["reason"] == "role_mismatch:location")

    code = tasks["code-0000"]
    body = code["check"]["canonical_body"]
    cg = qts.score_task(code, body, "stop", "eos")
    checks["tests_canonical_body_passes"] = (
        cg["success"] and cg["reason"] == "tests_pass")
    cw = qts.score_task(code, "    return True", "stop", "eos")
    checks["tests_wrong_body_assertion_fails"] = (
        not cw["success"] and not cw["invalid"]
        and cw["reason"].startswith("assertion_failed"))
    ce = qts.score_task(code, '    raise RuntimeError("boom")', "stop", "eos")
    checks["tests_execution_failure_distinct"] = (
        not ce["success"] and not ce["invalid"]
        and ce["reason"].startswith("execution_failed"))
    loop = dict(code)
    loop["check"] = dict(code["check"], timeout_s=0.5)
    ct = qts.score_task(loop, "    while True:\n        pass", "stop", "eos")
    checks["tests_infinite_loop_times_out"] = (
        not ct["success"] and ct["reason"] == "timed_out")

    checks["truncation_is_invalid_zero"] = (
        sc("numeric-0000", "ANSWER: 5", "length", "length")["reason"]
        == "terminated_by_length")
    checks["missing_finish_is_invalid"] = (
        sc("numeric-0000", "ANSWER: 5", None, None)["reason"]
        == "no_termination_evidence")
    checks["unattributable_source_is_invalid"] = (
        sc("numeric-0000", "ANSWER: 5", "stop", None)["reason"]
        == "missing_termination_source")
    checks["stop_string_is_invalid_zero"] = (
        sc("numeric-0000", "ANSWER: 5", "stop", "stop_string")["reason"]
        == "terminated_by_stop_string")
    checks["provenance_eos_vs_stop_string"] = (
        qts.termination_provenance({"finish_reason": "stop",
                                    "stop_reason": None})
        == ("stop", "eos")
        and qts.termination_provenance({"finish_reason": "stop",
                                        "stop_reason": "END"})
        == ("stop", "stop_string")
        and qts.termination_provenance({"finish_reason": "length",
                                        "stop_reason": None})
        == ("length", "length")
        and qts.termination_provenance({"finish_reason": "stop"})
        == ("stop", None))


def scenario_suite_identity(checks, work):
    try:
        qtv.load_suite(SUITE_PATH)
        checks["fixture_suite_hash_ok"] = True
    except Exception:  # noqa: BLE001
        checks["fixture_suite_hash_ok"] = False
    tampered = json.loads(SUITE_PATH.read_text())
    tampered["tasks"][0]["check"]["gold"] = 999
    path = work / "tampered-suite.json"
    path.write_text(json.dumps(tampered, sort_keys=True))
    try:
        qtv.load_suite(path)
        checks["tampered_suite_rejected"] = False
    except ValueError:
        checks["tampered_suite_rejected"] = True

    # split selection + manifest binding (offline)
    tasks, receipt = qtv.select_tasks(SUITE, per_kind=1)
    checks["per_kind_cut"] = (len(tasks) == 4
                              and {t["kind"] for t in tasks}
                              == set(qts.KINDS))
    pilot, _ = qtv.select_tasks(SUITE)
    manifest = {"suite_sha256": SUITE["content_sha256"], "split": "pilot",
                "arms": {"baseline": [t["id"] for t in pilot],
                         "candidate": [t["id"] for t in pilot]},
                "task_count": len(pilot)}
    mpath = work / "split-manifest.json"
    mpath.write_text(json.dumps(manifest, sort_keys=True))
    mtasks, mrec = qtv.select_tasks(SUITE, manifest_path=mpath)
    checks["manifest_binding_selects"] = (len(mtasks) == 8
                                          and mrec["mode"] == "manifest")
    manifest["suite_sha256"] = "0" * 64
    mpath.write_text(json.dumps(manifest, sort_keys=True))
    try:
        qtv.select_tasks(SUITE, manifest_path=mpath)
        checks["manifest_wrong_suite_hash_rejected"] = False
    except ValueError:
        checks["manifest_wrong_suite_hash_rejected"] = True
    bad = json.loads(json.dumps(manifest))
    bad["suite_sha256"] = SUITE["content_sha256"]
    bad["arms"]["candidate"] = bad["arms"]["candidate"][:-1]
    mpath.write_text(json.dumps(bad, sort_keys=True))
    try:
        qtv.select_tasks(SUITE, manifest_path=mpath)
        checks["manifest_unpaired_rejected"] = False
    except ValueError:
        checks["manifest_unpaired_rejected"] = True


def scenario_paired_e2e(checks, base, work, store):
    run, receipt, rows, _ = _full_run(base, work, "e2e", store)
    trial = receipt["trial"]
    arms = trial["arms"]
    totals = {a: arms[a]["totals"] for a in arms}
    checks["e2e_registered"] = all(t["registered"] == 8
                                   for t in totals.values())
    checks["e2e_reference_all_pass"] = (
        totals["baseline"] == {"registered": 8, "measured": 8, "passed": 8,
                               "failed": 0, "infrastructure_failure": 0,
                               "unattempted": 0, "truncated": 0, "invalid": 0})
    checks["e2e_candidate_tables"] = (
        totals["candidate"] == {"registered": 8, "measured": 7, "passed": 2,
                                "failed": 5, "infrastructure_failure": 1,
                                "unattempted": 0, "truncated": 1, "invalid": 1})
    cand_infra = arms["candidate"]["infrastructure_failures"]
    checks["e2e_infra_table"] = (len(cand_infra) == 1
                                 and cand_infra[0]["id"] == "prose-0000")
    infra_rows = [r for r in rows if r["status"] == "error"]
    checks["e2e_infra_retry_once"] = (
        len(infra_rows) == 1 and infra_rows[0]["infrastructure_retries"] == 1)
    checks["e2e_invalid_reasons_table"] = (
        arms["candidate"]["invalid_reasons"].get("terminated_by_length") == 1)
    disc = trial["discordance"]
    checks["e2e_discordance_kinds"] = (
        disc["numeric"] == {"paired": 2, "baseline_only": 1,
                            "candidate_only": 0, "both_pass": 1, "neither": 0}
        and disc["python_tests"] == {"paired": 2, "baseline_only": 2,
                                     "candidate_only": 0, "both_pass": 0,
                                     "neither": 0}
        and disc["json_object"] == {"paired": 2, "baseline_only": 1,
                                    "candidate_only": 0, "both_pass": 1,
                                    "neither": 0}
        # prose-0000 unpaired (candidate infra failure): denominator keeps it,
        # discordance does not
        and disc["controlled_summary"] == {"paired": 1, "baseline_only": 1,
                                           "candidate_only": 0, "both_pass": 0,
                                           "neither": 0})
    agg = trial["discordance_aggregate"]
    checks["e2e_discordance_aggregate"] = (
        agg == {"paired": 7, "baseline_only": 5, "candidate_only": 0,
                "both_pass": 2, "neither": 0})
    checks["e2e_bounds_present"] = (
        trial["bounds"] is not None and trial["bounds"]["verdict"]
        in ("non_inferior", "not_established"))
    checks["e2e_truncated_row_invalid"] = all(
        r["invalid"] and r["score_reason"] == "terminated_by_length"
        for r in rows if r["id"] == "prose-0001"
        and r["arm"] == "candidate" and r["status"] == "ok")
    pair1_first = [r for r in rows if r["pair_index"] == 1
                   and r["order_index"] == 0]
    pair2_first = [r for r in rows if r["pair_index"] == 0
                   and r["order_index"] == 0]
    checks["e2e_order_alternates"] = (
        trial["arm_order"] == "alternating"
        and trial["arm_order_departure"] is None
        and len(pair1_first) == 1 and pair1_first[0]["arm"] == "candidate"
        and pair2_first[0]["arm"] == "baseline")
    seeds = {(r["pair_index"], r["seed"]) for r in rows}
    checks["e2e_pair_seed_identical"] = all(
        len([s for (p, s) in seeds if p == idx]) == 1
        for idx in range(8))
    checks["e2e_models_bound_per_arm"] = all(
        r["model"] == (REF_MODEL if r["arm"] == "baseline" else CAND_MODEL)
        for r in rows)
    checks["e2e_prompts_paired"] = all(
        len({r["prompt_sha256"] for r in rows if r["pair_index"] == p}) == 1
        for p in range(8))
    checks["e2e_receipt_complete_false"] = trial["complete"] is False
    checks["e2e_run_verdict_invalid_on_infra"] = run.verdict == "invalid"
    checks["e2e_transcript_complete"] = len(rows) == 16
    cost = trial["cost"]
    checks["e2e_cost_fields"] = (
        cost["envelope_s"] == 600.0 and cost["work_deadline_s"] == 540.0
        and cost["card_hours_envelope"] == round(600 / 3600, 4)
        and cost["card_hours_actual"] <= cost["card_hours_envelope"])
    checks["e2e_provenance_hashes"] = (
        trial["provenance"]["transcript_sha256"]
        == provenance.sha256_bytes(
            Path(run.dir_path, "trial-transcript.jsonl").read_bytes())
        and trial["provenance"]["manifest_sha256"] == run.manifest_sha256
        and trial["schedule_sha256"] == qts.schedule_sha256(
            qtv.select_tasks(SUITE)[0])
        and trial["scorer_sha256"] == qts.module_sha256())
    manifest = json.loads(Path(run.dir_path, "manifest.json").read_text())
    checks["e2e_manifest_preregisters_pairs"] = (
        manifest["sha256"] == run.manifest_sha256
        and len(manifest["cells"]) == 16
        and any(n.startswith("trial-arm-models") for n in manifest["notes"]))
    counts = store.query(
        "SELECT COUNT(*) AS c FROM cells WHERE run_id=?", [run.run_id])[0]["c"]
    samples = store.query(
        "SELECT COUNT(*) AS c FROM samples WHERE run_id=?", [run.run_id])[0]["c"]
    checks["e2e_store_written"] = (counts == 16 and samples == 15)

    # overwrite refusal on the transcript (immutable evidence)
    envelope = qtv.Envelope(600.0, 60.0)
    transport = qtv.CompletionTransport(FakeTarget(base))
    try:
        qtv.run_trial(qtv.select_tasks(SUITE)[0], ["baseline", "candidate"],
                      [REF_MODEL, CAND_MODEL], transport, envelope,
                      Path(run.dir_path, "trial-transcript.jsonl"),
                      dict(SUITE["sampling"]), SUITE["seed"])
        checks["overwrite_refused"] = False
    except SystemExit as exc:
        checks["overwrite_refused"] = "refusing to overwrite" in str(exc)
    finally:
        envelope.stop()

    # sequential departure
    _, seq_receipt, seq_rows, _ = _full_run(base, work, "seq", store,
                                            per_kind=1,
                                            arm_order="sequential")
    checks["sequential_departure_recorded"] = (
        seq_receipt["trial"]["arm_order_departure"]
        == "sequential arms, not alternated"
        and all(r["order_index"] == (0 if r["arm"] == "baseline" else 1)
                for r in seq_rows))
    return trial, rows, run


def scenario_envelope(checks, base, work, store):
    Stub.delay = 0.35
    try:
        run, receipt, rows, _ = _full_run(
            base, work, "envelope", store,
            envelope_seconds=4.0, cleanup_reserve_s=1.0)
    finally:
        Stub.delay = 0.0
    trial = receipt["trial"]
    unatt = [r for r in rows if r["status"] == "unattempted"]
    measured = sum(t["totals"]["measured"] for t in trial["arms"].values())
    checks["envelope_partial_evidence"] = (
        trial["envelope_expired"] is True and trial["complete"] is False
        and len(unatt) > 0 and measured > 0
        and all(r["unattempted_reason"] == "envelope_exhausted" for r in unatt))
    checks["envelope_all_rows_checkpointed"] = len(rows) == 16
    checks["envelope_note_recorded"] = any(
        n.startswith("trial-envelope-expired") for n in run.notes)
    checks["envelope_reserve_never_work"] = (
        trial["cost"]["work_deadline_s"] == 3.0)


def scenario_dry_run(checks, base, work, suite_path=str(SUITE_PATH)):
    out = work / "dry"
    out.mkdir(exist_ok=True)
    args = _args(out, dry_run=True, suite=suite_path)
    buf = io.StringIO()
    with redirect_stdout(buf):
        run = qtv.run(protocol.QUALITY_TRIAL, FakeTarget(base), None, args)
    plan = json.loads(buf.getvalue())
    checks["dry_run_plan"] = (plan.get("dry_run") is True
                              and plan["pairs"] == 16
                              and plan["arm_models"]
                              == {"baseline": REF_MODEL,
                                  "candidate": CAND_MODEL})
    checks["dry_run_writes_nothing"] = not list(out.iterdir()) \
        and run.receipt_path is None


def scenario_plan(checks, work, e2e_receipt_path):
    # benchlib receipt feeds the planner; the tiny pilot's discordance
    # (numeric 1/2 reference-only) honestly flags loss beyond margin.
    pilot = qtp.load_pilot_receipt(e2e_receipt_path)
    plan = qtp.plan_trial(pilot, alpha=0.01, power=0.80)
    checks["plan_pilot_counts"] = (
        plan["kinds"]["numeric"]["n_pilot"] == 2
        and plan["kinds"]["numeric"]["b_reference_only"] == 1)
    checks["plan_flags_loss_beyond_margin"] = (
        plan["verdict"] == "infeasible"
        and "numeric" in plan["infeasible_endpoints"])
    checks["plan_frozen_never_below_floor"] = (
        plan["floor_per_kind"] >= 1004
        and all(r["frozen_n_per_kind"] >= plan["floor_per_kind"]
                for r in plan["kinds"].values()))

    def synthetic(rows, path):
        doc = {"trial": {"reference_arm": "baseline",
                         "candidate_arm": "candidate",
                         "discordance": {k: {"paired": n,
                                             "baseline_only": b,
                                             "candidate_only": c,
                                             "both_pass": 0, "neither": 0}
                                         for k, (n, b, c) in rows.items()},
                         "discordance_aggregate": {}}}
        Path(path).write_text(json.dumps(doc))
        return path

    zero = synthetic({"numeric": (50, 0, 0), "python_tests": (50, 0, 0),
                      "json_object": (50, 0, 0),
                      "controlled_summary": (50, 0, 0)}, work / "zero.json")
    plan_zero = qtp.plan_trial(qtp.load_pilot_receipt(zero))
    checks["plan_floor_only_grows"] = (
        plan_zero["verdict"] == "floor"
        and plan_zero["frozen_n_per_kind"] == plan_zero["floor_per_kind"]
        and plan_zero["floor_per_kind"] >= 1004
        and all(r["frozen_n_per_kind"] == plan_zero["floor_per_kind"]
                for r in plan_zero["kinds"].values()))

    inc = synthetic({"numeric": (10, 5, 5), "python_tests": (10, 0, 0),
                     "json_object": (10, 0, 0),
                     "controlled_summary": (10, 0, 0)}, work / "inc.json")
    plan_inc = qtp.plan_trial(qtp.load_pilot_receipt(inc))
    import math
    from statistics import NormalDist
    z = NormalDist().inv_cdf(0.99) + NormalDist().inv_cdf(0.80)
    want = math.ceil(z * z * 1.0 / (0.05 - 0.0) ** 2)  # D=1.0, loss 0
    checks["plan_increases_on_pilot"] = (
        plan_inc["verdict"] == "increased"
        and plan_inc["kinds"]["numeric"]["frozen_n_per_kind"]
        == max(plan_inc["floor_per_kind"], want))

    inf = synthetic({"numeric": (20, 10, 0), "python_tests": (20, 0, 0),
                     "json_object": (20, 0, 0),
                     "controlled_summary": (20, 0, 0)}, work / "inf.json")
    plan_inf = qtp.plan_trial(qtp.load_pilot_receipt(inf))
    checks["plan_infeasible_endpoint"] = (
        plan_inf["verdict"] == "infeasible"
        and "numeric" in plan_inf["infeasible_endpoints"])

    camp = {"discordance": {"reasoning": {"paired": 60, "hybrid_only": 2,
                                          "candidate_only": 1, "both_pass": 5,
                                          "neither": 52}},
            "arms": ["hybrid", "candidate"]}
    cpath = work / "campaign-shape.json"
    cpath.write_text(json.dumps(camp))
    loaded = qtp.load_pilot_receipt(cpath)
    checks["plan_campaign_shape_compat"] = (
        loaded["kinds"]["reasoning"] == (60, 2, 1)
        and loaded["reference_arm"] == "hybrid"
        and loaded["candidate_arm"] == "candidate")

    # CP bound sanity + the registered decision rule
    b0 = qtp.kind_bound(0, 0, 400)
    checks["cp_bound_zero_discordance"] = b0 <= 0.05
    verdict = qtp.decision([(0, 0, 400)] * 4)
    checks["decision_non_inferior_at_n400"] = verdict["verdict"] == "non_inferior"
    verdict_bad = qtp.decision([(20, 0, 100), (0, 0, 100), (0, 0, 100),
                                (0, 0, 100)])
    checks["decision_rejects_large_loss_bound"] = (
        verdict_bad["verdict"] == "not_established"
        and "never reported as inferiority" in verdict_bad["note"])

    # CLI surface: benchlib trial plan
    from benchlib import cli
    buf = io.StringIO()
    rc = 0
    try:
        with redirect_stdout(buf):
            rc = cli.trial(["plan", "--pilot-receipt", str(zero)])
    except SystemExit as exc:  # argparse paths
        rc = exc.code if isinstance(exc.code, int) else 1
    out = buf.getvalue()
    checks["cli_trial_plan_works"] = (
        rc == 0 and "frozen n:" in out and '"frozen_n_per_kind"' in out)


def scenario_determinism(checks, base, work, store):
    _, r1, rows1, _ = _full_run(base, work, "det-a", store)
    _, r2, rows2, _ = _full_run(base, work, "det-b", store)
    t1, c1 = _stable_view(r1, rows1)
    t2, c2 = _stable_view(r2, rows2)
    checks["deterministic_tables_and_hashes"] = (t1 == t2 and c1 == c2)
    checks["deterministic_provenance_shas"] = (
        r1["trial"]["schedule_sha256"] == r2["trial"]["schedule_sha256"]
        and r1["trial"]["scorer_sha256"] == r2["trial"]["scorer_sha256"]
        and r1["trial"]["suite"]["sha256"] == r2["trial"]["suite"]["sha256"])


# ---------------------------------------------------------------------------
# unittest driver
# ---------------------------------------------------------------------------

import os  # noqa: E402
import unittest  # noqa: E402
from unittest import mock  # noqa: E402


class QualityTrialScenarios(unittest.TestCase):
    """Runs every scenario once (they share a stub server, a store and receipts)."""

    results: dict = {}

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(prefix="qtrial-selftest-")
        work = Path(cls._tmp.name)
        cls._env = mock.patch.dict(os.environ, {"BENCHLIB_RUNTIME": str(work / "rt")})
        cls._env.start()
        server = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{server.server_address[1]}"
        store = open_store(work / "selftest.sqlite")
        res = cls.results = {}

        def scenario(name, fn, *args):
            res[name] = {}
            return fn(res[name], *args)

        try:
            scenario("scorers", scenario_scorers)
            scenario("suite_identity", scenario_suite_identity, work)
            scenario("paired_e2e", scenario_paired_e2e, base, work, store)
            e2e_trial_path = str(next((work / "e2e").rglob("receipt.json")))
            scenario("envelope", scenario_envelope, base, work, store)
            scenario("dry_run", scenario_dry_run, base, work)
            scenario("plan", scenario_plan, work, e2e_trial_path)
            scenario("determinism", scenario_determinism, base, work, store)
        finally:
            store.close()
            server.shutdown()
            server.server_close()

    @classmethod
    def tearDownClass(cls):
        cls._env.stop()
        cls._tmp.cleanup()

    def _check(self, name):
        checks = self.results.get(name)
        self.assertTrue(checks, f"scenario {name} recorded no predicates")
        for predicate, ok in sorted(checks.items()):
            with self.subTest(predicate=predicate):
                self.assertTrue(ok, predicate)

    def test_scorers(self):
        self._check("scorers")

    def test_suite_identity(self):
        self._check("suite_identity")

    def test_paired_end_to_end(self):
        self._check("paired_e2e")

    def test_envelope_expiry(self):
        self._check("envelope")

    def test_dry_run(self):
        self._check("dry_run")

    def test_trial_plan(self):
        self._check("plan")

    def test_determinism(self):
        self._check("determinism")


if __name__ == "__main__":
    unittest.main()
