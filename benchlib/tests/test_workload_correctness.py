"""Offline behavioral tests for the correctness workload (L1 gates).

Driven through ``benchlib.cli.run([...], target=<fake>)`` (the public entry
point) against a deterministic in-process fake engine with direct access
(``raw_post`` + ``timed``). Assertions are on the run verdict, the exit code,
and the receipt (per-cell verdicts/invalid reasons and the summary), never on
private helpers. No network; the runtime root, record store and run
directories live in a temp dir.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from benchlib import cli
from benchlib.core import fixtures as fixtures_mod
from benchlib.core.model import Fixture
from benchlib.core.store import open_store
from benchlib.workloads import correctness

MODEL = "fake-model"
SHORT_PROBES = 36          # lengths 2-16, 24, 32, 64 at offsets 0 and 40
AGREEMENT_PROBES = 8
LEAK_PROBES = 10


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class FakeEngine:
    """A deterministic engine reached directly (vLLM-like routes).

    * ``/tokenize``: one token per character.
    * ``/v1/completions`` with ``prompt_logprobs``: a causal per-position
      logprob (depends on the previous and current token only), so prefixes
      of one sequence agree exactly. Knobs: ``lp_scale`` (a requantized model's
      higher NLL), ``lp_shift_lengths`` (finite but wrong values for prompts of
      those lengths), ``nan_lengths`` (non-finite values).
    * ``/v1/completions`` generation: a text that is a function of the prompt
      ids. ``diverge_gens``: the first N generations differ at char 0.
      ``leak``: output follows the previous chat request. ``noisy``: output
      varies run to run independently of the previous request.
    * ``/v1/chat/completions``: agreement probes and leak fillers (text from
      the prompt; ``diverge_chats`` alters the first N), the residue copy task
      (copies the document; ``prefix_cache`` reports cached tokens on a repeat)
      and the long-prompt probe (``long_fail`` crashes it).
    """

    name = "fake-engine"
    host_id = "test"
    model = MODEL
    model_id = MODEL

    def __init__(self, *, diverge_gens=0, diverge_chats=0, lp_scale=1.0,
                 lp_shift_lengths=(), nan_lengths=(), gen_fail_lengths=(),
                 spec=None, leak=False, noisy=False, long_fail=False,
                 prefix_cache=True, broken_pads=(), block_size=None,
                 empty_chat=False, quiet=True):
        self.diverge_gens = diverge_gens
        self.diverge_chats = diverge_chats
        self.lp_scale = lp_scale
        self.lp_shift_lengths = set(lp_shift_lengths)
        self.nan_lengths = set(nan_lengths)
        self.gen_fail_lengths = set(gen_fail_lengths)
        self.spec = spec
        self.leak = leak
        self.noisy = noisy
        self.long_fail = long_fail
        self.prefix_cache = prefix_cache
        self.broken_pads = set(broken_pads)
        self.block_size = block_size
        self.empty_chat = empty_chat
        self.quiet = quiet
        self.gen_calls = 0
        self.chat_calls = 0
        self.last_chat = ""
        self.seen = set()
        self.calls = []
        self.timed_calls = 0

    # -- engine-direct interface --------------------------------------------
    def raw_post(self, path, body, timeout=None):
        self.calls.append(path)
        if path == "/tokenize":
            return 200, {"tokens": [ord(c) % 251 + 1 for c in body["prompt"]]}
        if path == "/v1/completions":
            ids = list(body["prompt"])
            if "prompt_logprobs" in body:
                return self._prompt_logprobs(ids)
            return self._generate(ids)
        if path == "/v1/chat/completions":
            return self._chat(body)
        return 404, {"error": "no such route"}

    def timed(self, fn):
        self.timed_calls += 1
        result = fn()
        delta = {"timing_source": "fake-engine", "ttft_ms": 12.0,
                 "decode_ms": 100.0, "decode_tps": 50.0,
                 "completion_tokens": 5}
        if self.spec is not None:
            delta["spec_decode"] = dict(self.spec)
        return result, delta

    def contention_receipt(self):
        return {"peer_processes": 0 if self.quiet else ["intruder"],
                "quiet": self.quiet}

    def settings_receipt(self):
        settings = ({"resolved_block_size": self.block_size}
                    if self.block_size else {})
        return settings, "fake-engine"

    # -- behaviors -------------------------------------------------------------
    def _logprob(self, ids, i):
        if len(ids) in self.nan_lengths:
            return float("nan")
        value = -(0.25 + ((ids[i - 1] * 31 + ids[i] * 7) % 13) / 8.0)
        value *= self.lp_scale
        if len(ids) in self.lp_shift_lengths:
            value += 3.0
        return value

    def _prompt_logprobs(self, ids):
        plp = [None] + [{str(ids[i]): {"logprob": self._logprob(ids, i),
                                       "rank": 1}}
                        for i in range(1, len(ids))]
        return 200, {"choices": [{"text": "x", "prompt_logprobs": plp,
                                  "finish_reason": "length"}]}

    def _generate(self, ids):
        if len(ids) in self.gen_fail_lengths:
            return 500, {"error": "internal error"}
        self.gen_calls += 1
        text = f" continuation {sum(ids) % 9973} after {len(ids)} tokens"
        if self.gen_calls <= self.diverge_gens:
            text = "#" + text
        if self.leak:
            text += " | " + self.last_chat[:12]
        if self.noisy:
            text += f" v{self.gen_calls % 3}"
        return 200, {"choices": [{"text": text, "finish_reason": "length"}]}

    def _chat(self, body):
        content = body["messages"][0]["content"]
        thinking = bool((body.get("chat_template_kwargs") or {})
                        .get("enable_thinking"))
        self.last_chat = content
        usage = {"prompt_tokens": len(content) // 4, "completion_tokens": 5}
        reasoning = ""
        if content.startswith("Document:\n\n"):
            # residue: copy the document; prompt length grows by one per pad
            pad = (len(content) - len(content.rstrip("x "))) // 2
            text = content[len("Document:\n\n"):][:400]
            if pad in self.broken_pads:
                text = "zzzz qqqq " * 20
            cached = 0
            if self.prefix_cache and content in self.seen:
                cached = 16
            self.seen.add(content)
            usage = {"prompt_tokens": len(content) // 2,
                     "prompt_tokens_details": {"cached_tokens": cached}}
            reasoning = "Copying the document." if thinking else ""
        elif content.endswith("what is this document about?"):
            if self.long_fail:
                raise RuntimeError("engine crashed: out of memory")
            text = "It is about a river town."
        else:
            self.chat_calls += 1
            text = f"Reply {_sha(content)[:10]} to the request."
            if self.chat_calls <= self.diverge_chats:
                text = "#" + text
            if self.empty_chat:
                text = ""
        message = {"role": "assistant", "content": text,
                   "reasoning_content": reasoning}
        return 200, {"choices": [{"message": message, "finish_reason": "stop"}],
                     "usage": usage}


DOC_TEXT = " ".join(
    f"Entry {i}: the harbour ledger records cargo number {i * 7} unloaded "
    f"at pier {i % 9} before noon." for i in range(120))


class CorrectnessBase(unittest.TestCase):
    """Env-scoped runtime, a tmp record store holding a docqa fixture (for the
    residue and long-prompt phases), and a CLI runner."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.rt = self.tmp / "runtime"
        self.rt.mkdir()
        env = mock.patch.dict(os.environ, {"BENCHLIB_RUNTIME": str(self.rt)})
        env.start()
        self.addCleanup(env.stop)
        self.db = self.tmp / "bench.sqlite"
        self.out = self.tmp / "runs"
        src = self.tmp / "docqa.txt"
        src.write_text(DOC_TEXT, encoding="utf-8")
        st = open_store(self.db)
        try:
            st.write_fixtures([Fixture(
                corpus_id="default", fixture_id="docqa-512",
                sha256=fixtures_mod.content_hash(DOC_TEXT), token_count=512,
                tokenizer_class="default", source_path=str(src),
                source_sha256=fixtures_mod.content_hash(DOC_TEXT),
                tier="docqa", bucket_json={"tokens": 512})])
        finally:
            st.close()

    def run_cli(self, engine, *flags):
        """-> (exit code, receipt dict, run_id)."""
        argv = ["--class", "correctness", "--target", "openai",
                "--model", MODEL, "--db", str(self.db),
                "--out-dir", str(self.out), *flags]
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli.run(argv, target=engine)
        line = json.loads(buf.getvalue())
        receipt = json.loads(Path(line["receipt"]).read_text(encoding="utf-8"))
        self.assertEqual(receipt["verdict"], line["verdict"])
        return code, receipt, line["run_id"]

    @staticmethod
    def cells(receipt, prefix=""):
        return {c["cell_id"]: c for c in receipt["cells"]
                if c["cell_id"].startswith(prefix)}

    def assert_all_valid(self, receipt, prefix):
        cells = self.cells(receipt, prefix)
        self.assertTrue(cells, prefix)
        bad = {k: c["invalid_reason"] for k, c in cells.items()
               if c["verdict"] != "valid"}
        self.assertEqual(bad, {})

    def reference(self, **kw):
        code, receipt, run_id = self.run_cli(FakeEngine(**kw))
        self.assertEqual(code, 0, receipt["summary"]["invalid_cells"])
        return run_id


class TestShortPrompt(CorrectnessBase):

    def test_clean_engine_passes_and_records_every_probe(self):
        engine = FakeEngine()
        code, receipt, _ = self.run_cli(engine)
        self.assertEqual(code, 0)
        self.assertEqual(receipt["verdict"], "valid")
        self.assertEqual(len(self.cells(receipt, "short.")), SHORT_PROBES)
        self.assertEqual(len(self.cells(receipt, "agree.")), AGREEMENT_PROBES)
        self.assertEqual(len(receipt["cells"]), SHORT_PROBES + AGREEMENT_PROBES)
        summary = receipt["summary"]
        self.assertEqual(summary["plan"]["phases"], ["short-prompt", "agreement"])
        self.assertEqual(summary["short_prompt"]["probes"], SHORT_PROBES)
        self.assertEqual(summary["short_prompt"]["failed"], [])
        prefix = summary["prompt_logprob_prefix"]
        self.assertEqual(prefix["reference"], {"0": 64, "40": 64})
        self.assertEqual(prefix["worst_mad"], 0.0)
        self.assertEqual(prefix["worst_max"], 0.0)
        self.assertEqual(summary["invalid_cells"], [])
        self.assertIn("short.2@0", self.cells(receipt))
        self.assertIn("short.64@40", self.cells(receipt))
        # no reference: agreement is recorded, nothing is judged against one
        self.assertEqual(summary["short_prompt"]["early_divergence"], [])
        self.assertEqual(summary["agreement"]["early_divergence"], [])

    def test_non_finite_prompt_logprobs_fail_their_probes(self):
        code, receipt, _ = self.run_cli(FakeEngine(nan_lengths={7}))
        self.assertEqual(code, 2)
        self.assertEqual(receipt["verdict"], "invalid")
        cells = self.cells(receipt, "short.")
        for cid in ("short.7@0", "short.7@40"):
            self.assertEqual(cells[cid]["verdict"], "invalid")
            self.assertIn("non-finite prompt logprob",
                          cells[cid]["invalid_reason"])
        self.assertEqual(sorted(receipt["summary"]["short_prompt"]["failed"]),
                         ["short.7@0", "short.7@40"])
        others = [c for k, c in cells.items() if k not in ("short.7@0", "short.7@40")]
        self.assertTrue(all(c["verdict"] == "valid" for c in others))
        self.assert_all_valid(receipt, "agree.")

    def test_generation_http_error_fails_the_probe(self):
        code, receipt, _ = self.run_cli(FakeEngine(gen_fail_lengths={3}))
        self.assertEqual(code, 2)
        cells = self.cells(receipt, "short.3@")
        self.assertEqual(len(cells), 2)
        for c in cells.values():
            self.assertEqual(c["verdict"], "invalid")
            self.assertIn("generation HTTP 500", c["invalid_reason"])

    def test_finite_but_inconsistent_prefix_logprobs_fail(self):
        # Lengths 5 and 6 return logprobs 3 nats away from the longest probe
        # at the same offset (finite, so only the prefix check can see it).
        code, receipt, _ = self.run_cli(FakeEngine(lp_shift_lengths={5, 6}))
        self.assertEqual(code, 2)
        bad = {"short.5@0", "short.5@40", "short.6@0", "short.6@40"}
        cells = self.cells(receipt, "short.")
        for cid in bad:
            self.assertEqual(cells[cid]["verdict"], "invalid")
            self.assertIn("disagree with the longest probe",
                          cells[cid]["invalid_reason"])
        for cid, c in cells.items():
            if cid not in bad:
                self.assertEqual(c["verdict"], "valid", cid)
        prefix = receipt["summary"]["prompt_logprob_prefix"]
        self.assertAlmostEqual(prefix["probes"]["short.5@0"]["mad"], 3.0)
        self.assertAlmostEqual(prefix["worst_max"], 3.0)
        self.assertNotIn("report_only", prefix)

    def test_small_prefix_drift_within_limits_passes(self):
        # 0.5 nats is inside both limits (mean 1.0, max 3.0)
        class Drift(FakeEngine):
            def _logprob(self, ids, i):
                v = super()._logprob(ids, i)
                return v + 0.5 if len(ids) == 9 else v
        code, receipt, _ = self.run_cli(Drift())
        self.assertEqual(code, 0)
        self.assertAlmostEqual(
            receipt["summary"]["prompt_logprob_prefix"]["worst_mad"], 0.5)

    def test_report_only_prefix_consistency_records_instead_of_gating(self):
        code, receipt, run_id = self.run_cli(
            FakeEngine(lp_shift_lengths={5, 6}),
            "--report-only", "prefix-consistency")
        self.assertEqual(code, 0)
        self.assertEqual(receipt["verdict"], "valid")
        prefix = receipt["summary"]["prompt_logprob_prefix"]
        self.assertTrue(prefix["report_only"])
        self.assertEqual(sorted(e["cell"] for e in prefix["exceeded"]),
                         ["short.5@0", "short.5@40", "short.6@0", "short.6@40"])
        self.assertEqual(receipt["summary"]["plan"]["report_only"],
                         "prefix-consistency")
        st = open_store(self.db)
        try:
            row = st.query("SELECT notes_json FROM runs WHERE run_id=?", [run_id])
        finally:
            st.close()
        self.assertIn("report-only:prefix-consistency", json.dumps(row))

    def test_report_only_does_not_excuse_non_finite_values(self):
        code, receipt, _ = self.run_cli(
            FakeEngine(nan_lengths={7}), "--report-only", "prefix-consistency")
        self.assertEqual(code, 2)
        self.assertEqual(self.cells(receipt)["short.7@0"]["verdict"], "invalid")

    def test_unknown_report_only_check_is_rejected(self):
        with self.assertRaises(ValueError):
            self.run_cli(FakeEngine(), "--report-only", "agreement")

    def test_contention_fails_every_cell_closed(self):
        code, receipt, _ = self.run_cli(FakeEngine(quiet=False))
        self.assertEqual(code, 2)
        for c in receipt["cells"]:
            self.assertEqual(c["verdict"], "invalid")
            self.assertTrue(c["invalid_reason"].startswith("contention:"))


class TestReferenceAgreement(CorrectnessBase):

    def test_identical_rerun_agrees_with_reference(self):
        ref = self.reference()
        code, receipt, _ = self.run_cli(FakeEngine(), "--reference-run", ref)
        self.assertEqual(code, 0)
        summary = receipt["summary"]
        self.assertEqual(summary["plan"]["reference_run"], ref)
        self.assertEqual(summary["short_prompt"]["early_divergence"], [])
        self.assertEqual(summary["short_prompt"]["early_divergence_fraction"], 0.0)
        rows = summary["agreement"]["divergence"]
        self.assertEqual(len(rows), AGREEMENT_PROBES)
        self.assertTrue(all(r["diverge_at_char"] == -1 for r in rows))

    def test_minority_short_probe_divergence_is_recorded_not_failed(self):
        ref = self.reference()
        code, receipt, _ = self.run_cli(FakeEngine(diverge_gens=10),
                                        "--reference-run", ref)
        self.assertEqual(code, 0)
        sp = receipt["summary"]["short_prompt"]
        self.assertEqual(len(sp["early_divergence"]), 10)
        self.assertAlmostEqual(sp["early_divergence_fraction"], 10 / SHORT_PROBES)

    def test_majority_short_probe_divergence_fails(self):
        ref = self.reference()
        code, receipt, _ = self.run_cli(FakeEngine(diverge_gens=30),
                                        "--reference-run", ref)
        self.assertEqual(code, 2)
        sp = receipt["summary"]["short_prompt"]
        self.assertEqual(len(sp["early_divergence"]), 30)
        cells = self.cells(receipt, "short.")
        invalid = {k for k, c in cells.items() if c["verdict"] == "invalid"}
        self.assertEqual(invalid, set(sp["early_divergence"]))
        for k in invalid:
            self.assertIn("diverges from the reference within 16 chars on "
                          "30/36", cells[k]["invalid_reason"])
        # agreement probes are unaffected
        self.assert_all_valid(receipt, "agree.")

    def test_half_of_agreement_probes_diverging_passes(self):
        ref = self.reference()
        code, receipt, _ = self.run_cli(FakeEngine(diverge_chats=4),
                                        "--reference-run", ref)
        self.assertEqual(code, 0)
        self.assertEqual(len(receipt["summary"]["agreement"]["early_divergence"]), 4)

    def test_majority_of_agreement_probes_diverging_fails(self):
        ref = self.reference()
        code, receipt, _ = self.run_cli(FakeEngine(diverge_chats=5),
                                        "--reference-run", ref)
        self.assertEqual(code, 2)
        agree = self.cells(receipt, "agree.")
        invalid = [c for c in agree.values() if c["verdict"] == "invalid"]
        self.assertEqual(len(invalid), 5)
        for c in invalid:
            self.assertIn("5/8 probes", c["invalid_reason"])
        self.assert_all_valid(receipt, "short.")

    def test_unknown_reference_run_is_rejected(self):
        with self.assertRaises(ValueError):
            self.run_cli(FakeEngine(), "--reference-run", "no-such-run")

    def test_empty_generation_fails_agreement_probe(self):
        code, receipt, _ = self.run_cli(FakeEngine(empty_chat=True))
        self.assertEqual(code, 2)
        for c in self.cells(receipt, "agree.").values():
            self.assertEqual(c["invalid_reason"], "empty generated output")


class TestSpeculativeAcceptance(CorrectnessBase):

    SPEC = {"drafts": 10, "accepted_tokens": 12, "accepted_per_position": [6, 4, 2]}

    def test_acceptance_recorded_without_reference(self):
        code, receipt, _ = self.run_cli(FakeEngine(spec=self.SPEC))
        self.assertEqual(code, 0)
        ag = receipt["summary"]["agreement"]
        self.assertEqual(ag["drafts"], 80)
        self.assertAlmostEqual(ag["first_position_acceptance"], 0.6)
        self.assertAlmostEqual(ag["mean_acceptance_length"], 1 + 96 / 80)
        self.assertIsNone(ag["acceptance_problem"])

    def test_zero_acceptance_fails_without_reference(self):
        spec = {"drafts": 10, "accepted_tokens": 0, "accepted_per_position": [0]}
        code, receipt, _ = self.run_cli(FakeEngine(spec=spec))
        self.assertEqual(code, 2)
        for c in self.cells(receipt, "agree.").values():
            self.assertEqual(c["invalid_reason"],
                             "speculative acceptance collapsed to 0")

    def test_first_position_acceptance_below_80pct_of_control_fails(self):
        ref = self.reference(spec=self.SPEC)
        ok = {"drafts": 10, "accepted_tokens": 10, "accepted_per_position": [5, 5]}
        code, receipt, _ = self.run_cli(FakeEngine(spec=ok), "--reference-run", ref)
        self.assertEqual(code, 0)          # 0.5 / 0.6 = 83 %
        low = {"drafts": 10, "accepted_tokens": 6, "accepted_per_position": [4, 2]}
        code, receipt, _ = self.run_cli(FakeEngine(spec=low), "--reference-run", ref)
        self.assertEqual(code, 2)          # 0.4 / 0.6 = 67 %
        ag = receipt["summary"]["agreement"]
        self.assertAlmostEqual(ag["first_position_acceptance_ratio"], 0.4 / 0.6)
        for c in self.cells(receipt, "agree.").values():
            self.assertIn("first-position acceptance", c["invalid_reason"])


class TestWeightsChange(CorrectnessBase):

    def test_nll_within_limit_passes_and_agreement_is_not_gated(self):
        ref = self.reference()
        # every greedy output diverges (different weights), NLL +3 %
        engine = FakeEngine(lp_scale=1.03, diverge_gens=SHORT_PROBES,
                            diverge_chats=AGREEMENT_PROBES)
        code, receipt, run_id = self.run_cli(engine, "--reference-run", ref,
                                             "--weights-change")
        self.assertEqual(code, 0, receipt["summary"]["invalid_cells"])
        wc = receipt["summary"]["short_prompt"]["weights_change"]
        self.assertAlmostEqual(wc["nll_ratio"], 1.03, places=6)
        self.assertEqual(wc["max_ratio"], 1.05)
        self.assertEqual(sorted(wc["probes"]), ["short.64@0", "short.64@40"])
        self.assertEqual(wc["tokens"], 2 * 63)
        self.assertEqual(
            receipt["summary"]["short_prompt"]["early_divergence_fraction"], 1.0)
        self.assertEqual(len(receipt["summary"]["agreement"]["early_divergence"]),
                         AGREEMENT_PROBES)
        self.assertTrue(receipt["summary"]["plan"]["weights_change"])

    def test_nll_beyond_limit_fails_short_prompt_cells(self):
        ref = self.reference()
        code, receipt, _ = self.run_cli(FakeEngine(lp_scale=1.2),
                                        "--reference-run", ref, "--weights-change")
        self.assertEqual(code, 2)
        wc = receipt["summary"]["short_prompt"]["weights_change"]
        self.assertAlmostEqual(wc["nll_ratio"], 1.2, places=6)
        for c in self.cells(receipt, "short.").values():
            self.assertEqual(c["verdict"], "invalid")
            self.assertIn("paragraph NLL", c["invalid_reason"])
            self.assertIn("limit 1.05x", c["invalid_reason"])
        self.assert_all_valid(receipt, "agree.")

    def test_nll_report_only_records_without_gating(self):
        ref = self.reference()
        code, receipt, _ = self.run_cli(FakeEngine(lp_scale=1.2),
                                        "--reference-run", ref, "--weights-change",
                                        "--report-only", "weights-change-nll")
        self.assertEqual(code, 0, receipt["summary"]["invalid_cells"])
        wc = receipt["summary"]["short_prompt"]["weights_change"]
        self.assertAlmostEqual(wc["nll_ratio"], 1.2, places=6)
        self.assertTrue(wc["report_only"])
        self.assertTrue(wc["exceeded"])

    def test_nll_report_only_without_reference_still_fails_closed(self):
        code, receipt, _ = self.run_cli(FakeEngine(), "--weights-change",
                                        "--report-only", "weights-change-nll")
        self.assertEqual(code, 2)
        for c in self.cells(receipt, "short.").values():
            self.assertIn("needs a reference run", c["invalid_reason"])

    def test_nll_report_only_needs_weights_change(self):
        ref = self.reference()
        with self.assertRaises(ValueError):
            self.run_cli(FakeEngine(), "--reference-run", ref,
                         "--report-only", "weights-change-nll")

    def test_weights_change_without_reference_fails_closed(self):
        code, receipt, _ = self.run_cli(FakeEngine(), "--weights-change")
        self.assertEqual(code, 2)
        self.assertIsNone(
            receipt["summary"]["short_prompt"]["weights_change"]["nll_ratio"])
        for c in self.cells(receipt, "short.").values():
            self.assertIn("needs a reference run", c["invalid_reason"])


class TestLeakCheck(CorrectnessBase):

    def test_clean_engine_has_no_leak(self):
        code, receipt, _ = self.run_cli(FakeEngine(), "--leak-check")
        self.assertEqual(code, 0)
        leak = receipt["summary"]["leak"]
        self.assertEqual(leak["probes"], LEAK_PROBES)
        self.assertEqual(leak["leaking"], [])
        self.assertEqual(leak["noisy"], [])
        self.assertEqual(len(self.cells(receipt, "leak.")), LEAK_PROBES)
        self.assertIn("leak", receipt["summary"]["plan"]["phases"])

    def test_output_following_previous_request_fails(self):
        code, receipt, _ = self.run_cli(FakeEngine(leak=True), "--leak-check")
        self.assertEqual(code, 2)
        leak = receipt["summary"]["leak"]
        self.assertEqual(len(leak["leaking"]), LEAK_PROBES)
        for c in self.cells(receipt, "leak.").values():
            self.assertEqual(c["verdict"], "invalid")
            self.assertIn("depends on the previous request", c["invalid_reason"])
            # confirmed over the extra rounds: 2 x LEAK_ROUNDS outputs per filler
            self.assertIn("consistent over 6 rounds", c["invalid_reason"])

    def test_run_to_run_noise_is_recorded_not_judged(self):
        code, receipt, _ = self.run_cli(FakeEngine(noisy=True), "--leak-check")
        leak = receipt["summary"]["leak"]
        self.assertEqual(leak["leaking"], [])
        self.assertEqual(len(leak["noisy"]), LEAK_PROBES)
        self.assert_all_valid(receipt, "leak.")
        self.assertEqual(code, 0)


class TestLongPrompt(CorrectnessBase):

    def test_long_prompt_survives(self):
        engine = FakeEngine()
        code, receipt, _ = self.run_cli(engine, "--long-prompt", "4000")
        self.assertEqual(code, 0)
        lp = receipt["summary"]["long_prompt"]
        self.assertTrue(lp["ok"])
        self.assertEqual(lp["target_tokens"], 4000)
        self.assertGreater(lp["prompt_tokens"], 0)
        self.assertEqual(lp["ttft_ms"], 12.0)
        self.assertEqual(self.cells(receipt, "long.")["long.4000"]["verdict"],
                         "valid")
        self.assertEqual(receipt["summary"]["plan"]["phases"][-1], "long-prompt")

    def test_crashed_server_is_the_finding(self):
        code, receipt, _ = self.run_cli(FakeEngine(long_fail=True),
                                        "--long-prompt", "4000")
        self.assertEqual(code, 2)
        cell = self.cells(receipt, "long.")["long.4000"]
        self.assertEqual(cell["verdict"], "invalid")
        self.assertIn("long prompt failed", cell["invalid_reason"])
        self.assertIn("out of memory", cell["invalid_reason"])
        self.assertFalse(receipt["summary"]["long_prompt"]["ok"])
        self.assert_all_valid(receipt, "short.")


class TestResidueSweep(CorrectnessBase):

    def test_sweep_with_self_hits_passes_and_covers_the_block(self):
        code, receipt, _ = self.run_cli(FakeEngine(block_size=4),
                                        "--residue-sweep", "4")
        self.assertEqual(code, 0, receipt["summary"]["invalid_cells"])
        res = receipt["summary"]["residue"]
        self.assertEqual(res["lengths"], 4)
        self.assertEqual(res["self_hits"], 4)
        self.assertEqual(res["broken"], [])
        cov = res["prompt_coverage"]
        self.assertTrue(cov["consecutive"])
        self.assertEqual(cov["observed_lengths"], 4)
        self.assertEqual(cov["last"] - cov["first"], 3)
        self.assertEqual(cov["resolved_block_size"], 4)
        self.assertTrue(cov["full_block"])
        self.assertEqual(sorted(self.cells(receipt, "residue.")),
                         ["residue.0", "residue.1", "residue.2", "residue.3"])

    def test_sweep_without_captured_settings_does_not_crash(self):
        # settings_receipt() may return (None, source); the block size is then unknown.
        engine = FakeEngine(block_size=4)
        engine.settings_receipt = lambda: (None, "unavailable")
        code, receipt, _ = self.run_cli(engine, "--residue-sweep", "4")
        self.assertIsNone(receipt["summary"]["residue"]["prompt_coverage"]["resolved_block_size"])
        self.assertFalse(receipt["summary"]["residue"]["prompt_coverage"]["full_block"])

    def test_sweep_shorter_than_the_block_is_not_full_coverage(self):
        code, receipt, _ = self.run_cli(FakeEngine(block_size=16),
                                        "--residue-sweep", "3")
        self.assertEqual(code, 0)
        self.assertFalse(receipt["summary"]["residue"]["prompt_coverage"]["full_block"])

    def test_broken_copy_fails_its_length(self):
        code, receipt, _ = self.run_cli(FakeEngine(broken_pads={2}),
                                        "--residue-sweep", "4")
        self.assertEqual(code, 2)
        cells = self.cells(receipt, "residue.")
        self.assertEqual(cells["residue.2"]["verdict"], "invalid")
        self.assertIn("verbatim copy broken", cells["residue.2"]["invalid_reason"])
        for cid in ("residue.0", "residue.1", "residue.3"):
            self.assertEqual(cells[cid]["verdict"], "valid")
        self.assertEqual([b["pad"] for b in receipt["summary"]["residue"]["broken"]],
                         [2])

    def test_no_prefix_cache_self_hit_fails_closed(self):
        code, receipt, _ = self.run_cli(FakeEngine(prefix_cache=False),
                                        "--residue-sweep", "3")
        self.assertEqual(code, 2)
        self.assertEqual(receipt["summary"]["residue"]["self_hits"], 0)
        for c in self.cells(receipt, "residue.").values():
            self.assertIn("no prefix-cache self-hit", c["invalid_reason"])

    def test_thinking_policy_requires_a_visible_answer_and_reasoning(self):
        code, receipt, run_id = self.run_cli(FakeEngine(), "--residue-sweep", "2",
                                             "--thinking-policy", "reasoning")
        self.assertEqual(code, 0, receipt["summary"]["invalid_cells"])
        res = receipt["summary"]["residue"]
        self.assertTrue(res["thinking_policy"]["thinking"])
        # budget + answer reserve of the reasoning policy
        self.assertEqual(res["max_tokens"], 16384 + 1024)

        class NoReasoning(FakeEngine):
            def _chat(self, body):
                status, out = super()._chat(body)
                out["choices"][0]["message"]["reasoning_content"] = ""
                return status, out
        code, receipt, _ = self.run_cli(NoReasoning(), "--residue-sweep", "2",
                                        "--thinking-policy", "reasoning")
        self.assertEqual(code, 2)
        for c in self.cells(receipt, "residue.").values():
            self.assertIn("thinking mode not observed", c["invalid_reason"])


class TestEntryPoint(CorrectnessBase):

    def test_module_run_with_args_namespace(self):
        st = open_store(self.db)
        self.addCleanup(st.close)
        args = cli._args_ns({"model": MODEL, "out_dir": str(self.out),
                             "leak_check": True, "purpose": "baseline"})
        run = correctness.run(correctness.WORKLOAD, FakeEngine(), st, args)
        self.assertEqual(run.verdict, "valid")
        cells = st.query_cells(run.run_id)
        self.assertEqual(len(cells), SHORT_PROBES + AGREEMENT_PROBES + LEAK_PROBES)
        self.assertTrue(all(c["verdict"] == "valid" for c in cells))
        samples = st.query_samples(run.run_id)
        short = [s for s in samples if s["cell_id"] == "short.8@0"][0]
        cj = short["correctness_json"]
        if isinstance(cj, str):
            cj = json.loads(cj)
        self.assertEqual(cj["prompt_logprobs"], "ok")
        self.assertEqual(len(cj["prompt_logprob_values"]), 7)
        self.assertTrue(all(math.isfinite(v) for v in cj["prompt_logprob_values"]))

    def test_target_without_engine_access_is_rejected(self):
        class ChatOnly:
            name = "chat-only"
            host_id = "test"
            model = MODEL

            def raw_post(self, path, body, timeout=None):
                return 200, {}
        st = open_store(self.db)
        self.addCleanup(st.close)
        with self.assertRaises(ValueError):
            correctness.run(correctness.WORKLOAD, ChatOnly(), st,
                               cli._args_ns({"model": MODEL}))

    def test_dry_run_prints_the_plan_and_sends_nothing(self):
        engine = FakeEngine()
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli.run(["--class", "correctness", "--target", "openai",
                            "--model", MODEL, "--db", str(self.db),
                            "--out-dir", str(self.out), "--dry-run",
                            "--leak-check", "--long-prompt", "1000",
                            "--residue-sweep", "2"], target=engine)
        self.assertEqual(code, 0)
        self.assertEqual(engine.calls, [])
        plan = json.loads(buf.getvalue().split("\n}\n")[0] + "\n}")
        self.assertTrue(plan["dry_run"])
        self.assertEqual(plan["phases"], ["short-prompt", "agreement", "leak",
                                          "long-prompt", "residue"])
        self.assertEqual(plan["short_probes"], SHORT_PROBES)
        self.assertEqual(plan["agreement_probes"], AGREEMENT_PROBES)


if __name__ == "__main__":
    unittest.main()
