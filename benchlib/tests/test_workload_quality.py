"""Offline unit tests for benchlib.evals.gate (FakeTarget)."""
from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path

from benchlib.core import fixtures as fixtures_mod
from benchlib.core import provenance
from benchlib.core import store as store_mod
from benchlib.core.model import Fixture, Sample
from benchlib.evals import gate as quality_gate


class FakeQualityTarget:
    """Echoes the planted needle back (answer correct) or returns a wrong
    answer; reports the model class as its engagement receipt."""

    name = "fake"
    host_id = "test"
    model_id = "qwen3-thinking-235b"

    def __init__(self, answer_correct=True):
        self.answer_correct = answer_correct
        self.sent = []

    def send(self, cell, sample_plan):
        self.sent.append(dict(cell))
        prompt = cell["prompt"]
        m = re.search(r"NEEDLE-[0-9a-f]{16}", prompt)
        answer = m.group(0) if (m and self.answer_correct) \
            else "I do not know"
        ptoks = fixtures_mod.estimate_tokens(prompt)
        return Sample(status="ok", timing_source="fake",
                      prompt_tokens=ptoks, completion_tokens=24,
                      cached_tokens=0, ttft_ms=500.0, prefill_ms=1000.0,
                      decode_ms=200.0, total_ms=1700.0,
                      output_sha256=provenance.sha256_text(answer),
                      correctness_json={"answer": answer},
                      engagement_json={"model_class": "reasoning"})

    def clear_cache(self):
        return {"cleared": True}

    def contention_receipt(self):
        return {"peer_processes": 0, "quiet": True}

    def close(self):
        pass


class AnswerTextTest(unittest.TestCase):
    def test_reads_the_answer_where_adapters_record_it(self):
        # Every serving adapter stores the reply as client_json.answer_text.
        sample = Sample(client_json={"answer_text": "NEEDLE-0123456789abcdef"})
        self.assertEqual(quality_gate.answer_text(sample),
                         "NEEDLE-0123456789abcdef")
        ok, payload = quality_gate.score_answer(
            sample, "NEEDLE-0123456789abcdef")
        self.assertTrue(ok)
        self.assertTrue(payload["answer_present"])


def make_store(tmp):
    st = store_mod.open_store(Path(tmp) / "bench.sqlite")
    text = ("Real document prose about cache hierarchies and schedulers "
            "with plenty of words to reach small bucket targets. " * 20)
    src = Path(tmp) / "fx.txt"
    src.write_text(text, encoding="utf-8")
    st.write_fixtures([Fixture(
        corpus_id="default", fixture_id="docqa-512",
        sha256=fixtures_mod.content_hash(text), token_count=512,
        tokenizer_class="default", source_path=str(src),
        source_sha256=fixtures_mod.content_hash(text), tier="docqa",
        bucket_json={"tokens": 512})])
    return st


def opts(**kw):
    base = dict(model_id="qwen3-thinking-235b", purpose="quality", reps=4,
                arms=["candidate"], contexts=["512"], tier="docqa",
                output_target=64)
    base.update(kw)
    return quality_gate.Options(**base)


class QualityGateTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.store = make_store(Path(self._tmp.name))

    def test_passing_needle_run_valid(self):
        with tempfile.TemporaryDirectory() as out:
            target = FakeQualityTarget()
            run = quality_gate.run(quality_gate.WORKLOAD, target,
                                   self.store, opts(out_dir=out))
            self.assertEqual(run.verdict, "valid")
            doc = json.loads((Path(out) / run.run_id / "receipt.json")
                             .read_text(encoding="utf-8"))
            self.assertEqual(doc["pass_rate"], {"passed": 4, "total": 4})
            self.assertEqual(doc["thinking_policy"]["class"], "reasoning")
            measured = [c for c in self.store.query_cells(run.run_id)
                        if not c["is_warmup"]]
            for c in measured:
                self.assertTrue(c["cell_json"]["scorer"]["found"])

    def test_prompt_contains_planted_needle(self):
        target = FakeQualityTarget()
        run = quality_gate.run(quality_gate.WORKLOAD, target, self.store,
                               opts())
        needle = quality_gate.needle_for(Fixture(fixture_id="docqa-512"),
                                         "512")
        prompts = [c["prompt"] for c in target.sent]
        self.assertTrue(prompts)
        for p in prompts:
            self.assertIn(needle, p)
            self.assertIn("Question:", p)

    def test_missed_needle_invalidates(self):
        target = FakeQualityTarget(answer_correct=False)
        run = quality_gate.run(quality_gate.WORKLOAD, target, self.store,
                               opts())
        self.assertEqual(run.verdict, "invalid")
        c = [c for c in self.store.query_cells(run.run_id)
             if not c["is_warmup"]][0]
        self.assertIn("needle-retrieval", c["invalid_reason"])
        self.assertFalse(c["cell_json"]["scorer"]["found"])

    def test_unknown_model_class_fails_closed(self):
        target = FakeQualityTarget()
        run = quality_gate.run(quality_gate.WORKLOAD, target, self.store,
                               opts(model_id="mystery-70b"))
        self.assertEqual(run.verdict, "invalid")
        c = [c for c in self.store.query_cells(run.run_id)
             if not c["is_warmup"]][0]
        self.assertIn("thinking-budget policy missing", c["invalid_reason"])

    def test_operator_override_rescues_unknown_model(self):
        target = FakeQualityTarget()
        policy = {"class": "instruct", "thinking": False,
                  "thinking_budget": 0, "answer_reserve_tokens": 512}

        class InstructTarget(FakeQualityTarget):
            def send(self, cell, sample_plan):
                s = super().send(cell, sample_plan)
                s.engagement_json = {"model_class": "instruct"}
                return s

        run = quality_gate.run(quality_gate.WORKLOAD, InstructTarget(),
                               self.store,
                               opts(model_id="mystery-70b",
                                    thinking_policy=policy))
        self.assertEqual(run.verdict, "valid")

    def test_unimplemented_scorer_rejected(self):
        target = FakeQualityTarget()
        with self.assertRaises(ValueError):
            quality_gate.run(quality_gate.WORKLOAD, target, self.store,
                             opts(scorer="mmlu"))

    def test_eval_scorer_needs_direct_engine_access(self):
        # gsm8k/humaneval go to the engine directly; a send-only target
        # cannot run them.
        with self.assertRaisesRegex(ValueError, "raw_post"):
            quality_gate.run(quality_gate.WORKLOAD, FakeQualityTarget(),
                             self.store, opts(scorer="gsm8k", arms=["completion"]))


if __name__ == "__main__":
    unittest.main()
