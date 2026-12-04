"""Offline unit tests for benchlib.workloads.spec_decode (FakeTarget)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from benchlib.core import fixtures as fixtures_mod
from benchlib.core import provenance
from benchlib.core import store as store_mod
from benchlib.core.model import Fixture, Sample
from benchlib.workloads import spec_decode

BASE_TPS = 40.0


class FakeSpecTarget:
    """Warm-cache spec-decode model.

    * engagement receipt reports the arm's spec mode; with
      ``wrong_engagement`` the serial control reports an *engaged* mode
      (contaminated A/B) and fails the engagement gate;
    * decode speed: serial BASE_TPS, speculative arms 2.5x;
    * outputs are deterministic per prompt; with ``diverge`` the
      speculative arms emit different tokens than serial at temp 0.
    """

    name = "fake"
    host_id = "test"
    model_id = "fake-model"

    def __init__(self, diverge=False, wrong_engagement=False):
        self.diverge = diverge
        self.wrong_engagement = wrong_engagement
        self.seeds = {}
        self.sent = []

    def send(self, cell, sample_plan):
        self.sent.append(dict(cell))
        prompt = cell["prompt"]
        arm = cell.get("arm_mode", "serial")
        kind = cell.get("kind")
        ptoks = fixtures_mod.estimate_tokens(prompt)
        if kind == "seed":
            self.seeds[cell["cell_id"]] = prompt
            return Sample(status="ok", timing_source="fake",
                          prompt_tokens=ptoks, cached_tokens=ptoks,
                          completion_tokens=1, ttft_ms=5.0,
                          prefill_ms=5.0, decode_ms=5.0, total_ms=15.0,
                          engagement_json={"spec_mode":
                                           "off" if arm == "serial"
                                           else arm})
        cached = (ptoks if self.seeds.get(cell["cell_id"]) == prompt
                  else ptoks // 2)
        tps = BASE_TPS if arm == "serial" else BASE_TPS * 2.5
        out = prompt[:64]
        if self.diverge and arm != "serial":
            out = out + "|other-tokens"
        return Sample(status="ok", timing_source="fake",
                      prompt_tokens=ptoks, completion_tokens=100,
                      cached_tokens=cached, ttft_ms=50.0,
                      prefill_ms=100.0, decode_ms=100.0 / tps * 1000.0,
                      total_ms=200.0,
                      output_sha256=provenance.sha256_text(out),
                      engagement_json={"spec_mode":
                                       ("mtp" if (arm == "serial"
                                                  and self.wrong_engagement)
                                        else "off" if arm == "serial"
                                        else arm)})

    def clear_cache(self):
        return {"cleared": True}

    def engagement_receipt(self, cell):
        arm = cell.get("arm_mode", "serial")
        if self.wrong_engagement and arm == "serial":
            return {"spec_mode": "mtp"}
        return {"spec_mode": "off" if arm == "serial" else arm}

    def contention_receipt(self):
        return {"peer_processes": 0, "quiet": True}

    def close(self):
        pass


def make_store(tmp):
    st = store_mod.open_store(Path(tmp) / "bench.sqlite")
    text = ("Real transcript content about spec decoding acceptance rates "
            "and draft models, with plenty of words to fill buckets. " * 40)
    src = Path(tmp) / "fx.txt"
    src.write_text(text, encoding="utf-8")
    code = ("def bench_cache_hit(key):\n"
            "    return CACHE.get(key) is not None\n\n" * 24)
    src.write_text(text + "\n" + code, encoding="utf-8")
    st.write_fixtures([
        Fixture(
            corpus_id="default", fixture_id="docqa-512",
            sha256=fixtures_mod.content_hash(text), token_count=512,
            tokenizer_class="default", source_path=str(src),
            source_sha256=fixtures_mod.content_hash(text), tier="docqa",
            bucket_json={"tokens": 512}),
        Fixture(
            corpus_id="default", fixture_id="coding-512",
            sha256=fixtures_mod.content_hash(code), token_count=512,
            tokenizer_class="default", source_path=str(src),
            source_sha256=fixtures_mod.content_hash(code), tier="coding",
            bucket_json={"tokens": 512}),
    ])
    return st


def opts(**kw):
    base = dict(model_id="fake-model", purpose="candidate", reps=4,
                arms=["serial", "mtp"], contexts=["512"],
                content_kinds=["docqa"], output_target=100)
    base.update(kw)
    return spec_decode.Options(**base)


class SpecDecodeTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.store = make_store(Path(self._tmp.name))

    def test_engaged_arms_agree_run_valid(self):
        target = FakeSpecTarget()
        run = spec_decode.run(spec_decode.WORKLOAD, target,
                                 self.store, opts())
        self.assertEqual(run.verdict, "valid")
        measured = [c for c in self.store.query_cells(run.run_id)
                    if not c["is_warmup"]]
        mtp = [c for c in measured if c["arm"] == "mtp"]
        self.assertEqual(len(mtp), 4)
        for c in mtp:
            ta = c["cell_json"]["token_agreement"]
            self.assertTrue(ta["enforced"])
            self.assertEqual(ta["value"], 1.0)

    def test_diverged_arm_invalid(self):
        target = FakeSpecTarget(diverge=True)
        run = spec_decode.run(spec_decode.WORKLOAD, target,
                                 self.store, opts())
        self.assertEqual(run.verdict, "invalid")
        mtp = [c for c in self.store.query_cells(run.run_id)
               if c["arm"] == "mtp" and not c["is_warmup"]]
        self.assertTrue(mtp)
        for c in mtp:
            self.assertEqual(c["verdict"], "invalid")
            self.assertIn("token_agreement", c["invalid_reason"])
            self.assertEqual(c["cell_json"]["token_agreement"]["value"], 0.0)

    def test_unengaged_control_fails_closed(self):
        target = FakeSpecTarget(wrong_engagement=True)
        run = spec_decode.run(spec_decode.WORKLOAD, target,
                                 self.store, opts())
        self.assertEqual(run.verdict, "invalid")
        serial = [c for c in self.store.query_cells(run.run_id)
                  if c["arm"] == "serial" and not c["is_warmup"]]
        for c in serial:
            self.assertIn("engagement", c["invalid_reason"])

    def test_no_serial_arm_fails_closed(self):
        target = FakeSpecTarget()
        run = spec_decode.run(spec_decode.WORKLOAD, target,
                                 self.store, opts(arms=["mtp"]))
        self.assertEqual(run.verdict, "invalid")
        c = [c for c in self.store.query_cells(run.run_id)
             if not c["is_warmup"]][0]
        self.assertIn("serial arm absent", c["invalid_reason"])

    def test_inwindow_paired_vs_serial(self):
        with tempfile.TemporaryDirectory() as out:
            target = FakeSpecTarget()
            run = spec_decode.run(
                spec_decode.WORKLOAD, target, self.store,
                opts(out_dir=out))
            receipt = Path(out) / run.run_id / "receipt.json"
            self.assertTrue(receipt.exists())
            import json
            doc = json.loads(receipt.read_text(encoding="utf-8"))
            self.assertEqual(doc["workload"], "spec-decode")
            paired = doc["paired_vs_serial"]["512"]["docqa"]
            self.assertIn("mtp", paired)
            st = paired["mtp"]
            self.assertGreater(st["n"], 0)
            # fake: candidate 100 tps vs serial 40 tps -> mean delta +60
            self.assertAlmostEqual(st["mean_delta"], 60.0, places=6)
            self.assertEqual(doc["agreement_enforced"], True)

    def test_content_kinds_pair_per_kind(self):
        target = FakeSpecTarget()
        run = spec_decode.run(
            spec_decode.WORKLOAD, target, self.store,
            opts(content_kinds=["docqa", "coding"]))
        self.assertEqual(run.verdict, "valid")
        measured = [c for c in self.store.query_cells(run.run_id)
                    if not c["is_warmup"]]
        ids = {c["cell_id"] for c in measured}
        self.assertEqual(len(ids), len(measured))
        for c in measured:
            self.assertIn(c["cell_json"]["arm_mode"], ("serial", "mtp"))
        with tempfile.TemporaryDirectory() as out:
            run2 = spec_decode.run(
                spec_decode.WORKLOAD, target, self.store,
                opts(content_kinds=["docqa", "coding"], out_dir=out))
            import json
            receipt = Path(out) / run2.run_id / "receipt.json"
            doc = json.loads(receipt.read_text(encoding="utf-8"))
            self.assertEqual(doc["profile"], "override")
            self.assertTrue(doc["profile_overridden"])
            for kind in ("docqa", "coding"):
                st = doc["paired_vs_serial"]["512"][kind]["mtp"]
                self.assertGreater(st["n"], 0)

    def test_unknown_content_kind_fails_closed(self):
        with self.assertRaises(ValueError):
            spec_decode.run(
                spec_decode.WORKLOAD, FakeSpecTarget(), self.store,
                opts(content_kinds=["haiku"]))

    def test_house_profile_default_buckets(self):
        target = FakeSpecTarget()
        run = spec_decode.run(
            spec_decode.WORKLOAD, target, self.store, opts(contexts=None))
        buckets = sorted({c["context_bucket"]
                          for c in self.store.query_cells(run.run_id)})
        self.assertEqual(buckets, ["16k", "32k", "4k", "64k"])

    def test_launch_config_cross_check_fails_closed(self):
        class MtpOnlyTarget(FakeSpecTarget):
            def settings_receipt(self):
                return ({"args": {"mtp": True},
                         "spec": {"mtp": True},
                         "spec_arms": ["mtp"]}, "fake-config")
        target = MtpOnlyTarget()
        run = spec_decode.run(
            spec_decode.WORKLOAD, target, self.store,
            opts(arms=["serial", "mtp", "dflash"]))
        self.assertEqual(run.verdict, "invalid")
        dflash = [c for c in self.store.query_cells(run.run_id)
                  if c["arm"] == "dflash" and not c["is_warmup"]]
        self.assertTrue(dflash)
        for c in dflash:
            self.assertEqual(c["verdict"], "invalid")
            self.assertIn("not present in engine launch config",
                          c["invalid_reason"])
        mtp = [c for c in self.store.query_cells(run.run_id)
               if c["arm"] == "mtp" and not c["is_warmup"]]
        for c in mtp:
            self.assertEqual(c["verdict"], "valid")
        self.assertEqual(run.settings["spec_arms"], ["mtp"])
        self.assertEqual(run.settings_source, "fake-config")

    def test_no_settings_keeps_current_gates(self):
        target = FakeSpecTarget()
        run = spec_decode.run(spec_decode.WORKLOAD, target,
                                 self.store, opts())
        self.assertEqual(run.verdict, "valid")
        self.assertIsNone(run.settings)
        self.assertIn("settings-missing", run.notes)
