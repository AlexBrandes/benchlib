"""benchlib.fidelity + the ``fidelity`` quality-gate scorer, end to end on a fake vLLM."""
from __future__ import annotations

import json
import math
import os
import random
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from benchlib.core import store as store_mod
from benchlib.fidelity import metrics as M
from benchlib.fidelity import pack as P
from benchlib.fidelity import prompts as PR
from benchlib.fidelity import report as R
from benchlib.fidelity import tasks as T
from benchlib.evals import gate as quality_gate

VOCAB = 50
PROMPTS = [
    {"id": "prose-000", "kind": "prose", "source": "dolly", "source_id": 1,
     "messages": [{"role": "user", "content": "Write a haiku about rain."}],
     "thinking": False, "max_tokens": 12},
    {"id": "tools-000", "kind": "tools", "source": "bfcl-simple", "source_id": "s0",
     "messages": [{"role": "user", "content": "Area of a triangle 10 by 5?"}],
     "tools": [{"type": "function", "function": {"name": "area", "parameters": {}}}],
     "thinking": False, "max_tokens": 40},
]
WIKI = " ".join(f"w{i % 97}" for i in range(1100))


class FakeVllm:
    """Deterministic next-token distributions over a tiny vocabulary; ``noise``
    perturbs the logits like a quantized model would."""

    name = "fake-vllm"
    host_id = "test"
    model = "fake-model"

    def __init__(self, noise=0.0):
        self.noise = noise
        self.lock = threading.Lock()
        self.posts = []

    def _logits(self, ctx_last, pos):
        rng = random.Random(ctx_last * 1000 + pos)
        base = [rng.gauss(0, 2.0) for _ in range(VOCAB)]
        base[(ctx_last * 7 + 3) % VOCAB] += 4.0
        if self.noise:
            nrng = random.Random(ctx_last * 31 + pos * 17 + 5)
            base = [b + nrng.gauss(0, self.noise) for b in base]
        m = max(base)
        z = math.log(sum(math.exp(b - m) for b in base)) + m
        return [b - z for b in base]

    def _greedy(self, ids, n):
        out = list(ids)
        for _ in range(n):
            lp = self._logits(out[-1], len(out))
            out.append(max(range(VOCAB), key=lambda t: lp[t]))
        return out[len(ids):]

    def raw_post(self, path, body, timeout=None):
        with self.lock:
            self.posts.append((path, {k: v for k, v in body.items() if k != "prompt"}))
        if path == "/tokenize":
            text = (body["prompt"] if "prompt" in body else
                    json.dumps(body["messages"]) + json.dumps(body.get("tools")))
            return 200, {"tokens": [ord(c) % VOCAB for c in text][:2000],
                         "max_model_len": 100000}
        ids = body["prompt"]
        if body.get("prompt_logprobs"):
            k = body["prompt_logprobs"]
            plp = [None]
            for i in range(1, len(ids)):
                lp = self._logits(ids[i - 1], i)
                top = sorted(range(VOCAB), key=lambda t: -lp[t])[:k]
                entry = {str(t): {"logprob": lp[t]} for t in top}
                entry[str(ids[i])] = {"logprob": lp[ids[i]]}
                plp.append(entry)
            return 200, {"choices": [{"text": "", "prompt_logprobs": plp,
                                      "finish_reason": "length"}]}
        gen = self._greedy(ids, body["max_tokens"])
        return 200, {"choices": [{"text": "x", "finish_reason": "length",
                                  "logprobs": {"tokens": [f"token_id:{t}" for t in gen]}}]}

    def contention_receipt(self):
        return {"peer_processes": 0, "quiet": True}


def _args(out, **kw):
    base = dict(out_dir=out, purpose="quality", model="fake-model", arm=None,
                concurrency=["2"], dry_run=False, scorer="fidelity")
    base.update(kw)
    return SimpleNamespace(**base)


class TestMetrics(unittest.TestCase):

    def test_identical_distributions_have_zero_kl_and_agree(self):
        ref = {1: math.log(0.6), 2: math.log(0.3), 3: math.log(0.05)}
        r = M.position(ref, dict(ref), 2, 20)
        self.assertAlmostEqual(r["kl"], 0.0, places=9)
        self.assertTrue(r["same_top"])
        self.assertAlmostEqual(r["nll"], -math.log(0.3))
        self.assertAlmostEqual(r["dp"], 0.0)

    def test_tail_bucket_lower_bounds_full_kl(self):
        p = [0.5, 0.2, 0.1, 0.1, 0.05, 0.05]
        q = [0.3, 0.3, 0.1, 0.1, 0.1, 0.1]
        full = sum(a * math.log(a / b) for a, b in zip(p, q))
        ref = {i: math.log(v) for i, v in enumerate(p[:3])}
        cand = {i: math.log(v) for i, v in enumerate(q[:3])}
        r = M.position(ref, cand, 0, 3)
        self.assertLessEqual(r["kl"], full + 1e-12)
        self.assertGreater(r["kl"], 0.5 * full)

    def test_missing_candidate_token_uses_floor_and_counts(self):
        ref = {1: math.log(0.5), 2: math.log(0.4)}
        cand = {1: math.log(0.9), 3: math.log(0.05)}
        r = M.position(ref, cand, 1, 2)
        self.assertEqual(r["missing"], 1)


class TestPipeline(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.store = store_mod.open_store(self.tmp / "bench.sqlite")
        p1 = mock.patch.object(PR, "build_prompts", return_value=PROMPTS)
        p2 = mock.patch.object(P, "wikitext", return_value=WIKI)
        p3 = mock.patch.object(PR, "LONG_CHUNKS", 1)
        p4 = mock.patch.object(P, "LONG_TOKENS", 600)
        for p in (p1, p2, p3, p4):
            p.start()
            self.addCleanup(p.stop)
        self.pack_dir = self.tmp / "pack"
        P.init(self.pack_dir, pack_id="test", model={"hf_repo": "x/y", "revision": "r"},
               calibration_checks=[])
        os.environ["BENCHLIB_FIDELITY_PACK"] = str(self.pack_dir)
        self.addCleanup(os.environ.pop, "BENCHLIB_FIDELITY_PACK", None)

    def _run(self, engine, arms):
        run = quality_gate.run(quality_gate.WORKLOAD, engine, self.store,
                               _args(str(self.tmp / "out"), arms=arms))
        receipt = json.loads((self.tmp / "out" / run.run_id / "receipt.json").read_text())
        return run, receipt, self.tmp / "out" / run.run_id

    def test_reference_pack_then_candidate_scoring(self):
        ref = FakeVllm()
        run, rec, d = self._run(ref, ["generate"])
        self.assertEqual(run.verdict, "valid")
        self.assertEqual(rec["results"]["generate"]["wikitext_sequences"], 4)
        pk = P.Pack(self.pack_dir)
        pk.add_sequences(d, run.run_id)
        seqs = pk.sequences()
        self.assertEqual([s["id"] for s in seqs][:2], ["prose-000", "tools-000"])
        self.assertEqual(seqs[0]["score_to"] - seqs[0]["score_from"], 12)
        tok_posts = [b for p, b in ref.posts if p == "/tokenize" and "messages" in b]
        self.assertTrue(any("tools" in b for b in tok_posts))

        run, rec, d = self._run(ref, ["logprobs"])
        self.assertFalse(rec["results"]["logprobs"]["against_reference"])
        pk.add_reference(d, run.run_id, rec["results"]["logprobs"]["top_k"])

        # reference against itself: zero distance
        run, rec, d = self._run(FakeVllm(), ["logprobs", "trajectory"])
        lp = rec["results"]["logprobs"]
        self.assertAlmostEqual(lp["overall"]["kld_mean"], 0.0, places=6)
        self.assertEqual(lp["overall"]["same_top"], 1.0)
        self.assertEqual(rec["results"]["trajectory"]["exact_rate"], 1.0)
        floor_dir = d

        # a perturbed candidate: positive KLD, CIs, per-kind breakdown
        run, rec, d = self._run(FakeVllm(noise=1.0), ["logprobs", "trajectory"])
        lp = rec["results"]["logprobs"]
        self.assertGreater(lp["overall"]["kld_mean"], 0.01)
        lo, hi = lp["overall"]["ci95"]["kld_mean"]
        self.assertLessEqual(lo, lp["overall"]["kld_mean"])
        self.assertGreaterEqual(hi, lp["overall"]["kld_mean"])
        self.assertIn("wikitext", lp["by_kind"])
        self.assertIn("wikitext-long", lp)
        self.assertLess(rec["results"]["trajectory"]["mean_common_prefix"], 32)
        pr = M.paired_ratio(R._rows(floor_dir), R._rows(d))
        self.assertEqual(pr["sequences"], len(pk.sequences()))

        # the report renders from recorded runs only
        spec = {"title": "t", "pack": str(self.pack_dir), "reference_label": "ref",
                "arms": {"cand": {"logprobs": run.run_id, "trajectory": run.run_id}}}
        md = R.markdown(R.build(self.store, spec))
        self.assertIn("Distance to the original", md)
        self.assertIn("Behavioral stability", md)

    def test_trajectory_continuations_are_stored_and_comparable(self):
        from benchlib.fidelity import __main__ as FM
        ref = FakeVllm()
        run, rec, d = self._run(ref, ["generate"])
        pk = P.Pack(self.pack_dir)
        pk.add_sequences(d, run.run_id)
        run_a, rec_a, da = self._run(FakeVllm(), ["trajectory"])
        run_b, rec_b, db = self._run(FakeVllm(), ["trajectory"])
        run_c, _, dc = self._run(FakeVllm(noise=3.0), ["trajectory"])
        self.assertEqual(rec_a["results"]["trajectory"]["continuations_file"],
                         "trajectory.jsonl.gz")
        rows = M.load_trajectories(da)
        chat = [s["id"] for s in pk.sequences() if s.get("chat")]
        self.assertEqual(sorted(rows), sorted(chat))
        first = rows[chat[0]]
        self.assertEqual(len(first["ids"]), 32)
        self.assertEqual(first["text"], "x")
        same = M.compare_trajectories(rows, M.load_trajectories(db))
        self.assertEqual(same["identical_rate"], 1.0)
        self.assertEqual(same["mean_common_prefix"], 32.0)
        diff = M.compare_trajectories(rows, M.load_trajectories(dc))
        self.assertLess(diff["mean_common_prefix"], 32.0)
        import contextlib, io
        buf = io.StringIO()
        with mock.patch.object(FM, "_store", return_value=self.store), \
                contextlib.redirect_stdout(buf):
            self.assertEqual(FM.main(["compare-trajectory", "--a", run_a.run_id,
                                      "--b", run_c.run_id]), 0)
        out = json.loads(buf.getvalue())
        self.assertEqual(out["prompts_compared"], len(chat))
        self.assertEqual(out["mean_common_prefix"], diff["mean_common_prefix"])

    def test_sequences_are_frozen_once_reference_exists(self):
        run, _, d = self._run(FakeVllm(), ["generate"])
        pk = P.Pack(self.pack_dir)
        pk.add_sequences(d, run.run_id)
        run2, rec, d2 = self._run(FakeVllm(), ["logprobs"])
        pk.add_reference(d2, run2.run_id, 20)
        with self.assertRaises(ValueError):
            pk.add_sequences(d, run.run_id)


class TestTasks(unittest.TestCase):

    def test_flips_recovery_and_floor(self):
        class Store:
            def __init__(self, runs):
                self.runs = runs

            def query_cells(self, run_id):
                return [{"cell_id": f"gsm8k.chat.{i:04d}", "verdict": "valid", "arm": "chat",
                         "cell_json": {"scorer": {"ok": ok}}}
                        for i, ok in enumerate(self.runs[run_id])]
        ref = [True] * 80 + [False] * 20
        rep = [True] * 79 + [False] + [False] * 19 + [True]
        cand = [True] * 75 + [False] * 5 + [False] * 18 + [True] * 2
        s = Store({"ref": ref, "rep": rep, "cand": cand})
        out = T.compare(s, "ref", "cand", ("ref", "rep"))
        m = out["modes"]["chat"]
        self.assertEqual((m["flips"]["ref_only"], m["flips"]["cand_only"]), (5, 2))
        self.assertAlmostEqual(m["recovery"], 0.77 / 0.80)
        self.assertAlmostEqual(out["floor"]["modes"]["chat"]["flip_rate"], 0.02)
        self.assertLess(m["diff_ci95"][0], m["diff"])

    def test_mcnemar_exact(self):
        self.assertAlmostEqual(T._binom_two_sided(0, 5), 0.0625)
        self.assertEqual(T._binom_two_sided(0, 0), 1.0)


if __name__ == "__main__":
    unittest.main()
