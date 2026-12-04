"""Offline behavioral tests for the ``quality-gate --scorer fidelity`` runner.

Covers the three arms of benchlib.evals.fidelity (generate,
logprobs, trajectory) end to end through ``benchlib.cli.run([...],
target=<fake>)``, plus the request contract they send to the engine and the
receipt they leave. The engine is an in-process fake with direct access
(``raw_post``); the reference pack is built with the public pack API
(``benchlib.fidelity.pack``) over a patched two-prompt set and a short
Wikitext. No network; everything lives in a temp dir.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import math
import os
import random
import tempfile
import threading
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from benchlib import cli
from benchlib.core.store import open_store
from benchlib.fidelity import pack as P
from benchlib.fidelity import prompts as PR
from benchlib.evals import gate as quality_gate

MODEL = "fake-model"
VOCAB = 50
PROMPTS = [
    {"id": "prose-000", "kind": "prose", "source": "dolly", "source_id": 1,
     "messages": [{"role": "user", "content": "Write a haiku about rain."}],
     "thinking": False, "max_tokens": 12},
    {"id": "tools-000", "kind": "tools", "source": "bfcl-simple", "source_id": "s0",
     "messages": [{"role": "user", "content": "Area of a triangle 10 by 5?"}],
     "tools": [{"type": "function", "function": {"name": "area", "parameters": {}}}],
     "thinking": True, "max_tokens": 40},
]
WIKI = " ".join(f"w{i % 97}" for i in range(1100))
LONG_TOKENS = 600
# 2000 wikitext tokens (the fake tokenizer's cap) -> 3 chunks of 512 + 1 long
WIKI_SEQUENCES = 4


class FakeFidelityEngine:
    """Deterministic next-token distributions over a tiny vocabulary.

    ``noise`` perturbs the logits (a quantized candidate); ``stop_at`` ends
    every generation after that many tokens with ``finish_reason="stop"``;
    ``fail_tokenize_for`` answers HTTP 500 to ``/tokenize`` of a chat prompt
    containing that text; ``text_tokens`` returns logprob tokens as text
    instead of ``token_id:N``; ``short_prompt_logprobs`` drops the last
    prompt-logprob entry; ``quiet=False`` reports a peer process.
    """

    name = "fake-fidelity-engine"
    host_id = "test"
    model = MODEL
    model_id = MODEL

    def __init__(self, noise=0.0, stop_at=None, fail_tokenize_for=None,
                 text_tokens=False, short_prompt_logprobs=False, quiet=True):
        self.noise = noise
        self.stop_at = stop_at
        self.fail_tokenize_for = fail_tokenize_for
        self.text_tokens = text_tokens
        self.short_prompt_logprobs = short_prompt_logprobs
        self.quiet = quiet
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
            self.posts.append((path, dict(body)))
        if path == "/tokenize":
            if "prompt" in body:
                text = body["prompt"]
            else:
                text = json.dumps(body["messages"]) + json.dumps(body.get("tools"))
                if self.fail_tokenize_for and self.fail_tokenize_for in text:
                    return 500, {"error": "template error"}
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
            if self.short_prompt_logprobs:
                plp = plp[:-1]
            return 200, {"choices": [{"text": "", "prompt_logprobs": plp,
                                      "finish_reason": "length"}]}
        n = body["max_tokens"]
        finish = "length"
        if self.stop_at is not None and self.stop_at < n:
            n, finish = self.stop_at, "stop"
        gen = self._greedy(ids, n)
        tokens = ([f"tok{t}" for t in gen] if self.text_tokens
                  else [f"token_id:{t}" for t in gen])
        return 200, {"choices": [{"text": "x", "finish_reason": finish,
                                  "logprobs": {"tokens": tokens}}]}

    def contention_receipt(self):
        return {"peer_processes": 0 if self.quiet else ["intruder"],
                "quiet": self.quiet}

    def paths(self, path):
        return [b for p, b in self.posts if p == path]


def _read_gz(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class FidelityBase(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.rt = self.tmp / "runtime"
        self.rt.mkdir()
        self.db = self.tmp / "bench.sqlite"
        self.out = self.tmp / "runs"
        self.pack_dir = self.tmp / "pack"
        patches = [
            mock.patch.dict(os.environ, {"BENCHLIB_RUNTIME": str(self.rt),
                                         "BENCHLIB_FIDELITY_PACK": str(self.pack_dir)}),
            mock.patch.object(PR, "build_prompts", return_value=PROMPTS),
            mock.patch.object(P, "wikitext", return_value=WIKI),
            mock.patch.object(PR, "LONG_CHUNKS", 1),
            mock.patch.object(P, "LONG_TOKENS", LONG_TOKENS),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        os.environ.pop("BENCHLIB_FIDELITY_TOPK", None)
        P.init(self.pack_dir, pack_id="test-pack",
               model={"hf_repo": "x/y", "revision": "r"}, calibration_checks=[])

    def run_cli(self, engine, arms, *flags):
        """-> (exit code, receipt, run directory)."""
        argv = ["--class", "quality-gate", "--scorer", "fidelity",
                "--target", "openai", "--model", MODEL, "--purpose", "quality",
                "--concurrency", "2", "--db", str(self.db),
                "--out-dir", str(self.out), *flags]
        for arm in arms:
            argv += ["--arm", arm]
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = cli.run(argv, target=engine)
        line = json.loads(out.getvalue())
        receipt = json.loads(Path(line["receipt"]).read_text(encoding="utf-8"))
        self.assertEqual(receipt["verdict"], line["verdict"])
        return code, receipt, Path(line["receipt"]).parent

    def freeze_sequences(self, engine=None):
        code, rec, d = self.run_cli(engine or FakeFidelityEngine(), ["generate"])
        self.assertEqual(code, 0)
        P.Pack(self.pack_dir).add_sequences(d, rec["run_id"])

    def freeze_reference(self):
        self.freeze_sequences()
        code, rec, d = self.run_cli(FakeFidelityEngine(), ["logprobs"])
        self.assertEqual(code, 0)
        P.Pack(self.pack_dir).add_reference(d, rec["run_id"],
                                            rec["results"]["logprobs"]["top_k"])

    @staticmethod
    def cells(receipt, prefix=""):
        return {c["cell_id"]: c for c in receipt["cells"]
                if c["cell_id"].startswith(prefix)}

    def scorer_payloads(self, run_id, prefix):
        st = open_store(self.db)
        try:
            rows = st.query_cells(run_id)
        finally:
            st.close()
        return {r["cell_id"]: r["cell_json"]["scorer"] for r in rows
                if r["cell_id"].startswith(prefix)}


class TestGenerateArm(FidelityBase):

    def test_generate_writes_sequences_and_receipt(self):
        engine = FakeFidelityEngine()
        code, rec, d = self.run_cli(engine, ["generate"])
        self.assertEqual(code, 0)
        self.assertEqual(rec["verdict"], "valid")
        self.assertEqual(rec["scorer"], "fidelity")
        self.assertEqual(rec["workload"], "quality-gate")
        self.assertEqual(rec["endpoint"], "engine-direct")
        self.assertEqual(rec["concurrency"], 2)
        gen = rec["results"]["generate"]
        self.assertEqual(gen["prompts"], 2)
        self.assertEqual(gen["wikitext_sequences"], WIKI_SEQUENCES)
        self.assertEqual((gen["errors"], gen["passed"], gen["total"]), (0, 3, 3))
        self.assertEqual(rec["pass_rate"], {"passed": 3, "total": 3})
        path = d / gen["file"]
        self.assertEqual(gen["file"], "sequences.jsonl.gz")
        self.assertEqual(gen["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
        proto = rec["protocol"]
        self.assertEqual(proto["pack"]["pack_id"], "test-pack")
        self.assertEqual(proto["top_k"], 20)
        self.assertEqual(proto["trajectory_tokens"], 32)
        self.assertEqual(sorted(self.cells(rec)), [
            "fidelity.generate.prose-000", "fidelity.generate.tools-000",
            "fidelity.generate.wikitext"])

        seqs = {s["id"]: s for s in _read_gz(path)}
        self.assertEqual(len(seqs), 2 + WIKI_SEQUENCES)
        prose = seqs["prose-000"]
        self.assertTrue(prose["chat"])
        self.assertEqual(prose["score_to"] - prose["score_from"], 12)
        self.assertEqual(len(prose["ids"]), prose["score_to"])
        # the scored span is exactly the engine's greedy continuation
        prompt_ids = prose["ids"][:prose["score_from"]]
        self.assertEqual(prose["ids"][prose["score_from"]:],
                         engine._greedy(prompt_ids, 12))
        self.assertEqual(seqs["tools-000"]["score_to"]
                         - seqs["tools-000"]["score_from"], 40)
        wiki = [s for s in seqs.values() if s["kind"] == "wikitext"]
        self.assertEqual(len(wiki), 3)
        for s in wiki:
            self.assertFalse(s["chat"])
            self.assertEqual((s["score_from"], s["score_to"]), (256, 512))
        long = seqs["wikitext-long-00"]
        self.assertEqual(len(long["ids"]), LONG_TOKENS)
        self.assertEqual(long["score_from"], 256)

    def test_generate_request_contract(self):
        engine = FakeFidelityEngine()
        self.run_cli(engine, ["generate"])
        chat_tok = [b for b in engine.paths("/tokenize") if "messages" in b]
        self.assertEqual(len(chat_tok), 2)
        by_content = {b["messages"][0]["content"]: b for b in chat_tok}
        tools = by_content["Area of a triangle 10 by 5?"]
        self.assertEqual(tools["tools"], PROMPTS[1]["tools"])
        self.assertTrue(tools["chat_template_kwargs"]["enable_thinking"])
        self.assertTrue(tools["add_generation_prompt"])
        prose = by_content["Write a haiku about rain."]
        self.assertNotIn("tools", prose)
        self.assertFalse(prose["chat_template_kwargs"]["enable_thinking"])
        wiki_tok = [b for b in engine.paths("/tokenize") if "prompt" in b]
        self.assertEqual(len(wiki_tok), 1)
        self.assertFalse(wiki_tok[0]["add_special_tokens"])
        comps = engine.paths("/v1/completions")
        self.assertEqual(len(comps), 2)
        for b in comps:
            self.assertTrue(all(isinstance(t, int) for t in b["prompt"]))
            self.assertEqual(b["temperature"], 0.0)
            self.assertTrue(b["return_tokens_as_token_ids"])
            self.assertFalse(b["skip_special_tokens"])
        self.assertEqual(sorted(b["max_tokens"] for b in comps), [12, 40])
        self.assertEqual(len({b["cache_salt"] for b in comps}), 2)

    def test_tokenize_error_fails_only_that_prompt(self):
        engine = FakeFidelityEngine(fail_tokenize_for="triangle")
        code, rec, d = self.run_cli(engine, ["generate"])
        self.assertEqual(code, 2)
        self.assertEqual(rec["verdict"], "invalid")
        cells = self.cells(rec)
        bad = cells["fidelity.generate.tools-000"]
        self.assertEqual(bad["verdict"], "invalid")
        self.assertIn("HTTP 500", bad["invalid_reason"])
        self.assertEqual(cells["fidelity.generate.prose-000"]["verdict"], "valid")
        self.assertEqual(cells["fidelity.generate.wikitext"]["verdict"], "valid")
        gen = rec["results"]["generate"]
        self.assertEqual((gen["errors"], gen["passed"]), (1, 2))
        ids = {s["id"] for s in _read_gz(d / gen["file"])}
        self.assertNotIn("tools-000", ids)
        # an incomplete generate run cannot be frozen into the pack
        with self.assertRaises(ValueError):
            P.Pack(self.pack_dir).add_sequences(d, rec["run_id"])

    def test_text_tokens_instead_of_token_ids_fail(self):
        code, rec, _ = self.run_cli(FakeFidelityEngine(text_tokens=True),
                                    ["generate"])
        self.assertEqual(code, 2)
        for cid in ("fidelity.generate.prose-000", "fidelity.generate.tools-000"):
            self.assertIn("expected token_id:N tokens",
                          self.cells(rec)[cid]["invalid_reason"])


class TestLogprobsArm(FidelityBase):

    def test_logprobs_without_reference_writes_raw_maps_only(self):
        self.freeze_sequences()
        engine = FakeFidelityEngine()
        with mock.patch.dict(os.environ, {"BENCHLIB_FIDELITY_TOPK": "5"}):
            code, rec, d = self.run_cli(engine, ["logprobs"])
        self.assertEqual(code, 0)
        lp = rec["results"]["logprobs"]
        n_seq = 2 + WIKI_SEQUENCES
        self.assertEqual((lp["sequences"], lp["passed"], lp["errors"]), (n_seq, n_seq, 0))
        self.assertFalse(lp["against_reference"])
        self.assertEqual(lp["top_k"], 5)
        self.assertEqual(rec["protocol"]["top_k"], 5)
        self.assertNotIn("overall", lp)
        self.assertNotIn("rows_file", lp)
        self.assertFalse((d / "fidelity_rows.jsonl.gz").exists())
        raw = d / lp["raw_file"]
        self.assertEqual(lp["raw_sha256"], hashlib.sha256(raw.read_bytes()).hexdigest())
        seqs = {s["id"]: s for s in P.Pack(self.pack_dir).sequences()}
        recs = _read_gz(raw)
        self.assertEqual(sorted(r["id"] for r in recs), sorted(seqs))
        for r in recs:
            s = seqs[r["id"]]
            self.assertEqual(r["top_k"], 5)
            self.assertEqual(len(r["pos"]), s["score_to"] - s["score_from"])
        bodies = engine.paths("/v1/completions")
        self.assertEqual(len(bodies), n_seq)
        for b in bodies:
            self.assertEqual((b["prompt_logprobs"], b["max_tokens"]), (5, 1))
        self.assertEqual(len({b["cache_salt"] for b in bodies}), n_seq)

    def test_reference_against_itself_has_zero_distance(self):
        self.freeze_reference()
        code, rec, d = self.run_cli(FakeFidelityEngine(), ["logprobs"])
        self.assertEqual(code, 0)
        lp = rec["results"]["logprobs"]
        self.assertTrue(lp["against_reference"])
        self.assertAlmostEqual(lp["overall"]["kld_mean"], 0.0, places=6)
        self.assertEqual(lp["overall"]["same_top"], 1.0)
        self.assertAlmostEqual(lp["chat"]["kld_mean"], 0.0, places=6)
        self.assertEqual(sorted(lp["by_kind"]),
                         ["prose", "tools", "wikitext", "wikitext-long"])
        self.assertIn("wikitext", lp)
        self.assertIn("wikitext-long", lp)
        self.assertEqual(lp["rows_file"], "fidelity_rows.jsonl.gz")
        rows = {r["id"]: r for r in _read_gz(d / lp["rows_file"])}
        self.assertEqual(len(rows), 2 + WIKI_SEQUENCES)
        # chat positions are numbered from the start of the generation
        self.assertEqual([r["pos"] for r in rows["prose-000"]["rows"]],
                         list(range(12)))
        payloads = self.scorer_payloads(rec["run_id"], "fidelity.logprobs.")
        self.assertEqual(len(payloads), 2 + WIKI_SEQUENCES)
        for p in payloads.values():
            self.assertTrue(p["ok"])
            self.assertAlmostEqual(p["kld_mean"], 0.0, places=6)
            self.assertEqual(p["same_top"], 1.0)

    def test_perturbed_candidate_is_reported_not_failed(self):
        self.freeze_reference()
        code, rec, _ = self.run_cli(FakeFidelityEngine(noise=1.0), ["logprobs"])
        self.assertEqual(code, 0)
        self.assertEqual(rec["verdict"], "valid")
        lp = rec["results"]["logprobs"]
        self.assertGreater(lp["overall"]["kld_mean"], 0.01)
        lo, hi = lp["overall"]["ci95"]["kld_mean"]
        self.assertLessEqual(lo, lp["overall"]["kld_mean"])
        self.assertGreaterEqual(hi, lp["overall"]["kld_mean"])
        self.assertLess(lp["overall"]["same_top"], 1.0)

    def test_prompt_logprobs_length_mismatch_fails_cells(self):
        self.freeze_sequences()
        code, rec, _ = self.run_cli(FakeFidelityEngine(short_prompt_logprobs=True),
                                    ["logprobs"])
        self.assertEqual(code, 2)
        cells = self.cells(rec, "fidelity.logprobs.")
        self.assertEqual(len(cells), 2 + WIKI_SEQUENCES)
        for c in cells.values():
            self.assertEqual(c["verdict"], "invalid")
            self.assertIn("prompt_logprobs length", c["invalid_reason"])
        self.assertEqual(rec["results"]["logprobs"]["passed"], 0)

    def test_logprobs_needs_frozen_sequences(self):
        with self.assertRaises(FileNotFoundError):
            self.run_cli(FakeFidelityEngine(), ["logprobs"])


class TestTrajectoryArm(FidelityBase):

    def test_identical_engine_matches_every_trajectory(self):
        self.freeze_sequences()
        engine = FakeFidelityEngine()
        code, rec, d = self.run_cli(engine, ["trajectory"])
        self.assertEqual(code, 0)
        tr = rec["results"]["trajectory"]
        self.assertEqual((tr["prompts"], tr["passed"], tr["errors"]), (2, 2, 0))
        self.assertEqual(tr["exact_rate"], 1.0)
        # prose compares its 12 reference tokens, tools the first 32 of 40
        self.assertEqual(tr["mean_common_prefix"], (12 + 32) / 2)
        self.assertEqual(sorted(tr["by_kind"]), ["prose", "tools"])
        path = d / tr["continuations_file"]
        self.assertEqual(tr["continuations_sha256"],
                         hashlib.sha256(path.read_bytes()).hexdigest())
        conts = {r["id"]: r for r in _read_gz(path)}
        self.assertEqual(sorted(conts), ["prose-000", "tools-000"])
        self.assertEqual(len(conts["prose-000"]["ids"]), 32)
        self.assertIsNone(conts["prose-000"]["error"])
        # only chat sequences, each continued from its prompt ids
        bodies = engine.paths("/v1/completions")
        self.assertEqual(len(bodies), 2)
        for b in bodies:
            self.assertEqual(b["max_tokens"], 32)
            self.assertTrue(b["return_tokens_as_token_ids"])
        payloads = self.scorer_payloads(rec["run_id"], "fidelity.trajectory.")
        self.assertEqual(payloads["fidelity.trajectory.prose-000"]["compared"], 12)
        self.assertTrue(all(p["exact"] and p["ok"] for p in payloads.values()))

    def test_divergent_candidate_is_measured_not_failed(self):
        self.freeze_sequences()
        code, rec, _ = self.run_cli(FakeFidelityEngine(noise=3.0), ["trajectory"])
        self.assertEqual(code, 0)
        tr = rec["results"]["trajectory"]
        self.assertLess(tr["exact_rate"], 1.0)
        self.assertLess(tr["mean_common_prefix"], 22.0)
        self.assertEqual(tr["passed"], round(tr["exact_rate"] * 2))
        for c in self.cells(rec, "fidelity.trajectory.").values():
            self.assertEqual(c["verdict"], "valid")
        payloads = self.scorer_payloads(rec["run_id"], "fidelity.trajectory.")
        self.assertTrue(any(not p["ok"] for p in payloads.values()))

    def test_reference_that_stopped_early_must_be_matched_with_the_stop(self):
        self.freeze_sequences(FakeFidelityEngine(stop_at=5))
        # a candidate that keeps generating past the reference's stop
        code, rec, _ = self.run_cli(FakeFidelityEngine(), ["trajectory"])
        tr = rec["results"]["trajectory"]
        self.assertEqual(tr["exact_rate"], 0.0)
        self.assertEqual(tr["mean_common_prefix"], 5.0)
        # a candidate that stops at the same token
        code, rec, _ = self.run_cli(FakeFidelityEngine(stop_at=5), ["trajectory"])
        self.assertEqual(rec["results"]["trajectory"]["exact_rate"], 1.0)

    def test_all_arms_in_one_run(self):
        self.freeze_reference()
        code, rec, _ = self.run_cli(FakeFidelityEngine(), ["logprobs", "trajectory"])
        self.assertEqual(code, 0)
        self.assertEqual(sorted(rec["results"]), ["logprobs", "trajectory"])
        n_seq = 2 + WIKI_SEQUENCES
        self.assertEqual(rec["pass_rate"], {"passed": n_seq + 2, "total": n_seq + 2})
        self.assertEqual(len(rec["cells"]), n_seq + 2)
        ident = rec["protocol"]["pack"]
        self.assertIn("generate", ident["reference_runs"])
        self.assertIn("logprobs", ident["reference_runs"])
        self.assertIn("reference", ident["files"])


class TestRunnerGuards(FidelityBase):

    def test_contention_fails_every_cell_closed(self):
        code, rec, _ = self.run_cli(FakeFidelityEngine(quiet=False), ["generate"])
        self.assertEqual(code, 2)
        for c in rec["cells"]:
            self.assertTrue(c["invalid_reason"].startswith("contention:"))
        self.assertEqual(rec["contention"]["start"]["quiet"], False)

    def test_pack_env_is_required(self):
        with mock.patch.dict(os.environ, {"BENCHLIB_FIDELITY_PACK": ""}):
            with self.assertRaises(ValueError) as ctx:
                self.run_cli(FakeFidelityEngine(), ["generate"])
        self.assertIn("BENCHLIB_FIDELITY_PACK", str(ctx.exception))

    def test_unknown_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            self.run_cli(FakeFidelityEngine(), ["chat"])

    def test_run_directory_is_required(self):
        st = open_store(self.db)
        self.addCleanup(st.close)
        args = cli._args_ns({"scorer": "fidelity", "model": MODEL,
                             "arm": ["generate"], "concurrency": ["1"],
                             "purpose": "quality", "out_dir": None})
        with self.assertRaises(ValueError) as ctx:
            quality_gate.run(quality_gate.WORKLOAD, FakeFidelityEngine(), st, args)
        self.assertIn("run directory", str(ctx.exception))

    def test_module_entry_point_with_args_namespace(self):
        st = open_store(self.db)
        self.addCleanup(st.close)
        args = cli._args_ns({"scorer": "fidelity", "model": MODEL,
                             "arm": ["generate"], "concurrency": ["1"],
                             "purpose": "quality", "out_dir": str(self.out)})
        with redirect_stderr(io.StringIO()):
            run = quality_gate.run(quality_gate.WORKLOAD, FakeFidelityEngine(),
                                   st, args)
        self.assertEqual(run.verdict, "valid")
        self.assertTrue((Path(run.dir_path) / "sequences.jsonl.gz").exists())
        receipt = json.loads(Path(run.receipt_path).read_text(encoding="utf-8"))
        self.assertEqual(receipt["concurrency"], 1)
        self.assertEqual(receipt["results"]["generate"]["passed"], 3)


if __name__ == "__main__":
    unittest.main()
