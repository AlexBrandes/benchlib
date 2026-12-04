"""benchlib vision: image/video probe class and its pinned media corpus.

Offline only: fake media bytes pinned by patching the corpus module, fake
engine-direct and gateway transports. No ssh, no GPU, no network."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from benchlib.adapters.http import TransportResponse
from benchlib.core import protocol
from benchlib.core import store as store_mod
from benchlib.core.contention import ContentionReceipt
from benchlib.corpus import vision as V
from benchlib.workloads import vision

FAKE_BYTES = {"imgA.png": b"\x89PNG fake A", "imgB.jpg": b"\xff\xd8 fake B",
              "imgC.png": b"\x89PNG fake C", "ball.mp4": b"ftyp fake ball",
              "digits.mp4": b"ftyp fake digits"}
FAKE_MEDIA = {name: {**spec, "sha256": hashlib.sha256(FAKE_BYTES[name]).hexdigest(),
                     "bytes": len(FAKE_BYTES[name])}
              for name, spec in V.MEDIA.items()}


def _question(body):
    parts = body["messages"][0]["content"]
    return next(p["text"] for p in parts if p["type"] == "text")


class FakeEngine:
    """Engine-direct raw_post stand-in: answers every case with its expected
    strings unless the case is overridden with a reply or an HTTP status."""

    name = "fake-engine"
    host_id = "test"
    model = "fake-vl"

    def __init__(self, replies=None, statuses=None, reject_thinking=False):
        self.replies = replies or {}
        self.statuses = statuses or {}
        self.reject_thinking = reject_thinking
        self.posts = []
        self._case_by_question = {
            next(p["text"] for p in c["content"] if "text" in p): c
            for c in V.CASES}

    def raw_post(self, path, body, timeout=None):
        self.posts.append((path, body))
        case = self._case_by_question[_question(body)]
        if self.reject_thinking and "thinking" not in body:
            return 400, {"error": "chat template rejects enable_thinking"}
        if case["id"] in self.statuses:
            return self.statuses[case["id"]], {"error": "video input not supported"}
        flat = [e[0] if isinstance(e, list) else e for e in case["expect"]]
        reply = self.replies.get(case["id"], "Answer: " + ", ".join(flat))
        return 200, {"choices": [{"message": {"content": reply},
                                  "finish_reason": "stop"}],
                     "usage": {"prompt_tokens": 40, "completion_tokens": 5,
                               "prompt_tokens_details": {"cached_tokens": 0}}}

    def contention_receipt(self):
        return ContentionReceipt(source="fake")


class VisionBase(unittest.TestCase):

    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.tmp = Path(td.name)
        for patcher in (mock.patch.dict(os.environ,
                                        {"BENCHLIB_RUNTIME": str(self.tmp / "rt")}),
                        mock.patch.object(V, "MEDIA", FAKE_MEDIA)):
            patcher.start()
            self.addCleanup(patcher.stop)
        src = self.tmp / "src"
        src.mkdir()
        for name, data in FAKE_BYTES.items():
            (src / name).write_bytes(data)
        V.build(src)
        self.db = self.tmp / "b.sqlite"

    def _run(self, target, model="fake-vl", **kw):
        store = store_mod.open_store(self.db)
        try:
            args = SimpleNamespace(out_dir=str(self.tmp / "runs"),
                                   purpose="baseline", model=model,
                                   dry_run=False, **kw)
            run = vision.run(vision.WORKLOAD, target, store, args)
            cells = {c["cell_id"]: c for c in store.query_cells(run.run_id)}
            samples = {s["cell_id"]: s for s in store.query_samples(run.run_id)}
        finally:
            store.close()
        receipt = json.loads((self.tmp / "runs" / run.run_id / "receipt.json")
                             .read_text(encoding="utf-8"))
        return run, cells, samples, receipt


class TestModalityProfile(VisionBase):

    def test_any_of_expectation(self):
        j = vision.judge
        self.assertEqual(j("Gold", [["yellow", "gold"]]), [])
        self.assertEqual(j("It is YELLOW.", [["yellow", "gold"]]), [])
        self.assertEqual(j("Orange", [["yellow", "gold"]]), ["yellow|gold"])
        self.assertEqual(j("4821 circle", ["4821", "circle", "square"]), ["square"])
        tiny = [c for c in V.CASES if c["id"] == "image-C-tiny-64x64"][0]
        self.assertEqual(tiny["expect"], [["yellow", "gold"]])
        engine = FakeEngine(replies={"image-C-tiny-64x64": "Gold"})
        run, cells, _, _ = self._run(engine)
        self.assertEqual(cells["image-C-tiny-64x64"]["verdict"], "valid")

    def test_resolve(self):
        r = vision.resolve_modalities
        self.assertEqual(r("fake-vl")["probed"], list(vision.MODALITIES))
        self.assertEqual(r("fake-vl")["source"], "default")
        ds = r("deepseek-v4.1-flash-q4nx-lab")
        self.assertEqual(ds["probed"], ["text", "image", "multi-image"])
        self.assertEqual(ds["excluded"], ["video"])
        self.assertTrue(ds["source"].startswith("model-profile:"))
        # the option may add a modality to a profile ...
        self.assertEqual(r("deepseek-v4.1-x", "image,multi-image,video")["probed"],
                         list(vision.MODALITIES))
        # ... but never drop one the model serves (no way to pass by not asking)
        with self.assertRaises(ValueError):
            r("fake-vl", "image")
        with self.assertRaises(ValueError):
            r("deepseek-v4.1-x", "image")
        with self.assertRaises(ValueError):
            r("fake-vl", "image,audio")

    def test_image_only_model_skips_video_and_is_valid(self):
        # the engine would reject video (as vLLM does for DeepSeek-V4.1): not planned, not sent
        engine = FakeEngine(statuses={"video-ball-direction": 400,
                                      "video-digits-sequence": 400})
        run, cells, _, receipt = self._run(engine, model="deepseek-v4.1-flash-q4nx-lab")
        self.assertEqual(run.verdict, "valid")
        self.assertEqual(len(cells), 5)
        self.assertNotIn("video-ball-direction", cells)
        prof = receipt["summary"]["profile"]
        self.assertEqual(prof["excluded"], ["video"])
        self.assertIn("image-only", prof["reason"])
        # excluded is never counted as passed
        self.assertNotIn("video", receipt["summary"]["modalities"])
        self.assertEqual((receipt["summary"]["passed"], receipt["summary"]["total"]), (5, 5))
        self.assertFalse(any("video" in str(b) for _, b in engine.posts))

    def test_image_failure_still_fails_an_image_only_run(self):
        engine = FakeEngine(replies={"image-C-tiny-64x64": "Orange"})
        run, cells, _, receipt = self._run(engine, model="deepseek-v4.1-flash-q4nx-lab")
        self.assertEqual(run.verdict, "invalid")
        self.assertEqual(receipt["summary"]["missing_modalities"], ["image"])

    def test_option_adds_to_profile(self):
        engine = FakeEngine()
        run, cells, _, receipt = self._run(engine, model="deepseek-v4.1-flash-q4nx-lab",
                                           vision_modalities="text,image,multi-image,video")
        self.assertEqual(run.verdict, "valid")
        self.assertEqual(len(cells), 7)
        self.assertEqual(receipt["summary"]["profile"]["source"],
                         "model-profile:deepseek-v4.1+option")
        self.assertEqual(receipt["summary"]["profile"]["excluded"], [])


class TestClassManifest(unittest.TestCase):

    def test_registered_like_correctness(self):
        cls = protocol.WORKLOAD_CLASSES["vision"]
        self.assertIs(cls, protocol.VISION)
        self.assertEqual((cls.version, cls.min_reps_per_arm, cls.warmups),
                         ("2", 1, 0))
        self.assertEqual(cls.gates, protocol.CORRECTNESS.gates)
        self.assertEqual(cls.slos["cases"], len(V.CASES))
        self.assertEqual(sorted(cls.slos["modalities"]),
                         sorted({c["modality"] for c in V.CASES}))

    def test_pinned_media_cover_every_case(self):
        used = {n for c in V.CASES for _, n in V.case_modalities(c)}
        self.assertEqual(used, set(V.MEDIA))


class TestVisionRun(VisionBase):

    def test_all_pass_is_valid(self):
        engine = FakeEngine()
        run, cells, samples, receipt = self._run(engine)
        self.assertEqual(run.verdict, "valid")
        self.assertEqual(len(cells), 7)
        self.assertTrue(all(c["verdict"] == "valid" for c in cells.values()))
        summary = receipt["summary"]
        self.assertEqual((summary["passed"], summary["total"]), (7, 7))
        self.assertEqual(summary["missing_modalities"], [])
        self.assertEqual(summary["plan"]["corpus"]["media"]["ball.mp4"],
                         FAKE_MEDIA["ball.mp4"]["sha256"])
        cj = samples["image-A-number-shapes"]["correctness_json"]
        cj = json.loads(cj) if isinstance(cj, str) else cj
        for key in ("reply", "status", "latency_s", "usage", "pass", "expected"):
            self.assertIn(key, cj)
        self.assertTrue(cj["pass"])
        self.assertEqual(cj["expected"], ["4821", "circle", "square"])
        # greedy, 300 tokens, thinking off, every request
        for path, body in engine.posts:
            self.assertEqual(path, "/v1/chat/completions")
            self.assertEqual((body["temperature"], body["max_tokens"]), (0, 300))
            self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
            self.assertEqual(body["model"], "fake-vl")
        # media bytes never reach the record store
        raw = self.db.read_bytes()
        self.assertNotIn(b"base64,", raw)
        self.assertNotIn(base64.b64encode(FAKE_BYTES["imgB.jpg"]), raw)

    def test_one_failing_case_is_not_valid(self):
        engine = FakeEngine(replies={"video-digits-sequence": "I see 7 and 9."})
        run, cells, samples, receipt = self._run(engine)
        self.assertEqual(run.verdict, "invalid")
        self.assertEqual(len(cells), 7)          # records stay written
        self.assertEqual(len(samples), 7)
        bad = cells["video-digits-sequence"]
        self.assertEqual(bad["verdict"], "invalid")
        self.assertIn("missing expected", bad["invalid_reason"])
        self.assertEqual(sum(c["verdict"] == "valid" for c in cells.values()), 6)
        self.assertEqual(receipt["summary"]["missing_modalities"], ["video"])
        self.assertFalse(receipt["summary"]["modalities"]["video"])

    def test_rejected_modality_fails_the_run(self):
        engine = FakeEngine(statuses={"video-ball-direction": 400,
                                      "video-digits-sequence": 400})
        run, cells, _, receipt = self._run(engine)
        self.assertEqual(run.verdict, "invalid")
        self.assertEqual(cells["video-ball-direction"]["invalid_reason"], "HTTP 400")
        self.assertEqual(receipt["summary"]["missing_modalities"], ["video"])
        self.assertTrue(receipt["summary"]["modalities"]["image"])

    def test_match_is_case_insensitive_and_content_only(self):
        engine = FakeEngine(replies={"image-B-large-4000x3000":
                                     "The word is ORCHARD; a green TRIANGLE."})
        run, cells, _, _ = self._run(engine)
        self.assertEqual(run.verdict, "valid")
        self.assertEqual(vision.judge("Yellow", ["yellow"]), [])
        self.assertEqual(vision.judge("", ["first", "4821"]), ["first", "4821"])
        self.assertEqual(vision.judge("LEFT_TO_RIGHT", ["left to right"]), [])
        self.assertEqual(vision.judge("left-to-right.", ["left to right"]), [])
        self.assertEqual(vision.judge("RIGHT_TO_LEFT", ["left to right"]), ["left to right"])

    def test_thinking_switch_rejected_retries_with_fallback(self):
        engine = FakeEngine(reject_thinking=True)
        run, _, samples, _ = self._run(engine)
        self.assertEqual(run.verdict, "valid")
        cj = samples["text-control"]["correctness_json"]
        cj = json.loads(cj) if isinstance(cj, str) else cj
        self.assertEqual(cj["retried"], "thinking-off-fallback")
        self.assertEqual(len(engine.posts), 14)

    def test_corpus_sha256_mismatch_refuses_to_run(self):
        (Path(os.environ["BENCHLIB_RUNTIME"]) / "corpus" / V.CORPUS_ID
         / "digits.mp4").write_bytes(b"tampered")
        engine = FakeEngine()
        store = store_mod.open_store(self.db)
        try:
            with self.assertRaises(V.VisionCorpusError):
                vision.run(vision.WORKLOAD, engine, store,
                              SimpleNamespace(out_dir=str(self.tmp / "runs"),
                                              model="fake-vl", dry_run=False))
            self.assertEqual(store.query("SELECT run_id FROM runs"), [])
        finally:
            store.close()
        self.assertEqual(engine.posts, [])

    def test_manifest_differing_from_pins_refuses(self):
        path = Path(os.environ["BENCHLIB_RUNTIME"]) / "corpus" / V.CORPUS_ID \
            / "manifest.json"
        doc = json.loads(path.read_text())
        doc["cases"][0]["expect"] = ["anything"]
        path.write_text(json.dumps(doc))
        with self.assertRaises(V.VisionCorpusError):
            V.load()

    def test_build_refuses_source_differing_from_pin(self):
        src = self.tmp / "bad"
        src.mkdir()
        for name, data in FAKE_BYTES.items():
            (src / name).write_bytes(data + (b"x" if name == "imgA.png" else b""))
        with self.assertRaises(V.VisionCorpusError):
            V.build(src, self.tmp / "other")


class TestPayloadShapes(VisionBase):

    def _bodies(self):
        engine = FakeEngine()
        self._run(engine)
        return {next(c["id"] for c in V.CASES
                     if any(p.get("text") == _question(b) for p in c["content"])): b
                for _, b in engine.posts}

    @staticmethod
    def _decode(url):
        head, data = url.split(",", 1)
        return head, base64.b64decode(data)

    def test_video_case_sends_a_video_url_data_part(self):
        parts = self._bodies()["video-ball-direction"]["messages"][0]["content"]
        self.assertEqual([p["type"] for p in parts], ["video_url", "text"])
        head, data = self._decode(parts[0]["video_url"]["url"])
        self.assertEqual(head, "data:video/mp4;base64")
        self.assertEqual(data, FAKE_BYTES["ball.mp4"])

    def test_two_images_in_one_message_in_order(self):
        body = self._bodies()["two-images"]
        self.assertEqual(len(body["messages"]), 1)
        parts = body["messages"][0]["content"]
        self.assertEqual([p["type"] for p in parts],
                         ["image_url", "image_url", "text"])
        first = self._decode(parts[0]["image_url"]["url"])
        second = self._decode(parts[1]["image_url"]["url"])
        self.assertEqual(first, ("data:image/png;base64", FAKE_BYTES["imgA.png"]))
        self.assertEqual(second, ("data:image/png;base64", FAKE_BYTES["imgC.png"]))

    def test_jpeg_and_text_only_shapes(self):
        bodies = self._bodies()
        parts = bodies["image-B-large-4000x3000"]["messages"][0]["content"]
        self.assertTrue(parts[0]["image_url"]["url"].startswith(
            "data:image/jpeg;base64,"))
        self.assertEqual([p["type"] for p in
                          bodies["text-control"]["messages"][0]["content"]],
                         ["text"])


class TestCli(VisionBase):

    def _cli(self, target, *extra):
        from benchlib import cli
        out = io.StringIO()
        with redirect_stdout(out):
            code = cli.run(["--class", "vision", "--model", "fake-vl",
                            "--db", str(self.db),
                            "--out-dir", str(self.tmp / "runs"), *extra],
                           target=target)
        return code, out.getvalue()

    def test_cli_run_doctor_query_report(self):
        from benchlib import cli
        from benchlib import report
        code, text = self._cli(FakeEngine())
        self.assertEqual(code, 0)
        run_id = json.loads(text)["run_id"]
        self.assertTrue(run_id.startswith("vision."))
        with redirect_stdout(io.StringIO()):
            findings_code = cli.doctor(["--run-id", run_id, "--db", str(self.db)])
            self.assertEqual(cli.query(["--preset", "cells", "--run-id", run_id,
                                        "--db", str(self.db)]), 0)
            self.assertEqual(report.main([run_id, "--db", str(self.db),
                                          "--format", "json"]), 0)
        self.assertIn(findings_code, (0, 3))     # findings, never a crash
        bad_code, _ = self._cli(FakeEngine(statuses={"two-images": 500}))
        self.assertEqual(bad_code, 2)

    def test_cli_dry_run_writes_nothing(self):
        code, text = self._cli(FakeEngine(), "--dry-run")
        self.assertEqual(code, 0)
        self.assertIn('"workload": "vision"', text)
        self.assertFalse(self.db.exists())


if __name__ == "__main__":
    unittest.main()
