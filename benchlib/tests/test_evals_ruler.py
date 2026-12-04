"""benchlib.evals.ruler: RULER synthetic tasks, frozen sets, scorer."""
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
from benchlib.corpus import evals as E
from benchlib.evals import ruler as R
from benchlib.evals import gate as quality_gate


def count_words(text: str) -> int:
    """Stand-in tokenizer: whitespace words."""
    return len(text.split())


count_words.encode = lambda text: text.split()

ESSAY = " ".join(
    f"Sentence number {i} talks about startups and essays. It has a second "
    f"part, which is longer than the first one by design." for i in range(400))


class FakeSources:
    """Sources stand-in: synthetic essays, a tiny word list, two QA sets."""

    def essay_haystack(self):
        return ESSAY.split(" ")

    def sent_tokenize(self, text):
        parts = text.split(". ")
        return [p + "." if not p.endswith(".") else p for p in parts]

    def niah_words(self):
        return sorted(f"adj{i}-noun{j}" for i in range(30) for j in range(30))

    wordlist = staticmethod(R.Sources.wordlist)

    def randle_words(self):
        return [f"randle{i}" for i in range(50000)]

    def qa(self, dataset):
        docs = sorted(f"{dataset} document {i:04d} " + "filler " * (20 + i % 7)
                      for i in range(400))
        qas = [{"query": f"Question {i}?", "outputs": [f"answer {i}", f"alt {i}"],
                "context": [i], "more_context": [i + 1, i + 2]}
               for i in range(30)]
        if dataset == "hotpotqa":
            for q in qas:
                q.pop("more_context")
                q["outputs"] = q["outputs"][:1]
        return qas, docs

    def receipt(self):
        return {"fake": True}


class TestMetrics(unittest.TestCase):

    def test_metrics_copy_ruler(self):
        preds = ["The numbers are 123 and 456.", "nothing"]
        refs = [["123", "456"], ["789"]]
        self.assertEqual(R.string_match_all(preds, refs), 50.0)
        self.assertEqual(R.string_match_all(["only 123"], [["123", "456"]]), 50.0)
        self.assertEqual(R.string_match_part(["Paris, FRANCE"], [["france", "x"]]), 100.0)
        self.assertEqual(R.string_match_part(["a", "b", "c"],
                                             [["a"], ["z"], ["z"]]), 33.33)
        self.assertEqual(R.item_score("string_match_all", "only 123", ["123", "456"]), 0.5)
        self.assertEqual(R.item_score("string_match_part", "x france", ["France", "z"]), 1.0)

    def test_postprocess_replaces_control_characters(self):
        self.assertEqual(R.postprocess_pred("  a\x00b\tc \n"), "a\nb\nc")

    def test_context_keys(self):
        self.assertEqual(R.context_key("32k"), "32k")
        self.assertEqual(R.context_key(32768), "32k")
        self.assertEqual(R.context_tokens("128K"), 131072)
        self.assertEqual(R.context_key("5000"), "5000")


class TestNumpyEquivalents(unittest.TestCase):

    def test_legacy_randint_matches_numpy(self):
        # np.random.seed(42); [np.random.randint(10000, 99999) for _ in range(3)]
        r = R.LegacyNumpyRandom(42)
        self.assertEqual([r.randint(10000, 99999) for _ in range(3)],
                         [25795, 10860, 86820])
        r = R.LegacyNumpyRandom(0)
        self.assertEqual([r.randint(10000, 99999) for _ in range(3)],
                         [78268, 53567, 52613])

    def test_depths_and_zeta(self):
        self.assertEqual(len(R.DEPTHS), 40)
        self.assertEqual(R.DEPTHS[:5], [0, 3, 5, 8, 10])
        self.assertEqual(R.DEPTHS[-1], 100)
        self.assertEqual(R.ZETA_2, math.pi ** 2 / 6)

    def test_with_numpy_when_available(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not installed")
        self.assertEqual(R.DEPTHS, list(np.round(np.linspace(0, 100, 40)).astype(int)))
        np.random.seed(7)
        r = R.LegacyNumpyRandom(7)
        self.assertEqual([int(np.random.randint(10000, 99999)) for _ in range(200)],
                         [r.randint(10000, 99999) for _ in range(200)])


class TestTemplates(unittest.TestCase):

    def test_task_table_copies_ruler(self):
        self.assertEqual(len(R.TASKS), 13)
        self.assertEqual({t: R.BASE_TASKS[R.TASK_CONFIGS[t][0]]["tokens_to_generate"]
                          for t in ("niah_single_1", "vt", "cwe", "fwe", "qa_1")},
                         {"niah_single_1": 128, "vt": 30, "cwe": 120, "fwe": 50,
                          "qa_1": 32})
        self.assertEqual(R.TASK_CONFIGS["niah_multikey_3"][1]["type_needle_k"], "uuids")
        self.assertEqual(R.TASK_CONFIGS["niah_multiquery"][1]["num_needle_q"], 4)
        self.assertEqual(R.BASE_TASKS["qa"]["answer_prefix"], " Answer:")
        self.assertEqual(R.METRICS["qa"], "string_match_part")

    def test_html_to_text_keeps_first_font_only(self):
        html = ('<html><body><table><tr><td>nav</td></tr></table>'
                '<font size="2">May 2020<br><br>Hello <b>bold</b> '
                '<a href="x.html">link</a>.<p>Next <i>para</i>'
                '<font color=red>[1]</font> end.</font><font>other</font></body></html>')
        text = R.html_to_text(html)
        self.assertIn("May 2020", text)
        self.assertIn("**bold**", text)
        self.assertIn("[link](x.html)", text)
        self.assertIn("_para_", text)
        self.assertIn("[1] end.", text)
        self.assertNotIn("nav", text)
        self.assertNotIn("other", text)


def _max_len(task):
    base, args = R.TASK_CONFIGS[task]
    if base == "common_words_extraction":
        return 4096
    if base == "variable_tracking":
        return 1500  # RULER's ICL example alone is sized to 500
    return 2000 if args.get("type_haystack") == "essay" else 600


class TestGenerators(unittest.TestCase):

    def _gen(self, task, max_len=None, n=3, seed=42):
        return R.generate_task(task, max_len or _max_len(task), n, seed,
                               count_words, FakeSources())

    def test_every_task_fits_and_splits_its_answer_prefix(self):
        for task in R.TASKS:
            base = R.TASK_CONFIGS[task][0]
            ttg = R.BASE_TASKS[base]["tokens_to_generate"]
            max_len = _max_len(task)
            recs = R.generate_task(task, max_len, 3, 42, count_words, FakeSources())
            self.assertEqual([r["index"] for r in recs], [0, 1, 2], task)
            for r in recs:
                full = r["input"] + r["answer_prefix"]
                self.assertEqual(r["length"], count_words(full) + ttg, task)
                self.assertLessEqual(r["length"], max_len, task)
                self.assertTrue(r["answer_prefix"].startswith(
                    R.BASE_TASKS[base]["answer_prefix"][:10]), task)
                self.assertTrue(r["outputs"], task)

    def test_generation_is_deterministic_and_seeded(self):
        for task in ("niah_single_2", "niah_multikey_3", "vt", "fwe", "qa_1"):
            a, b = self._gen(task), self._gen(task)
            self.assertEqual(a, b, task)
            self.assertNotEqual(a, self._gen(task, seed=43), task)

    def test_niah_needles_are_in_the_haystack(self):
        for task in ("niah_single_1", "niah_single_2", "niah_multikey_2",
                     "niah_multivalue", "niah_multiquery"):
            for r in self._gen(task):
                for value in r["outputs"]:
                    self.assertIn(f"is: {value}.", r["input"], task)
        single = self._gen("niah_single_1")[0]
        self.assertTrue(single["input"].startswith("A special magic number is hidden"))
        self.assertTrue(single["answer_prefix"].endswith("mentioned in the provided text is"))
        multi = self._gen("niah_multivalue")[0]
        self.assertTrue(multi["input"].startswith("Some special magic numbers are hidden"))
        self.assertEqual(len(multi["outputs"]), 4)
        query = self._gen("niah_multiquery")[0]
        self.assertIn(", and ", query["answer_prefix"])

    def test_vt_has_icl_example_and_chain(self):
        r = self._gen("vt")[0]
        self.assertEqual(len(r["outputs"]), 5)
        self.assertEqual(r["input"].count("Memorize and track"), 2)
        value = r["answer_prefix"].split("value ")[1].split(",")[0]
        self.assertIn(f"VAR {r['outputs'][0]} = {value}", r["input"])
        for a, b in zip(r["outputs"], r["outputs"][1:]):
            self.assertIn(f"VAR {b} = VAR {a}", r["input"])

    def test_cwe_and_fwe_answers(self):
        r = R.generate_task("cwe", 4096, 1, 42, count_words, FakeSources())[0]
        self.assertEqual(len(r["outputs"]), 10)
        body = r["input"].split("\n")[-2]
        for w in r["outputs"]:
            self.assertGreaterEqual(body.count(f". {w} "), 25)
        f = self._gen("fwe")[0]
        self.assertEqual(len(f["outputs"]), 3)
        words = f["input"].split()
        self.assertGreater(words.count(f["outputs"][0]), words.count(f["outputs"][2]))

    def test_qa_contains_gold_document(self):
        for task, ds in (("qa_1", "squad"), ("qa_2", "hotpotqa")):
            for r in self._gen(task):
                i = r["index"]
                self.assertIn(f"{ds} document {i:04d} ", r["input"])
                self.assertTrue(r["input"].endswith(f"Question: Question {i}?"))

    def test_no_fit_raises_instead_of_spinning(self):
        with self.assertRaises(R._NoFit):
            R.generate_task("qa_1", 60, 1, 42, count_words, FakeSources())


class FrozenSetMixin:

    def _build(self, contexts=("2k",), n=2, tasks=("niah_single_1", "qa_1", "vt")):
        self.set_dir = self.tmp / "set"
        return R.build_set(None, list(contexts), n, 42, self.set_dir,
                           count=count_words, tasks=tasks, log=lambda *a, **k: None,
                           src=FakeSources())


class TestFrozenSets(FrozenSetMixin, unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def test_build_and_load_roundtrip(self):
        manifest = self._build()
        spec = manifest["contexts"]["2k"]
        self.assertEqual(spec["items"], 6)
        self.assertEqual(manifest["ruler"]["commit"], R.RULER_COMMIT)
        self.assertEqual(spec["prompt_tokens_total"],
                         sum(v["prompt_tokens"] for v in spec["per_task"].values()))
        recs, receipt = R.load_set(["2k"], self.set_dir)
        self.assertEqual([r["id"] for r in recs["2k"]][:2],
                         ["niah_single_1.000", "niah_single_1.001"])
        self.assertEqual(receipt["files"]["2k"]["sha256"], spec["sha256"])
        again = self.tmp / "again"
        R.build_set(None, ["2k"], 2, 42, again, count=count_words,
                    tasks=("niah_single_1", "qa_1", "vt"), log=lambda *a, **k: None,
                    src=FakeSources())
        self.assertEqual((again / "ruler-2k.jsonl").read_bytes(),
                         (self.set_dir / "ruler-2k.jsonl").read_bytes())

    def test_load_fails_closed(self):
        with self.assertRaises(E.EvalDataError):
            R.load_set(["2k"], self.tmp / "nothing")
        self._build()
        with self.assertRaises(E.EvalDataError):
            R.load_set(["4k"], self.set_dir)  # context not in the set
        path = self.set_dir / "ruler-2k.jsonl"
        path.write_text(path.read_text().replace("magic", "MAGIC", 1))
        with self.assertRaises(E.EvalDataError):
            R.load_set(["2k"], self.set_dir)

    def test_set_dir_from_env(self):
        with mock.patch.dict(os.environ, {R.RULER_SET_ENV: "other"}):
            self.assertEqual(R.resolve_set_dir(self.tmp).name, "other")
            self.assertEqual(R.resolve_set_dir(self.tmp).parent.name, R.SET_ID)
        with mock.patch.dict(os.environ, {R.RULER_SET_ENV: str(self.tmp / "abs")}):
            self.assertEqual(R.resolve_set_dir(), self.tmp / "abs")


class RulerEngine:
    """raw_post stand-in: answers with every reference except for index 1,
    where it answers with nothing useful; fails ``fail`` item ids."""

    name = "fake-engine"
    host_id = "test"
    model = "fake-model"

    def __init__(self, records, fail=()):
        self.by_prompt = {r["input"] + r["answer_prefix"]: r for r in records}
        self.fail = set(fail)
        self.posts = []
        self._lock = threading.Lock()

    def raw_post(self, path, body, timeout=None):
        with self._lock:
            self.posts.append((path, body))
        rec = self.by_prompt[body["messages"][0]["content"]]
        if rec["id"] in self.fail:
            return 503, "lease expired"
        text = " " + ", ".join(rec["outputs"]) + "." if rec["index"] != 1 else "\x01 no idea"
        return 200, {"choices": [{"message": {"content": text},
                                  "finish_reason": "stop"}],
                     "usage": {"completion_tokens": 7, "prompt_tokens": 100}}

    def contention_receipt(self):
        return {"peer_processes": 0, "quiet": True}


class TestScorerRuns(FrozenSetMixin, unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.store = store_mod.open_store(self.tmp / "bench.sqlite")
        self._build(n=3)
        env = mock.patch.dict(os.environ, {R.RULER_SET_ENV: str(self.set_dir)})
        env.start()
        self.addCleanup(env.stop)
        self.records = R.load_set(["2k"], self.set_dir)[0]["2k"]

    def _args(self, **kw):
        base = dict(out_dir=str(self.tmp / "out"), purpose="quality",
                    model="fake-model", arm=None, concurrency=["2"],
                    dry_run=False, scorer="ruler", contexts=["2k"], limit=None)
        base.update(kw)
        return SimpleNamespace(**base)

    def _receipt(self, run):
        return json.loads((self.tmp / "out" / run.run_id / "receipt.json")
                          .read_text(encoding="utf-8"))

    def test_run_scores_items_and_reports_ruler_scores(self):
        engine = RulerEngine(self.records)
        run = quality_gate.run(quality_gate.WORKLOAD, engine, self.store, self._args())
        self.assertEqual(run.verdict, "valid")
        doc = self._receipt(run)
        chat = doc["results"]["chat"]
        self.assertEqual((chat["passed"], chat["total"]), (6, 9))
        ruler = chat["ruler"]["2k"]
        self.assertEqual(ruler["per_task"], {"niah_single_1": 66.67, "vt": 66.67,
                                             "qa_1": 66.67})
        self.assertEqual(ruler["average"], 66.67)
        self.assertFalse(ruler["complete"])
        self.assertEqual(ruler["nulls"]["vt"], "0/3")
        proto = doc["protocol"]
        self.assertEqual(proto["set"]["files"]["2k"]["sha256"],
                         json.loads((self.set_dir / "manifest.json").read_text())
                         ["contexts"]["2k"]["sha256"])
        self.assertTrue(proto["deviations"])
        self.assertEqual(proto["max_tokens"]["chat"]["vt"], 30)
        cells = {c["cell_id"]: c for c in self.store.query_cells(run.run_id)}
        self.assertIn("ruler.chat.2k.niah_single_1.000", cells)
        cell = cells["ruler.chat.2k.vt.001"]["cell_json"]
        self.assertEqual((cell["task"], cell["context"], cell["score"], cell["ok"]),
                         ("vt", "2k", 0.0, False))
        for path, body in engine.posts:
            self.assertEqual(path, "/v1/chat/completions")
            self.assertEqual(len(body["messages"]), 1)
            self.assertEqual(body["temperature"], 0.0)
            self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
            rec = engine.by_prompt[body["messages"][0]["content"]]
            self.assertEqual(body["max_tokens"], rec["tokens_to_generate"])
            self.assertTrue(body["messages"][0]["content"].endswith(rec["answer_prefix"]))

    def test_limit_takes_the_first_items_per_task(self):
        engine = RulerEngine(self.records)
        run = quality_gate.run(quality_gate.WORKLOAD, engine, self.store,
                               self._args(limit=1))
        self.assertEqual(len(engine.posts), 3)
        self.assertEqual(self._receipt(run)["protocol"]["limit"], 1)

    def test_missing_set_fails_closed(self):
        with mock.patch.dict(os.environ, {R.RULER_SET_ENV: str(self.tmp / "none")}):
            with self.assertRaises(E.EvalDataError):
                quality_gate.run(quality_gate.WORKLOAD, RulerEngine(self.records),
                                 self.store, self._args())

    def test_fill_reruns_only_failed_cells(self):
        source = quality_gate.run(
            quality_gate.WORKLOAD, RulerEngine(self.records, fail={"qa_1.002"}),
            self.store, self._args())
        self.assertEqual(source.verdict, "invalid")
        engine = RulerEngine(self.records)
        fill = quality_gate.run(quality_gate.WORKLOAD, engine, self.store,
                                self._args(fill_from=source.run_id))
        self.assertEqual(fill.verdict, "valid")
        self.assertEqual(len(engine.posts), 1)
        doc = self._receipt(fill)
        self.assertEqual(doc["fill"]["rerun_cells"], ["ruler.chat.2k.qa_1.002"])
        self.assertEqual(doc["results"]["chat"]["ruler"]["2k"]["per_task"]["qa_1"], 66.67)


class TestVendoredPunkt(unittest.TestCase):

    def test_punkt_splits_like_nltk(self):
        try:
            zip_path = E.path_for("ruler-punkt-tab")
        except E.EvalDataError:
            self.skipTest("punkt_tab not fetched")
        from benchlib.vendor.ruler import punkt
        params = punkt.load_punkt_params(zip_path)
        text = ("Punkt knows that the periods in Mr. Smith and Johann S. Bach do "
                "not mark sentence boundaries.  And sometimes sentences can start "
                "with non-capitalized words.  i is a good variable name.")
        self.assertEqual(punkt.sent_tokenize(text, params), [
            "Punkt knows that the periods in Mr. Smith and Johann S. Bach do not "
            "mark sentence boundaries.",
            "And sometimes sentences can start with non-capitalized words.",
            "i is a good variable name."])


if __name__ == "__main__":
    unittest.main()
