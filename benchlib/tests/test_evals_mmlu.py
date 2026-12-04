"""benchlib.evals.mmlu: MMLU 5-shot letter log-likelihood."""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import tarfile
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from benchlib.core import store as store_mod
from benchlib.corpus import evals as E
from benchlib.evals import mmlu as M
from benchlib.evals import runner as Q
from benchlib.evals import gate as quality_gate


def _row(q, answer="A"):
    return {"question": q, "choices": [f"{q}-a", f"{q}-b", f"{q}-c", f"{q}-d"],
            "answer": answer}


DEV = {s: [_row(f"{s} dev {i}", "ABCDAB"[i]) for i in range(6)]
       for s in ("abstract_algebra", "world_religions")}
TEST = {"world_religions": [_row("  wr0?  ", "B"), _row("wr1?", "C")],
        "abstract_algebra": [_row("aa0?", "A"), _row("aa1?", "D"),
                             _row("aa2?", "A")]}


def _top(**letters):
    """20 alternatives: the given tokens, then filler below them."""
    pairs = [[t.replace("_", " "), lp] for t, lp in letters.items()]
    floor = min([lp for _, lp in pairs] or [0.0])
    pairs += [[f"filler{i}", floor - 1 - i] for i in range(20 - len(pairs))]
    return pairs


#: Test question -> the first position's top alternatives. ``_A`` is " A".
TOPS = {
    "aa0?": _top(_A=-0.1, _B=-2.5, _C=-3.0, _D=-4.0),           # right
    "aa1?": _top(_A=-0.5, _B=-1.0, _C=-6.0),                    # D absent, wrong
    "aa2?": _top(A=-0.05, _B=-1.5, _A=-2.0, _C=-5.0, _D=-5.5),  # bare A ignored
    "wr0?": _top(**{"ĠB": -0.2, "ĠA": -1.9}),          # raw BPE forms
    "wr1?": _top(Hello=-0.01, The=-0.5),                        # no letter
}


class LogprobEngine:
    """raw_post stand-in answering /v1/completions with crafted logprobs."""

    name = "fake-engine"
    host_id = "test"
    model = "fake-model"

    def __init__(self, fail=(), no_logprobs=()):
        self.fail, self.no_logprobs = set(fail), set(no_logprobs)
        self.posts = []
        self._lock = threading.Lock()

    def raw_post(self, path, body, timeout=None):
        with self._lock:
            self.posts.append((path, body))
        question = body["prompt"].rsplit("\n\n", 1)[1].split("\nA. ")[0]
        if question in self.fail:
            return 503, "lease expired"
        top = TOPS[question]
        choice = {"text": top[0][0], "finish_reason": "length"}
        if question not in self.no_logprobs:
            choice["logprobs"] = {"tokens": [top[0][0]],
                                  "token_logprobs": [top[0][1]],
                                  "top_logprobs": [dict(top)],
                                  "text_offset": [0]}
        return 200, {"choices": [choice],
                     "usage": {"prompt_tokens": 600, "completion_tokens": 1}}

    def contention_receipt(self):
        return {"peer_processes": 0, "quiet": True}


def _args(out, **kw):
    base = dict(out_dir=out, purpose="quality", model="fake-model", arm=None,
                concurrency=["1"], dry_run=False, scorer="mmlu")
    base.update(kw)
    return SimpleNamespace(**base)


class TestPrompt(unittest.TestCase):

    def test_prompt_copies_lm_eval_five_shot_format(self):
        prompt = M.build_prompt("abstract_algebra", DEV["abstract_algebra"][:5],
                                TEST["world_religions"][0])
        self.assertTrue(prompt.startswith(
            "The following are multiple choice questions (with answers) about "
            "abstract algebra.\n\nabstract_algebra dev 0\nA. abstract_algebra "
            "dev 0-a\nB. "))
        self.assertIn("D. abstract_algebra dev 0-d\nAnswer: A\n\n"
                      "abstract_algebra dev 1\n", prompt)
        self.assertIn("Answer: A\n\nwr0?\nA.   wr0?  -a\n", prompt)  # strip q only
        self.assertTrue(prompt.endswith("D.   wr0?  -d\nAnswer:"))
        self.assertEqual(prompt.count("\nAnswer:"), 6)
        self.assertNotIn("dev 5", prompt)

    def test_items_are_grouped_by_subject_with_stable_ids(self):
        items = M.items_for(DEV, TEST)
        self.assertEqual([it[0] for it in items], [
            "mmlu.completion.abstract_algebra.0000",
            "mmlu.completion.abstract_algebra.0001",
            "mmlu.completion.abstract_algebra.0002",
            "mmlu.completion.world_religions.0000",
            "mmlu.completion.world_religions.0001"])
        self.assertEqual([it[4] for it in items], ["A", "D", "A", "B", "C"])

    def test_limit_keeps_the_first_items_of_every_subject(self):
        items = M.items_for(DEV, TEST, limit=1)
        self.assertEqual([it[0] for it in items], [
            "mmlu.completion.abstract_algebra.0000",
            "mmlu.completion.world_religions.0000"])
        self.assertEqual(M.items_for(DEV, TEST, limit=2),
                         M.items_for(DEV, TEST)[:2] + M.items_for(DEV, TEST)[3:5])

    def test_body_asks_one_token_greedy_top20(self):
        self.assertEqual(M._body("m", "p"), {"model": "m", "prompt": "p",
                                             "max_tokens": 1, "temperature": 0.0,
                                             "logprobs": 20})


class TestLetterScores(unittest.TestCase):

    def test_argmax_over_spaced_letters(self):
        s = M.letter_scores(TOPS["aa0?"], "A")
        self.assertEqual((s["pred"], s["ok"], s["absent"]), ("A", True, 0))
        self.assertEqual(s["logprobs"], {"A": -0.1, "B": -2.5, "C": -3.0, "D": -4.0})
        self.assertEqual(s["matched_tokens"]["A"], " A")
        self.assertEqual(s["top1"], {"token": " A", "logprob": -0.1})

    def test_missing_letter_is_null_and_ranks_below_present(self):
        s = M.letter_scores(TOPS["aa1?"], "D")
        self.assertIsNone(s["logprobs"]["D"])
        self.assertIsNone(s["matched_tokens"]["D"])
        self.assertEqual((s["pred"], s["ok"], s["absent"]), ("A", False, 1))
        self.assertLess(s["floor_logprob"], -6.0)
        self.assertEqual(s["top_k"], 20)

    def test_bare_letter_is_recorded_not_scored(self):
        s = M.letter_scores(TOPS["aa2?"], "A")
        self.assertEqual(s["top1"]["token"], "A")
        self.assertEqual(s["bare_logprobs"]["A"], -0.05)
        self.assertEqual(s["logprobs"]["A"], -2.0)
        self.assertEqual(s["pred"], "B")  # " B" -1.5 beats " A" -2.0
        self.assertFalse(s["ok"])

    def test_raw_vocab_spellings_match_the_spaced_letter(self):
        s = M.letter_scores(TOPS["wr0?"], "B")
        self.assertEqual(s["matched_tokens"], {"A": "ĠA", "B": "ĠB",
                                               "C": None, "D": None})
        self.assertEqual((s["pred"], s["ok"], s["absent"]), ("B", True, 2))

    def test_no_letter_means_no_prediction(self):
        s = M.letter_scores(TOPS["wr1?"], "C")
        self.assertEqual((s["pred"], s["ok"], s["invalid"], s["absent"]),
                         (None, False, True, 4))

    def test_ties_take_the_first_letter(self):
        s = M.letter_scores(_top(_C=-1.0, _B=-1.0), "B")
        self.assertEqual(s["pred"], "B")

    def test_reads_completions_and_chat_style_logprobs(self):
        legacy = {"choices": [{"logprobs": {"top_logprobs": [{" B": -2.0, " A": -0.5}]}}]}
        chat = {"choices": [{"logprobs": {"content": [{"token": " B", "logprob": -0.1,
                                                      "top_logprobs": [
                                                          {"token": " A", "logprob": -3.0},
                                                          {"token": " B", "logprob": -0.1}]}]}}]}
        self.assertEqual(M.top_logprobs_of(legacy), [[" A", -0.5], [" B", -2.0]])
        self.assertEqual(M.top_logprobs_of(chat), [[" B", -0.1], [" A", -3.0]])
        self.assertIsNone(M.top_logprobs_of({"choices": [{"text": "A"}]}))


class TestData(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.rt = Path(self._tmp.name)
        files = {"data/dev/x_dev.csv": b'"Q, quoted",1,2,3,NA,B\r\n',
                 "data/test/x_test.csv": b"q?,a,b,c,d,D\n",
                 "data/aux/other.csv": b"ignored\n"}
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tar:
            for name, data in files.items():
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
        E.eval_dir(self.rt).mkdir(parents=True)
        (E.eval_dir(self.rt) / "t.tar").write_bytes(buf.getvalue())
        self.members = {n: hashlib.sha256(d).hexdigest() for n, d in files.items()
                        if "/aux/" not in n}
        spec = {"name": "t.tar", "url": "x",
                "sha256": hashlib.sha256(buf.getvalue()).hexdigest(),
                "rows": None, "members": self.members}
        patcher = mock.patch.dict(E.FILES, {M.DATA_KEY: spec})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_extracts_pinned_members_only_and_verifies_them(self):
        root = M._extract(self.rt)
        self.assertEqual(sorted(str(p.relative_to(root)) for p in root.rglob("*")
                                if p.is_file()), sorted(self.members))
        rows = M._parse_csv("x", (root / "data/dev/x_dev.csv").read_bytes())
        self.assertEqual(rows, [{"question": "Q, quoted",
                                 "choices": ["1", "2", "3", "NA"], "answer": "B"}])
        (root / "data/test/x_test.csv").write_bytes(b"q?,a,b,c,d,A\n")  # tampered
        M._extract(self.rt)
        self.assertEqual((root / "data/test/x_test.csv").read_bytes(),
                         b"q?,a,b,c,d,D\n")

    def test_member_not_matching_its_pin_fails_closed(self):
        self.members["data/test/x_test.csv"] = "0" * 64
        with self.assertRaises(E.EvalDataError):
            M._extract(self.rt)

    def test_real_pin_covers_57_subjects_both_splits(self):
        pin = json.loads((Path(E.__file__).with_name("eval_pins") / "mmlu.json")
                         .read_text())[M.DATA_KEY]
        names = sorted(pin["members"])
        self.assertEqual(len(names), 114)
        self.assertEqual(sorted({n.split("/")[2].rsplit("_", 1)[0] for n in names}),
                         sorted(M.SUBJECTS))


class TestMmluRuns(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.store = store_mod.open_store(self.tmp / "bench.sqlite")
        patcher = mock.patch.object(M, "load_data", return_value=(DEV, TEST))
        patcher.start()
        self.addCleanup(patcher.stop)
        patcher = mock.patch.object(M, "_dataset_receipt",
                                    return_value={"corpus_id": "test"})
        patcher.start()
        self.addCleanup(patcher.stop)

    def _run(self, engine, **kw):
        return quality_gate.run(quality_gate.WORKLOAD, engine, self.store,
                                _args(str(self.tmp / "out"), **kw))

    def _receipt(self, run):
        return json.loads((self.tmp / "out" / run.run_id / "receipt.json")
                          .read_text(encoding="utf-8"))

    def test_scores_items_and_reports_micro_and_macro(self):
        engine = LogprobEngine()
        run = self._run(engine)
        self.assertEqual(run.verdict, "valid")
        doc = self._receipt(run)
        r = doc["results"]["completion"]
        self.assertEqual((r["passed"], r["total"], r["errors"]), (2, 5, 0))
        self.assertNotIn("truncated", r)
        self.assertEqual(r["no_answer"], 1)
        self.assertEqual(r["accuracy_micro"], 0.4)
        self.assertEqual(r["accuracy_macro"], round((1 / 3 + 1 / 2) / 2, 4))
        self.assertEqual(r["per_subject"]["abstract_algebra"],
                         {"passed": 1, "total": 3, "accuracy": 0.3333})
        self.assertEqual(r["per_category"]["humanities"]["total"], 2)
        self.assertEqual((r["absent_letter_items"], r["absent_letters"],
                          r["no_letter_items"], r["bare_letter_items"]),
                         (3, 7, 1, 1))
        self.assertEqual(r["pred_distribution"], {"A": 2, "B": 2, "C": 0, "D": 0})
        self.assertEqual(r["headline"], "accuracy_micro")
        proto = doc["protocol"]
        self.assertEqual((proto["shots"], proto["limit"], proto["items"]), (5, None, 5))
        self.assertEqual(proto["continuations"], [" A", " B", " C", " D"])
        self.assertEqual(proto["request"]["logprobs"], 20)
        self.assertTrue(proto["deviations"])
        # requests in subject order, one token, greedy, top-20
        prompts = [b["prompt"] for _, b in engine.posts]
        self.assertTrue(all("about abstract algebra." in p for p in prompts[:3]))
        self.assertTrue(all("about world religions." in p for p in prompts[3:]))
        self.assertTrue(all(b["max_tokens"] == 1 and b["logprobs"] == 20
                            and b["temperature"] == 0.0 for _, b in engine.posts))
        cells = {c["cell_id"]: c for c in self.store.query_cells(run.run_id)}
        aa1 = cells["mmlu.completion.abstract_algebra.0001"]["cell_json"]["scorer"]
        self.assertEqual(aa1["logprobs"], {"A": -0.5, "B": -1.0, "C": -6.0, "D": None})
        self.assertEqual((aa1["pred"], aa1["label"], aa1["ok"]), ("A", "D", False))
        self.assertEqual(aa1["top1"]["token"], " A")
        wr1 = cells["mmlu.completion.world_religions.0001"]
        self.assertEqual(wr1["verdict"], "valid")  # no letter: scored wrong
        path = self.tmp / "out" / run.run_id / doc["outputs"]["file"]
        with gzip.open(path, "rt", encoding="utf-8") as fp:
            records = [json.loads(line) for line in fp]
        self.assertEqual(len(records), 5)
        self.assertEqual(len(records[0]["top_logprobs"]), 20)

    def test_limit_is_recorded_and_subsets_each_subject(self):
        engine = LogprobEngine()
        run = self._run(engine, limit=1)
        doc = self._receipt(run)
        self.assertEqual(doc["protocol"]["limit"], 1)
        self.assertEqual(doc["results"]["completion"]["total"], 2)
        self.assertEqual(sorted(c["cell_id"] for c in self.store.query_cells(run.run_id)),
                         ["mmlu.completion.abstract_algebra.0000",
                          "mmlu.completion.world_religions.0000"])

    def test_response_without_logprobs_invalidates_its_cell(self):
        run = self._run(LogprobEngine(no_logprobs={"aa0?"}))
        self.assertEqual(run.verdict, "invalid")
        cells = {c["cell_id"]: c for c in self.store.query_cells(run.run_id)}
        self.assertEqual(cells["mmlu.completion.abstract_algebra.0000"]["invalid_reason"],
                         "response carries no top logprobs")
        self.assertEqual(self._receipt(run)["results"]["completion"]["errors"], 1)

    def test_fill_reruns_only_failed_cells(self):
        source = self._run(LogprobEngine(fail={"aa1?"}))
        self.assertEqual(source.verdict, "invalid")
        engine = LogprobEngine()
        fill = self._run(engine, fill_from=source.run_id)
        self.assertEqual(fill.verdict, "valid")
        self.assertEqual(len(engine.posts), 1)
        self.assertIn("aa1?", engine.posts[0][1]["prompt"])
        doc = self._receipt(fill)
        self.assertEqual(doc["fill"]["rerun_cells"],
                         ["mmlu.completion.abstract_algebra.0001"])
        self.assertEqual(doc["results"]["completion"]["passed"], 2)
        cells = {c["cell_id"]: c for c in self.store.query_cells(fill.run_id)}
        reused = cells["mmlu.completion.abstract_algebra.0000"]["cell_json"]
        self.assertEqual(reused["reused_from"], source.run_id)
        self.assertEqual(reused["scorer"]["logprobs"]["A"], -0.1)

    def test_fill_with_a_different_limit_is_invalid(self):
        source = self._run(LogprobEngine(fail={"aa1?"}), limit=2)
        fill = self._run(LogprobEngine(), fill_from=source.run_id)
        self.assertEqual(fill.verdict, "invalid")

    def test_dead_run_resumes_from_saved_logprobs(self):
        class Dies(LogprobEngine):
            def raw_post(self, path, body, timeout=None):
                if len(self.posts) == 2:
                    raise KeyboardInterrupt
                return super().raw_post(path, body, timeout)
        with self.assertRaises(KeyboardInterrupt):
            self._run(Dies())
        [dead] = list((self.tmp / "out").iterdir())
        saved = [json.loads(x) for x in (dead / Q.ANSWERS_FILE).read_text().splitlines()]
        self.assertEqual(len(saved[0]["top_logprobs"]), 20)
        engine = LogprobEngine()
        fill = self._run(engine, fill_from=dead.name)
        self.assertEqual(fill.verdict, "valid")
        self.assertEqual(len(engine.posts), 3)
        doc = self._receipt(fill)
        self.assertEqual(doc["fill"]["rescored_cells"],
                         ["mmlu.completion.abstract_algebra.0000",
                          "mmlu.completion.abstract_algebra.0001"])
        self.assertEqual(doc["results"]["completion"]["passed"], 2)
        self.assertEqual(doc["outputs"]["records"], 5)

    def test_chat_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            self._run(LogprobEngine(), arm=["chat"])


if __name__ == "__main__":
    unittest.main()
