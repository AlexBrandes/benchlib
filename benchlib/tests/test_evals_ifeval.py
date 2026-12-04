"""benchlib.evals.ifeval: IFEval (Google's checkers) as a scorer."""
from __future__ import annotations

import json
import random
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from benchlib.core import store as store_mod
from benchlib.corpus import evals as E
from benchlib.evals import ifeval as I
from benchlib.evals import gate as quality_gate

try:
    I.load_evaluation_lib()
    SETUP_ERROR = None
except (I.IfevalSetupError, ImportError) as exc:  # deps or punkt_tab missing
    SETUP_ERROR = str(exc)
needs_setup = unittest.skipIf(SETUP_ERROR is not None,
                              f"ifeval setup missing: {SETUP_ERROR}")

ROWS = [
    {"key": 1001, "prompt": "Write a poem about rain. Do not use any commas. "
                            "Wrap the title in double angular brackets.",
     "instruction_id_list": ["punctuation:no_comma", "detectable_format:title"],
     "kwargs": [{}, {}]},
    {"key": 1002, "prompt": "Name a fruit. Wrap your entire response with double "
                            "quotation marks.",
     "instruction_id_list": ["startend:quotation"], "kwargs": [{}]},
    {"key": 1003, "prompt": "Describe the sea. Include the keywords waves and salt.",
     "instruction_id_list": ["keywords:existence"],
     "kwargs": [{"keywords": ["waves", "salt"]}]},
]
#: Replies the stub engine gives, keyed by the prompt's first word.
REPLIES = {
    "Write": "<<Rain>>\nSoft rain falls on the roof\nand the garden drinks.",
    "Name": '"Apple"',
    "Describe": "The sea is wide.",  # misses both keywords
}


class IfevalEngine:
    """raw_post stand-in answering each prompt from REPLIES."""

    name = "fake-engine"
    host_id = "test"
    model = "fake-model"

    def __init__(self, fail_key=None, replies=None):
        self.posts = []
        self.fail_key = fail_key
        self.replies = replies or REPLIES
        self._lock = threading.Lock()

    def raw_post(self, path, body, timeout=None):
        with self._lock:
            self.posts.append((path, body))
        prompt = body["messages"][0]["content"]
        if self.fail_key and prompt == ROWS[[r["key"] for r in ROWS]
                                            .index(self.fail_key)]["prompt"]:
            return 503, "lease expired"
        reply = self.replies[prompt.split()[0]]
        return 200, {"choices": [{"message": {"content": reply},
                                  "finish_reason": "stop"}],
                     "usage": {"completion_tokens": 9, "prompt_tokens": 30}}

    def contention_receipt(self):
        return {"peer_processes": 0, "quiet": True}


def _args(out, **kw):
    base = dict(out_dir=out, purpose="quality", model="fake-model", arm=None,
                concurrency=["2"], dry_run=False, scorer="ifeval")
    base.update(kw)
    return SimpleNamespace(**base)


def _load(key, runtime_dir=None):
    return {"ifeval-input": ROWS}[key]


class TestIfevalProtocol(unittest.TestCase):

    def test_body_copies_lm_eval_generation(self):
        path, body = I._ifeval_body("m", ROWS[0])
        self.assertEqual(path, "/v1/chat/completions")
        self.assertEqual(body["messages"], [{"role": "user",
                                             "content": ROWS[0]["prompt"]}])
        self.assertEqual((body["max_tokens"], body["temperature"], body["seed"]),
                         (1280, 0.0, 1234))
        self.assertNotIn("stop", body)
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(I.MODES, ("chat",))

    def test_items_keep_file_order_and_limit(self):
        self.assertEqual([r["key"] for r in I.ifeval_items(ROWS)], [1001, 1002, 1003])
        self.assertEqual([r["key"] for r in I.ifeval_items(ROWS, 2)], [1001, 1002])
        with self.assertRaises(E.EvalDataError):
            I.ifeval_items(ROWS + ROWS[:1])

    def test_metrics_are_the_four_standard_accuracies(self):
        scored = [
            {"instruction_ids": ["a", "b"], "strict": [True, False],
             "loose": [True, True], "prompt_strict": False, "prompt_loose": True},
            {"instruction_ids": ["a"], "strict": [True], "loose": [True],
             "prompt_strict": True, "prompt_loose": True},
        ]
        m = I.ifeval_metrics(scored)
        self.assertEqual(m["prompt_level_strict_acc"], 0.5)
        self.assertEqual(m["prompt_level_loose_acc"], 1.0)
        self.assertEqual(m["inst_level_strict_acc"], round(2 / 3, 4))
        self.assertEqual(m["inst_level_loose_acc"], 1.0)
        self.assertEqual(m["per_instruction"], {"a": [2, 2, 2], "b": [0, 1, 1]})


@needs_setup
class TestIfevalScoring(unittest.TestCase):

    def test_pass_and_fail(self):
        ok = I.score_response(ROWS[0], REPLIES["Write"])
        self.assertTrue(ok["ok"])
        self.assertEqual(ok["strict"], [True, True])
        self.assertEqual(ok["instruction_ids"], ROWS[0]["instruction_id_list"])
        bad = I.score_response(ROWS[0], "<<Rain>>\nRain, rain, go away.")
        self.assertFalse(bad["ok"])
        self.assertEqual(bad["strict"], [False, True])
        self.assertFalse(I.score_response(ROWS[2], REPLIES["Describe"])["ok"])

    def test_loose_forgives_a_first_line_and_markdown_stars(self):
        reply = "Sure, here it is:\n<<Rain>>\nSoft rain falls\nand stays."
        s = I.score_response(ROWS[0], reply)
        self.assertEqual((s["strict"], s["loose"]), ([False, True], [True, True]))
        self.assertEqual((s["prompt_strict"], s["prompt_loose"], s["ok"]),
                         (False, True, False))

    def test_empty_reply_follows_nothing(self):
        s = I.score_response(ROWS[1], "   ")
        self.assertEqual((s["strict"], s["loose"]), ([False], [False]))

    def test_sentence_and_word_counts_use_the_pinned_nltk_model(self):
        row = {"key": 7, "prompt": "p",
               "instruction_id_list": ["length_constraints:number_sentences",
                                       "change_case:capital_word_frequency"],
               "kwargs": [{"relation": "less than", "num_sentences": 3},
                          {"capital_frequency": 2, "capital_relation": "at least"}]}
        s = I.score_response(row, "Dr. Smith met the CEO of NASA. They talked.")
        self.assertEqual(s["strict"], [True, True])
        s = I.score_response(row, "One. Two. Three. FOUR.")
        self.assertEqual(s["strict"], [False, False])

    def test_language_check_is_seeded(self):
        row = {"key": 9, "prompt": "p",
               "instruction_id_list": ["language:response_language"],
               "kwargs": [{"language": "de"}]}
        text = "Das ist ein kurzer Satz auf Deutsch."
        self.assertTrue(all(I.score_response(row, text)["ok"] for _ in range(5)))
        self.assertFalse(I.score_response(row, "This is English text, plainly.")["ok"])

    def test_random_letter_items_are_deterministic_and_leave_global_random(self):
        row = {"key": 1122, "prompt": "p",
               "instruction_id_list": ["keywords:letter_frequency"],
               "kwargs": [{"let_relation": "at least", "letter": "#",
                           "let_frequency": 4}]}
        reply = "#ice #cream #summer #fun and more words here " * 2
        state = random.getstate()
        first = [I.score_response(row, reply) for _ in range(5)]
        self.assertEqual(random.getstate(), state)
        self.assertTrue(all(f == first[0] for f in first))
        from benchlib.vendor.ifeval import instructions
        self.assertIs(instructions.random, random)
        # strict and loose check the same letter
        self.assertTrue(first[0]["loose"][0] or not first[0]["strict"][0])

    def test_checker_exception_invalidates_only_its_cell(self):
        ev = I.load_evaluation_lib()
        with mock.patch.object(I, "score_response", side_effect=TypeError("boom")):
            scored, problem = I._score_cell(ROWS[0], {"error": None, "text": "x"}, ev)
        self.assertFalse(scored["ok"])
        self.assertEqual(scored["strict"], [False, False])
        self.assertIn("boom", problem)


@needs_setup
class TestIfevalRuns(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.store = store_mod.open_store(self.tmp / "bench.sqlite")
        patcher = mock.patch.object(E, "load_jsonl", side_effect=_load)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _run(self, engine, **kw):
        return quality_gate.run(quality_gate.WORKLOAD, engine, self.store,
                                _args(str(self.tmp / "out"), **kw))

    def _receipt(self, run):
        return json.loads((self.tmp / "out" / run.run_id / "receipt.json")
                          .read_text(encoding="utf-8"))

    def test_run_scores_cells_and_reports_four_metrics(self):
        engine = IfevalEngine()
        run = self._run(engine)
        self.assertEqual(run.verdict, "valid")
        self.assertEqual(len(engine.posts), 3)
        doc = self._receipt(run)
        chat = doc["results"]["chat"]
        self.assertEqual((chat["passed"], chat["total"], chat["errors"]), (2, 3, 0))
        self.assertEqual(chat["prompt_level_strict_acc"], round(2 / 3, 4))
        self.assertEqual(chat["inst_level_strict_acc"], 0.75)
        self.assertEqual(chat["prompt_level_loose_acc"], round(2 / 3, 4))
        self.assertEqual(chat["inst_level_loose_acc"], 0.75)
        proto = doc["protocol"]
        self.assertEqual(proto["max_tokens"], {"chat": 1280})
        self.assertEqual(proto["seed"], 1234)
        self.assertEqual(proto["upstream"]["commit"], I.UPSTREAM["commit"])
        self.assertEqual(proto["dataset"]["files"]["ifeval-input"]["sha256"],
                         E.FILES["ifeval-input"]["sha256"])
        self.assertTrue(proto["deviations"])
        cells = {c["cell_id"]: c for c in self.store.query_cells(run.run_id)}
        self.assertEqual(sorted(cells), ["ifeval.chat.1001", "ifeval.chat.1002",
                                         "ifeval.chat.1003"])
        payload = cells["ifeval.chat.1001"]["cell_json"]["scorer"]
        self.assertEqual(payload["instruction_ids"],
                         ["punctuation:no_comma", "detectable_format:title"])
        self.assertEqual((payload["ok"], payload["strict"], payload["loose"]),
                         (True, [True, True], [True, True]))
        self.assertFalse(cells["ifeval.chat.1003"]["cell_json"]["scorer"]["ok"])
        self.assertEqual(cells["ifeval.chat.1003"]["verdict"], "valid")

    def test_limit_takes_the_first_items(self):
        engine = IfevalEngine()
        run = self._run(engine, limit=2)
        self.assertEqual(len(engine.posts), 2)
        self.assertEqual(self._receipt(run)["protocol"]["limit"], 2)

    def test_thinking_policy_raises_the_token_limit(self):
        class Thinking(IfevalEngine):
            def raw_post(self, path, body, timeout=None):
                status, out = super().raw_post(path, body, timeout)
                out["choices"][0]["message"]["reasoning_content"] = "Hmm."
                return status, out
        engine = Thinking()
        run = self._run(engine,
                        thinking_policy=quality_gate.THINKING_POLICIES["reasoning"])
        body = engine.posts[0][1]
        self.assertEqual(body["max_tokens"], 16384 + 1024)
        self.assertTrue(body["chat_template_kwargs"]["enable_thinking"])
        self.assertEqual(run.verdict, "valid")

    def test_failed_request_invalidates_its_cell_and_fill_reruns_it(self):
        source = self._run(IfevalEngine(fail_key=1002))
        self.assertEqual(source.verdict, "invalid")
        cells = {c["cell_id"]: c for c in self.store.query_cells(source.run_id)}
        self.assertEqual(cells["ifeval.chat.1002"]["verdict"], "invalid")
        self.assertFalse(cells["ifeval.chat.1002"]["cell_json"]["scorer"]["ok"])
        engine = IfevalEngine()
        fill = self._run(engine, fill_from=source.run_id)
        self.assertEqual(fill.verdict, "valid")
        self.assertEqual(len(engine.posts), 1)
        self.assertIn("Name a fruit", engine.posts[0][1]["messages"][0]["content"])
        doc = self._receipt(fill)
        self.assertEqual(doc["fill"]["rerun_cells"], ["ifeval.chat.1002"])
        self.assertEqual(doc["fill"]["reused_cells"], 2)
        self.assertEqual(doc["results"]["chat"]["passed"], 2)
        self.assertEqual(doc["results"]["chat"]["inst_level_strict_acc"], 0.75)
        cells = {c["cell_id"]: c for c in self.store.query_cells(fill.run_id)}
        self.assertEqual(cells["ifeval.chat.1001"]["cell_json"]["reused_from"],
                         source.run_id)
        self.assertEqual(cells["ifeval.chat.1001"]["cell_json"]["scorer"]["strict"],
                         [True, True])

    def test_dead_run_resumes_and_rescores_saved_answers(self):
        class Dies(IfevalEngine):
            def raw_post(self, path, body, timeout=None):
                if len(self.posts) == 2:
                    raise KeyboardInterrupt
                return super().raw_post(path, body, timeout)
        with self.assertRaises(KeyboardInterrupt):
            self._run(Dies(), concurrency=["1"])
        [dead] = list((self.tmp / "out").iterdir())
        engine = IfevalEngine()
        fill = self._run(engine, fill_from=dead.name)
        self.assertEqual(fill.verdict, "valid")
        self.assertEqual(len(engine.posts), 1)
        doc = self._receipt(fill)
        self.assertEqual(doc["fill"]["rescored_cells"],
                         ["ifeval.chat.1001", "ifeval.chat.1002"])
        self.assertEqual(doc["results"]["chat"]["passed"], 2)

    def test_fill_rejects_a_different_limit(self):
        source = self._run(IfevalEngine(fail_key=1002))
        with self.assertRaises(ValueError):
            self._run(IfevalEngine(), fill_from=source.run_id, arm=["completion"])
        fill = self._run(IfevalEngine(), fill_from=source.run_id, limit=2)
        self.assertEqual(fill.verdict, "invalid")  # protocol differs


class TestIfevalSetup(unittest.TestCase):

    @needs_setup
    def test_missing_model_fails_closed_with_the_fetch_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(I.IfevalSetupError) as ctx:
                I.load_evaluation_lib(runtime_dir=tmp)
        self.assertIn("benchlib.corpus.evals fetch", str(ctx.exception))

    def test_other_package_version_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(I.metadata, "version", return_value="0.0.1"):
            with self.assertRaises(I.IfevalSetupError) as ctx:
                I.load_evaluation_lib(runtime_dir=tmp)
        self.assertIn("pip install nltk==", str(ctx.exception))


def _reference_files_present() -> bool:
    try:
        E.path_for("ifeval-input")
        E.path_for("ifeval-gpt4-responses")
        return True
    except E.EvalDataError:
        return False


@needs_setup
@unittest.skipUnless(_reference_files_present(), "pinned IFEval files not fetched")
class TestIfevalReference(unittest.TestCase):

    def test_dataset_shape(self):
        rows = E.load_jsonl("ifeval-input")
        self.assertEqual(len(rows), 541)
        self.assertEqual(sum(len(r["instruction_id_list"]) for r in rows), 834)

    def test_upstream_gpt4_responses_reproduce_the_paper(self):
        out = I.reproduce_reference()
        self.assertTrue(out["match"])
        self.assertEqual(out["paper_counts"], (416, 697, 429, 712))
        self.assertEqual(out["random_keys"], [1122, 1129])
        self.assertEqual(out["fixed_prompts"], 539)
        self.assertEqual(out["deterministic_counts"], (417, 698, 431, 714))


if __name__ == "__main__":
    unittest.main()
