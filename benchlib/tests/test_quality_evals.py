"""benchlib.evals.runner: GSM8K / HumanEval / context-window."""
from __future__ import annotations

import gzip
import hashlib
import json
import shutil
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from benchlib.core import store as store_mod
from benchlib.corpus import evals as E
from benchlib.evals import runner as Q
from benchlib.evals import gate as quality_gate

TRAIN = [{"question": f"q{i}?", "answer": f"work {i}\n#### {i}"}
         for i in range(5)]
TEST = [{"question": "How many?", "answer": "2 + 2 = 4\n#### 4"},
        {"question": "Total cost?", "answer": "#### 1,250"}]
PROBLEM = {"task_id": "HumanEval/0", "entry_point": "add",
           "prompt": "from typing import List\n\n\ndef add(a: int, b: int) -> int:\n"
                     '    """Sum."""\n',
           "test": "def check(candidate):\n    assert candidate(2, 3) == 5\n",
           "canonical_solution": "    return a + b\n"}
HAS_SANDBOX = shutil.which("sandbox-exec") is not None


class FakeEngine:
    """raw_post stand-in: answers GSM8K with the label for question 0 only,
    HumanEval with a correct or wrong body, and enforces a window."""

    name = "fake-engine"
    host_id = "test"
    model = "fake-model"

    def __init__(self, window=64, he_correct=True):
        self.window = window
        self.he_correct = he_correct
        self.posts = []
        self._lock = threading.Lock()

    def raw_post(self, path, body, timeout=None):
        with self._lock:
            self.posts.append((path, body))
        if path == "/tokenize":
            return 200, {"tokens": [1, 2, 3], "max_model_len": self.window}
        prompt = body.get("prompt")
        if isinstance(prompt, list):
            if len(prompt) + body["max_tokens"] > self.window:
                return 400, {"error": "too long"}
            return 200, self._completion("x")
        text = prompt if prompt is not None else body["messages"][0]["content"]
        if "Question" in text:
            reply = " The answer is 4." if "How many?" in text else " 7"
        else:
            code = "    return a + b\n" if self.he_correct else "    return a - b\n"
            reply = code if path == "/v1/completions" else (
                f"```python\ndef add(a, b):\n{code}```")
        if path == "/v1/completions":
            return 200, self._completion(reply)
        return 200, {"choices": [{"message": {"content": reply},
                                  "finish_reason": "stop"}],
                     "usage": {"completion_tokens": 5, "prompt_tokens": 50}}

    @staticmethod
    def _completion(text):
        return {"choices": [{"text": text, "finish_reason": "stop"}],
                "usage": {"completion_tokens": 5, "prompt_tokens": 50}}

    def contention_receipt(self):
        return {"peer_processes": 0, "quiet": True}


def _args(out, **kw):
    base = dict(out_dir=out, purpose="quality", model="fake-model", arm=None,
                concurrency=["2"], dry_run=False)
    base.update(kw)
    return SimpleNamespace(**base)


def _load(key, runtime_dir=None):
    return {"gsm8k-train": TRAIN, "gsm8k-test": TEST,
            "humaneval": [PROBLEM]}[key]


class TestGsm8kProtocol(unittest.TestCase):

    def test_answer_is_last_integer_without_commas(self):
        self.assertEqual(Q.gsm8k_answer("3 apples, then 1,250 total"), 1250)
        self.assertEqual(Q.gsm8k_answer("no digits"), Q.GSM8K_INVALID)
        # ast.literal_eval rejects a leading zero: the script scores it invalid
        self.assertEqual(Q.gsm8k_answer("code 007"), Q.GSM8K_INVALID)

    def test_prompt_is_five_shots_then_question(self):
        (prompt, label), _ = Q.gsm8k_prompts(TRAIN, TEST)
        self.assertEqual(label, 4)
        self.assertTrue(prompt.startswith("Question: q0?\nAnswer: work 0\n#### 0\n\n"))
        self.assertEqual(prompt.count("Question:"), 6)
        self.assertTrue(prompt.endswith("Question: How many?\nAnswer:"))

    def test_bodies_copy_the_script(self):
        path, body = Q._gsm8k_body("m", "P", "completion")
        self.assertEqual(path, "/v1/completions")
        self.assertEqual((body["max_tokens"], body["temperature"], body["seed"],
                          body["stop"]),
                         (256, 0.0, 42, ["Question", "Assistant:", "<|separator|>"]))
        path, body = Q._gsm8k_body("m", "P", "chat")
        self.assertEqual(path, "/v1/chat/completions")
        self.assertNotIn("stop", body)
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(body["max_tokens"], 1024)


class TestHumanEvalProgram(unittest.TestCase):

    def test_completion_program_is_prompt_plus_completion(self):
        prog = Q.humaneval_program(PROBLEM, "    return a + b\n", "completion")
        self.assertTrue(prog.startswith(PROBLEM["prompt"] + "    return a + b\n"))
        self.assertTrue(prog.rstrip().endswith("check(add)"))

    def test_completion_body_fits_the_engine_stop_limit(self):
        _path, body = Q._humaneval_body("m", PROBLEM, "completion")
        self.assertLessEqual(len(body["stop"]), 4)
        prog = Q.humaneval_program(PROBLEM, "    return a + b\nprint(1)\n",
                                   "completion")
        self.assertNotIn("print(1)", prog)

    def test_chat_program_uses_fenced_block_and_prompt_imports(self):
        reply = "Sure.\n```python\ndef add(a, b):\n    return a + b\n```\nDone."
        prog = Q.humaneval_program(PROBLEM, reply, "chat")
        self.assertTrue(prog.startswith("from typing import List\n"))
        self.assertIn("def add(a, b):", prog)
        self.assertNotIn("Sure.", prog)

    def test_chat_reply_without_definition_gets_the_prompt(self):
        prog = Q.humaneval_program(PROBLEM, "```\n    return a + b\n```", "chat")
        self.assertIn(PROBLEM["prompt"], prog)

    @unittest.skipUnless(HAS_SANDBOX, "needs sandbox-exec (macOS)")
    def test_execution_pass_fail_timeout_and_no_network(self):
        ok = Q.humaneval_program(PROBLEM, PROBLEM["canonical_solution"], "completion")
        self.assertEqual(Q.execute_program(ok), "passed")
        bad = Q.humaneval_program(PROBLEM, "    return a - b\n", "completion")
        self.assertTrue(Q.execute_program(bad).startswith("failed: AssertionError"))
        self.assertEqual(Q.execute_program("while True:\n    pass\n", 0.5),
                         "timed out")
        net = Q.execute_program("import socket\n"
                                "socket.create_connection(('1.1.1.1', 80), 2)\n")
        self.assertTrue(net.startswith("failed: PermissionError"), net)

    @unittest.skipUnless(HAS_SANDBOX, "needs sandbox-exec (macOS)")
    def test_writes_outside_the_sandbox_dir_are_refused(self):
        target = Path(tempfile.gettempdir()) / "benchlib-he-escape-test"
        target.unlink(missing_ok=True)
        res = Q.execute_program(f"open({str(target)!r}, 'w').write('x')\n")
        self.assertTrue(res.startswith("failed: PermissionError"), res)
        self.assertFalse(target.exists())


GPQA_ROWS = [{"Record ID": f"rec{i}", "Question": f"Synthetic question {i}?",
              "Correct Answer": f"right {i}", "Incorrect Answer 1": f"wrong {i}a",
              "Incorrect Answer 2": f"wrong {i}b", "Incorrect Answer 3": f"wrong {i}c",
              "High-level domain": ("Physics", "Chemistry", "Biology")[i % 3]}
             for i in range(4)]


class GpqaEngine(FakeEngine):
    """Answers GPQA with the correct letter except for question 0."""

    def __init__(self, thinking=False):
        super().__init__()
        self.thinking = thinking

    def raw_post(self, path, body, timeout=None):
        with self._lock:
            self.posts.append((path, body))
        text = body["messages"][0]["content"]
        letter = next(line[0] for line in text.splitlines()
                      if line[1:3] == ") " and line[3:].startswith("right"))
        if "question 0?" in text:
            letter = "A" if letter != "A" else "B"
        msg = {"content": f"Reasoning.\nAnswer: {letter}"}
        if self.thinking:
            msg["reasoning_content"] = "Thinking."
        return 200, {"choices": [{"message": msg, "finish_reason": "stop"}],
                     "usage": {"completion_tokens": 9, "prompt_tokens": 80}}


class TestGpqaProtocol(unittest.TestCase):

    def test_template_and_pattern_copy_simple_evals(self):
        self.assertTrue(Q.GPQA_TEMPLATE.startswith(
            "Answer the following multiple choice question. The last line of "
            "your response should be of the following format: 'Answer: $LETTER' "
            "(without quotes) where LETTER is one of ABCD. Think step by step "
            "before answering.\n\n{Question}\n\nA) {A}\n"))
        self.assertEqual(Q.GPQA_ANSWER_PATTERN,
                         r"(?i)Answer[ \t]*:[ \t]*\$?([A-D])\$?")

    def test_answer_is_first_match_case_insensitive_letter(self):
        self.assertEqual(Q.gpqa_answer("x\nAnswer: $C$"), "C")
        self.assertEqual(Q.gpqa_answer("answer: B ... Answer: D"), "B")
        self.assertEqual(Q.gpqa_answer("answer:b"), "b")  # scored wrong, as upstream
        self.assertIsNone(Q.gpqa_answer("The answer is C"))

    def test_items_follow_random0_order_and_repeat_one_is_stable(self):
        one = Q.gpqa_items(GPQA_ROWS, 1)
        three = Q.gpqa_items(GPQA_ROWS, 3)
        self.assertEqual(len(three), 12)
        self.assertEqual(three[:4], one)
        self.assertEqual([(r, i) for r, i, *_ in three[4:6]], [(1, 0), (1, 1)])
        import random
        rng = random.Random(0)
        for (_r, idx, _rec, prompt, letter) in three:
            perm = rng.sample(range(4), 4)
            self.assertEqual(letter, "ABCD"[perm.index(0)])
            self.assertIn(f"{letter}) right {idx}", prompt)

    def test_body_is_greedy_thinking_off_untruncated(self):
        path, body = Q._gpqa_body("m", "P")
        self.assertEqual(path, "/v1/chat/completions")
        self.assertEqual((body["temperature"], body["max_tokens"]), (0.0, 8192))
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})


class TestEvalRuns(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.store = store_mod.open_store(self.tmp / "bench.sqlite")
        patcher = mock.patch.object(E, "load_jsonl", side_effect=_load)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _receipt(self, run):
        return json.loads((self.tmp / "out" / run.run_id / "receipt.json")
                          .read_text(encoding="utf-8"))

    def test_gsm8k_scores_both_modes_and_wrong_answers_stay_valid(self):
        engine = FakeEngine()
        run = quality_gate.run(quality_gate.WORKLOAD, engine, self.store,
                               _args(str(self.tmp / "out"), scorer="gsm8k"))
        self.assertEqual(run.verdict, "valid")
        doc = self._receipt(run)
        for mode in ("completion", "chat"):
            self.assertEqual(doc["results"][mode]["passed"], 1)
            self.assertEqual(doc["results"][mode]["total"], 2)
        self.assertEqual(doc["pass_rate"], {"passed": 2, "total": 4})
        self.assertEqual(doc["protocol"]["shots"], 5)
        self.assertEqual(doc["protocol"]["dataset"]["files"]["gsm8k-test"]["sha256"],
                         E.FILES["gsm8k-test"]["sha256"])
        cells = self.store.query_cells(run.run_id)
        self.assertEqual(len(cells), 4)
        self.assertTrue(all(c["verdict"] == "valid" for c in cells))

    def test_reasoning_policy_reserves_room_for_scored_chat_answer(self):
        class Reasoning(FakeEngine):
            def raw_post(self, path, body, timeout=None):
                status, out = super().raw_post(path, body, timeout)
                if path == "/v1/chat/completions":
                    choice = out["choices"][0]
                    choice["message"]["reasoning_content"] = "Working through the problem."
                    if body["max_tokens"] < 2048:
                        choice["message"]["content"] = ""
                        choice["finish_reason"] = "length"
                return status, out

        run = quality_gate.run(
            quality_gate.WORKLOAD, Reasoning(), self.store,
            _args(str(self.tmp / "out"), scorer="gsm8k",
                  thinking_policy=quality_gate.THINKING_POLICIES["reasoning"]))
        self.assertEqual(run.verdict, "valid")
        results = self._receipt(run)["results"]
        self.assertEqual(results["chat"]["passed"], 1)
        self.assertEqual(results["completion"]["passed"], 1)

    def test_sampling_and_budget_override_reach_chat_requests_only(self):
        seen = []

        class Sampled(FakeEngine):
            def raw_post(self, path, body, timeout=None):
                seen.append((path, body, timeout))
                status, out = super().raw_post(path, body, timeout)
                if path == "/v1/chat/completions":
                    out["choices"][0]["message"]["reasoning_content"] = "Thinking."
                return status, out

        policy = dict(quality_gate.THINKING_POLICIES["reasoning"],
                      thinking_budget=60000,
                      sampling={"temperature": 1.0, "top_p": 0.95})
        run = quality_gate.run(
            quality_gate.WORKLOAD, Sampled(), self.store,
            _args(str(self.tmp / "out"), scorer="gsm8k", thinking_policy=policy))
        self.assertEqual(run.verdict, "valid")
        chat = [(b, t) for p, b, t in seen if p == "/v1/chat/completions"]
        comp = [b for p, b, _ in seen if p == "/v1/completions"]
        self.assertTrue(chat and comp)
        for body, timeout in chat:
            self.assertEqual((body["temperature"], body["top_p"]), (1.0, 0.95))
            self.assertEqual(body["max_tokens"], 61024)
            self.assertTrue(body["chat_template_kwargs"]["enable_thinking"])
            self.assertGreaterEqual(timeout, 61024 / Q.CHAT_MIN_TOKENS_PER_S)
        for body in comp:
            self.assertEqual(body["temperature"], 0.0)
            self.assertNotIn("top_p", body)
        protocol = self._receipt(run)["protocol"]
        self.assertEqual(protocol["temperature"], {"completion": 0.0, "chat": 1.0})
        self.assertEqual(protocol["thinking_policy"]["sampling"]["top_p"], 0.95)

    def test_cut_off_reply_is_a_scored_wrong_answer(self):
        class Exhausted(FakeEngine):
            def raw_post(self, path, body, timeout=None):
                status, out = super().raw_post(path, body, timeout)
                if path == "/v1/chat/completions":
                    choice = out["choices"][0]
                    choice["message"]["reasoning_content"] = "Unfinished reasoning."
                    choice["message"]["content"] = ""
                    choice["finish_reason"] = "length"
                return status, out

        run = quality_gate.run(
            quality_gate.WORKLOAD, Exhausted(), self.store,
            _args(str(self.tmp / "out"), scorer="gsm8k", arm=["chat"],
                  thinking_policy=quality_gate.THINKING_POLICIES["reasoning"]))
        self.assertEqual(run.verdict, "valid")
        chat = self._receipt(run)["results"]["chat"]
        self.assertEqual((chat["passed"], chat["errors"], chat["truncated"],
                          chat["no_answer"]), (0, 0, 2, 2))

    def test_full_replies_go_to_the_outputs_file(self):
        run = self._gpqa(GpqaEngine(thinking=True),
                         thinking_policy=quality_gate.THINKING_POLICIES["reasoning"])
        outputs = self._receipt(run)["outputs"]
        path = self.tmp / "out" / run.run_id / outputs["file"]
        self.assertEqual(outputs["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
        with gzip.open(path, "rt", encoding="utf-8") as fp:
            records = [json.loads(line) for line in fp]
        self.assertEqual(len(records), outputs["records"])
        self.assertEqual(len(records), 4)
        self.assertEqual(records[0]["reasoning"], "Thinking.")
        self.assertIn("Answer: ", records[0]["content"])
        stored = self.store.query_samples(run.run_id)[0]
        self.assertNotIn("reasoning", stored["correctness_json"])

    def _broken_gpqa(self, question):
        class Broken(GpqaEngine):
            def raw_post(self, path, body, timeout=None):
                if f"question {question}?" in body["messages"][0]["content"]:
                    with self._lock:
                        self.posts.append((path, body))
                    return 503, "lease expired"
                return super().raw_post(path, body, timeout)
        return Broken()

    def test_fill_reruns_only_failed_cells_and_merges_valid(self):
        source = self._gpqa(self._broken_gpqa(1))
        self.assertEqual(source.verdict, "invalid")
        engine = GpqaEngine()
        fill = self._gpqa(engine, fill_from=source.run_id)
        self.assertEqual(fill.verdict, "valid")
        self.assertEqual(len(engine.posts), 1)
        self.assertIn("question 1?", engine.posts[0][1]["messages"][0]["content"])
        receipt = self._receipt(fill)
        self.assertEqual(receipt["fill"]["source_run"], source.run_id)
        self.assertEqual(receipt["fill"]["rerun_cells"], ["gpqa.chat.r0.001"])
        self.assertEqual(receipt["fill"]["reused_cells"], 3)
        self.assertEqual((receipt["results"]["chat"]["passed"],
                          receipt["results"]["chat"]["total"]), (3, 4))
        self.assertIn(f"filled-from:{source.run_id}", fill.notes)
        cells = {c["cell_id"]: c for c in self.store.query_cells(fill.run_id)}
        self.assertEqual(cells["gpqa.chat.r0.000"]["cell_json"]["reused_from"],
                         source.run_id)
        self.assertNotIn("reused_from", cells["gpqa.chat.r0.001"]["cell_json"])
        self.assertEqual(receipt["outputs"]["records"], 1)

    def test_fill_rescores_plugin_listed_reasons_without_resampling(self):
        source = self._gpqa(GpqaEngine())
        with self.store.conn:
            self.store.conn.execute(
                "UPDATE cells SET verdict='invalid', invalid_reason=? "
                "WHERE run_id=? AND cell_id='gpqa.chat.r0.002'",
                ("scored differently by an older version", source.run_id))
        engine = GpqaEngine()
        plugin = SimpleNamespace(
            FILL_RESCORE_REASONS=["scored differently by an older version"])
        with mock.patch("benchlib.plugins.loaded", return_value=[plugin]):
            fill = self._gpqa(engine, fill_from=source.run_id)
        self.assertEqual(engine.posts, [])
        self.assertEqual(fill.verdict, "valid")
        receipt = self._receipt(fill)
        self.assertEqual(receipt["fill"]["rescored_cells"], ["gpqa.chat.r0.002"])
        self.assertEqual(receipt["fill"]["rerun_cells"], [])
        self.assertEqual(receipt["results"]["chat"]["passed"], 3)

    def test_answers_are_saved_as_they_finish_and_a_dead_run_resumes(self):
        class Dies(GpqaEngine):
            def raw_post(self, path, body, timeout=None):
                if len(self.posts) == 2:
                    raise KeyboardInterrupt  # the process is killed mid-run
                return super().raw_post(path, body, timeout)
        with self.assertRaises(KeyboardInterrupt):
            self._gpqa(Dies(), concurrency=["1"])
        [dead] = [d for d in (self.tmp / "out").iterdir()]
        saved = (dead / Q.ANSWERS_FILE).read_text().splitlines()
        self.assertEqual([json.loads(x)["cell_id"] for x in saved],
                         ["gpqa.chat.r0.000", "gpqa.chat.r0.001"])
        with (dead / Q.ANSWERS_FILE).open("a") as fp:
            fp.write('{"cell_id": "gpqa.chat.r0.002", "sta')  # cut off by the kill
        engine = GpqaEngine()
        fill = self._gpqa(engine, fill_from=dead.name)
        self.assertEqual(fill.verdict, "valid")
        self.assertEqual(len(engine.posts), 2)  # questions 2 and 3 only
        receipt = self._receipt(fill)
        self.assertEqual(receipt["fill"]["rescored_cells"],
                         ["gpqa.chat.r0.000", "gpqa.chat.r0.001"])
        self.assertEqual(receipt["results"]["chat"]["passed"], 3)
        self.assertEqual(receipt["outputs"]["records"], 4)
        self.assertFalse((Path(fill.dir_path) / Q.ANSWERS_FILE).exists())

    def test_fill_rejects_a_different_protocol(self):
        source = self._gpqa(self._broken_gpqa(1))
        with self.assertRaises(ValueError):
            self._gpqa(GpqaEngine(), fill_from=source.run_id, repeats=2)
        with self.assertRaises(ValueError):
            self._gpqa(GpqaEngine(), fill_from=source.run_id,
                       thinking_policy=quality_gate.THINKING_POLICIES["reasoning"])
        with self.assertRaises(ValueError):
            quality_gate.run(quality_gate.WORKLOAD, FakeEngine(), self.store,
                             _args(str(self.tmp / "out"), scorer="gsm8k",
                                   fill_from=source.run_id))
        with self.assertRaises(ValueError):
            self._gpqa(GpqaEngine(), fill_from="quality-gate.nope")

    def _gpqa(self, engine, **kw):
        with mock.patch.object(E, "load_csv", return_value=GPQA_ROWS):
            return quality_gate.run(quality_gate.WORKLOAD, engine, self.store,
                                    _args(str(self.tmp / "out"), scorer="gpqa", **kw))

    def test_gpqa_scores_repeats_and_domains(self):
        run = self._gpqa(GpqaEngine(), repeats=2)
        self.assertEqual(run.verdict, "valid")
        receipt = self._receipt(run)
        chat = receipt["results"]["chat"]
        self.assertEqual((chat["passed"], chat["total"], chat["no_answer"]), (6, 8, 0))
        self.assertEqual(chat["per_repeat_accuracy"], [0.75, 0.75])
        self.assertEqual(chat["per_domain"]["Physics"], {"passed": 2, "total": 4})
        self.assertEqual(receipt["protocol"]["repeats"], 2)
        self.assertEqual(receipt["protocol"]["dataset"]["files"]["gpqa-diamond"]["rows"], 198)
        cells = self.store.query_cells(run.run_id)
        self.assertEqual(sorted(c["cell_id"] for c in cells)[:2],
                         ["gpqa.chat.r0.000", "gpqa.chat.r0.001"])

    def test_gpqa_takes_thinking_policy_and_sampling(self):
        engine = GpqaEngine(thinking=True)
        policy = dict(quality_gate.THINKING_POLICIES["reasoning"],
                      sampling={"temperature": 1.0, "top_p": 0.95})
        run = self._gpqa(engine, thinking_policy=policy)
        self.assertEqual(run.verdict, "valid")
        body = engine.posts[0][1]
        self.assertEqual((body["temperature"], body["top_p"]), (1.0, 0.95))
        self.assertEqual(body["max_tokens"], 16384 + 1024)
        self.assertEqual(self._receipt(run)["protocol"]["temperature"], {"chat": 1.0})

    def test_gpqa_rejects_completion_mode_and_repeats_elsewhere(self):
        with self.assertRaises(ValueError):
            self._gpqa(GpqaEngine(), arm=["completion"])
        with self.assertRaises(ValueError):
            self._gpqa(GpqaEngine(), repeats=0)
        with self.assertRaises(ValueError):
            quality_gate.run(quality_gate.WORKLOAD, FakeEngine(), self.store,
                             _args(str(self.tmp / "out"), scorer="gsm8k", repeats=2))

    def test_failed_request_invalidates_its_cell(self):
        class Broken(FakeEngine):
            def raw_post(self, path, body, timeout=None):
                if "Total cost?" in json.dumps(body):
                    return 500, "boom"
                return super().raw_post(path, body, timeout)
        run = quality_gate.run(quality_gate.WORKLOAD, Broken(), self.store,
                               _args(str(self.tmp / "out"), scorer="gsm8k",
                                     arm=["completion"]))
        self.assertEqual(run.verdict, "invalid")
        self.assertEqual(self._receipt(run)["results"]["completion"]["errors"], 1)

    @unittest.skipUnless(HAS_SANDBOX, "needs sandbox-exec (macOS)")
    def test_humaneval_executes_and_scores(self):
        for correct, passed in ((True, 1), (False, 0)):
            run = quality_gate.run(
                quality_gate.WORKLOAD, FakeEngine(he_correct=correct),
                self.store, _args(str(self.tmp / "out"), scorer="humaneval"))
            self.assertEqual(run.verdict, "valid")
            doc = self._receipt(run)
            self.assertEqual(doc["results"]["completion"]["passed"], passed)
            self.assertEqual(doc["results"]["chat"]["passed"], passed)

    def test_context_window_accepts_full_window_refuses_one_more(self):
        run = quality_gate.run(quality_gate.WORKLOAD, FakeEngine(window=64),
                               self.store,
                               _args(str(self.tmp / "out"),
                                     scorer="context-window"))
        self.assertEqual(run.verdict, "valid")
        doc = self._receipt(run)
        self.assertEqual(doc["protocol"]["max_model_len"], 64)
        self.assertEqual([p["prompt_tokens"] for p in doc["protocol"]["probes"]],
                         [63, 64])

    def test_context_window_that_accepts_too_much_fails(self):
        class Lenient(FakeEngine):
            def raw_post(self, path, body, timeout=None):
                if isinstance(body.get("prompt"), list):
                    return 200, self._completion("x")
                return super().raw_post(path, body, timeout)
        run = quality_gate.run(quality_gate.WORKLOAD, Lenient(window=64),
                               self.store,
                               _args(str(self.tmp / "out"),
                                     scorer="context-window"))
        self.assertEqual(run.verdict, "invalid")

    def test_unknown_mode_rejected(self):
        with self.assertRaises(ValueError):
            quality_gate.run(quality_gate.WORKLOAD, FakeEngine(), self.store,
                             _args(str(self.tmp / "out"), scorer="gsm8k",
                                   arm=["fewshot"]))


class TestEvalData(unittest.TestCase):

    def test_hash_mismatch_fails_closed(self):
        with tempfile.TemporaryDirectory() as rt:
            d = E.eval_dir(rt)
            d.mkdir(parents=True)
            (d / E.FILES["gsm8k-test"]["name"]).write_text("{}\n")
            with self.assertRaisesRegex(E.EvalDataError, "does not match"):
                E.path_for("gsm8k-test", rt)
            with self.assertRaisesRegex(E.EvalDataError, "missing"):
                E.path_for("humaneval", rt)


if __name__ == "__main__":
    unittest.main()


class InklingThinkingPolicyTest(unittest.TestCase):
    def test_inkling_gets_answer_reserve_with_thinking_off(self):
        from benchlib.evals import runner as Q
        from benchlib.evals.gate import thinking_policy_for
        p = thinking_policy_for("inkling-2-mini")
        self.assertEqual(p["class"], "inkling")
        self.assertFalse(p["thinking"])
        self.assertEqual(Q._chat_token_limit(128, p), 2048)
        self.assertIsNone(thinking_policy_for("qwen3.8-27b"))
