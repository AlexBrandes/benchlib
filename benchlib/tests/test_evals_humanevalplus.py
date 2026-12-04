"""benchlib.evals.humanevalplus: HumanEval+ (EvalPlus) scorer."""
from __future__ import annotations

import gzip
import importlib.util
import json
import math
import os
import shutil
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from benchlib.core import store as store_mod
from benchlib.corpus import evals as E
from benchlib.evals import humanevalplus as H
from benchlib.evals import runner as Q
from benchlib.evals import gate as quality_gate

HAS_SANDBOX = shutil.which("sandbox-exec") is not None

ADD = {"task_id": "HumanEval/0", "entry_point": "add",
       "prompt": "from typing import List\n\n\ndef add(a: int, b: int) -> int:\n"
                 '    """Sum."""\n',
       "canonical_solution": "    return a + b\n",
       "test": "def check(candidate):\n    assert candidate(2, 3) == 5\n",
       "contract": "", "atol": 0,
       "base_input": [[2, 3], [0, 0]],
       "plus_input": [[10 ** 5, 7], [-1, 1], [3, 4]]}
THIRD = {"task_id": "HumanEval/1", "entry_point": "third",
         "prompt": "def third(x: float) -> float:\n    \"\"\"x / 3.\"\"\"\n",
         "canonical_solution": "    return x / 3\n",
         "test": "def check(candidate):\n    pass\n", "contract": "", "atol": 0,
         "base_input": [[1.0]], "plus_input": [[2.0], [1e6]]}
PAIR = {"task_id": "HumanEval/2", "entry_point": "pair",
        "prompt": "def pair(a, b):\n    \"\"\"(a, b) as a tuple.\"\"\"\n",
        "canonical_solution": "    return (a, b)\n",
        "test": "def check(candidate):\n    pass\n", "contract": "", "atol": 0,
        "base_input": [[1, 2]], "plus_input": [[3, 4]]}
FIND_ZERO = {"task_id": "HumanEval/32", "entry_point": "find_zero",
             "prompt": "import math\n\n\ndef poly(xs, x):\n"
                       "    return sum([c * math.pow(x, i) for i, c in enumerate(xs)])\n\n\n"
                       "def find_zero(xs: list):\n    \"\"\"A zero of poly.\"\"\"\n",
             "canonical_solution": "    return -xs[0] / xs[1]\n",
             "test": "def check(candidate):\n    pass\n", "contract": "",
             "atol": 0.0001, "base_input": [[[-10, -2]]], "plus_input": [[[4, 2]]]}
PROBLEMS = [ADD, THIRD, PAIR, FIND_ZERO]


def _runner():
    spec = importlib.util.spec_from_file_location("hep_runner", H.RUNNER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestRunnerPorts(unittest.TestCase):
    """The vendored runner's pure parts (imported, not sandboxed)."""

    @classmethod
    def setUpClass(cls):
        cls.R = _runner()

    def test_typed_json_round_trips_exact_types(self):
        R = self.R
        values = [(1, 2.0), [1, (2,)], {3: "a", "b": (1,)}, {1, 2}, frozenset("ab"),
                  1 + 2j, b"\x00x", 10 ** 2000, -(10 ** 5000), True, None,
                  float("inf"), [], ()]
        for v in values:
            back = R.decode(json.loads(json.dumps(R.encode(v))))
            self.assertEqual(back, v)
            self.assertIs(type(back), type(v))
        nan = R.decode(json.loads(json.dumps(R.encode(float("nan")))))
        self.assertTrue(math.isnan(nan))
        with self.assertRaises(TypeError):
            R.encode(object())

    def test_set_encoding_is_canonical(self):
        R = self.R
        self.assertEqual(R.encode({"b", "a", "c"}), R.encode({"c", "a", "b"}))

    def test_allclose_matches_numpy_semantics(self):
        ac = self.R.allclose
        self.assertTrue(ac(1.0, 1.0 + 1e-9, rtol=1e-7, atol=1e-6))
        self.assertFalse(ac(1.0, 1.1, rtol=1e-7, atol=1e-6))
        self.assertTrue(ac([1.0, 2.0], [1.0, 2.0 + 1e-8], rtol=1e-7, atol=1e-6))
        self.assertTrue(ac(float("inf"), float("inf")))
        self.assertFalse(ac(float("inf"), float("-inf")))
        self.assertFalse(ac(float("nan"), float("nan")))
        self.assertTrue(ac([[1.0, 1.0]], [1.0]))        # broadcasting
        self.assertTrue(ac(True, 1.0))
        self.assertTrue(ac([], []))
        with self.assertRaises(ValueError):
            ac([1.0, [2.0]], [1.0, [2.0]])                 # ragged
        with self.assertRaises(ValueError):
            ac([1.0, 2.0, 3.0], [1.0, 2.0])               # not broadcastable
        with self.assertRaises(TypeError):
            ac(["a"], ["a"])

    def test_is_floats(self):
        f = self.R.is_floats
        self.assertTrue(f(1.0) and f([1.0, 2.0]) and f((1.0,)))
        self.assertFalse(f([]) or f([1.0, 2]) or f(1) or f("1.0"))


class TestSolution(unittest.TestCase):

    def test_solution_is_humaneval_program_without_tests(self):
        for mode, reply in (("completion", "    return a + b\n"),
                            ("chat", "```python\ndef add(a, b):\n    return a + b\n```")):
            code = H.solution_code(ADD, reply, mode)
            self.assertEqual(code + "\n" + ADD["test"] + "\ncheck(add)\n",
                             Q.humaneval_program(ADD, reply, mode))
            self.assertNotIn("check(", code)
        self.assertEqual(H.solution_code(ADD, "    return a + b\nprint(1)\n",
                                         "completion"),
                         ADD["prompt"] + "    return a + b")

    def test_cell_ids(self):
        self.assertEqual(H.cell_id("HumanEval/7", "chat"), "humaneval-plus.chat.007")
        self.assertEqual(H.cell_id("HumanEval/163", "completion"),
                         "humaneval-plus.completion.163")

    def test_bodies_are_the_humaneval_scorers(self):
        for mode in H.MODES:
            self.assertEqual(Q._humaneval_body("m", ADD, mode)[1]["max_tokens"],
                             Q.HUMANEVAL_MAX_TOKENS[mode])

    def test_split_verdict_fail_index(self):
        v = H._split_verdict
        self.assertEqual(v("pass", [True, True], 2)["fail_index"], None)
        self.assertEqual(v("fail", [True, False], 3)["fail_index"], 1)
        self.assertEqual(v("timeout", [True], 3)["fail_index"], 1)
        self.assertEqual(v("fail", [], 3)["fail_index"], None)    # did not load


@unittest.skipUnless(HAS_SANDBOX, "needs sandbox-exec (macOS)")
class TestEvaluator(unittest.TestCase):
    """Ground truth and untrusted_check in the sandbox."""

    @classmethod
    def setUpClass(cls):
        cls.gt = H.compute_groundtruth(PROBLEMS)

    def _check(self, problem, body, split="plus", **kw):
        gt = self.gt[problem["task_id"]]
        return H.untrusted_check(problem["prompt"] + body, problem[f"{split}_input"],
                                 problem["entry_point"], gt[split], problem["atol"],
                                 gt[f"{split}_time"], **kw)

    def test_ground_truth_keeps_types(self):
        self.assertEqual(self.gt["HumanEval/0"]["plus"], [100007, 0, 7])
        self.assertEqual(self.gt["HumanEval/2"]["base"], [{"__t": "tuple", "v": [1, 2]}])
        self.assertEqual(len(self.gt["HumanEval/1"]["plus_time"]), 2)

    def test_canonical_solutions_pass(self):
        for p in PROBLEMS:
            r = H.check_solution(p, p["prompt"] + p["canonical_solution"],
                                 self.gt[p["task_id"]])
            self.assertEqual((r["base"]["status"], r["plus"]["status"]),
                             ("pass", "pass"), p["task_id"])

    def test_wrong_answer_fails_at_first_bad_input(self):
        stat, details = self._check(ADD, "    return a + b if a < 10 else 0\n")
        self.assertEqual((stat, details), ("fail", [False]))
        stat, details = self._check(ADD, "    return a + b if a > -1 else 9\n")
        self.assertEqual((stat, details), ("fail", [True, False]))

    def test_float_tolerance_and_exact_types(self):
        self.assertEqual(self._check(THIRD, "    return x / 3 + 1e-9\n")[0], "pass")
        self.assertEqual(self._check(THIRD, "    return x / 3 + 1e-3\n")[0], "fail")
        # float output where an int is expected: == holds, so it passes
        self.assertEqual(self._check(ADD, "    return float(a + b)\n")[0], "pass")
        # list where the canonical returns a tuple: != and not float -> fail
        self.assertEqual(self._check(PAIR, "    return [a, b]\n")[0], "fail")

    def test_find_zero_special_oracle(self):
        # any root within atol passes, the canonical's exact value is not needed
        self.assertEqual(self._check(FIND_ZERO, "    return -xs[0] / xs[1] + 1e-6\n")[0],
                         "pass")
        self.assertEqual(self._check(FIND_ZERO, "    return 0.0\n")[0], "fail")

    def test_syntax_error_and_missing_entry_point_fail(self):
        self.assertEqual(self._check(ADD, "    return (\n"), ("fail", []))
        stat, details = H.untrusted_check(
            "def other():\n    pass\n", ADD["plus_input"], "add",
            self.gt["HumanEval/0"]["plus"], 0, self.gt["HumanEval/0"]["plus_time"])
        self.assertEqual((stat, details), ("fail", []))

    def test_per_input_time_limit_fails_the_input(self):
        stat, details = self._check(
            ADD, "    while a > 5:\n        pass\n    return a + b\n",
            min_time_limit=0.3)
        self.assertEqual((stat, details), ("fail", [False]))

    def test_child_exit_without_verdict_is_timeout(self):
        stat, _details = self._check(ADD, "    import os; os._exit(0)\n")
        self.assertEqual(stat, "timeout")

    def test_reliability_guard_applies(self):
        stat, _ = self._check(ADD, "    import os; os.getcwd()\n    return a + b\n")
        self.assertEqual(stat, "fail")
        stat, _ = self._check(ADD, "    print('noise'); return a + b\n")
        self.assertEqual(stat, "pass")


class FakeEngine:
    """raw_post stand-in: right answers for ``add``, wrong ``third``."""

    name = "fake-engine"
    host_id = "test"
    model = "fake-model"

    def __init__(self):
        self.posts = []
        self._lock = threading.Lock()

    def raw_post(self, path, body, timeout=None):
        with self._lock:
            self.posts.append((path, body))
        text = body.get("prompt") or body["messages"][0]["content"]
        if "def add" in text:
            code = "    return a + b\n"
        elif "def third" in text:
            code = "    return x / 3 if x < 9 else 1.0\n"     # plus input fails
        elif "def pair" in text:
            code = "    return [a, b]\n"                      # wrong type
        else:
            code = "    return -xs[0] / xs[1]\n"
        if path == "/v1/completions":
            return 200, {"choices": [{"text": code, "finish_reason": "stop"}],
                         "usage": {"completion_tokens": 5, "prompt_tokens": 50}}
        name = text.split("def ")[-1].split("(")[0] if "def " in text else "x"
        sig = {"add": "add(a, b)", "third": "third(x)", "pair": "pair(a, b)",
               "find_zero": "find_zero(xs)"}.get(name, "x()")
        reply = f"```python\nimport math\n\n\ndef poly(xs, x):\n" \
                f"    return sum([c * math.pow(x, i) for i, c in enumerate(xs)])\n\n\n" \
                f"def {sig}:\n{code}```"
        return 200, {"choices": [{"message": {"content": reply},
                                  "finish_reason": "stop"}],
                     "usage": {"completion_tokens": 5, "prompt_tokens": 50}}

    def contention_receipt(self):
        return {"peer_processes": 0, "quiet": True}


def _args(out, **kw):
    base = dict(out_dir=out, purpose="quality", model="fake-model", arm=None,
                concurrency=["2"], dry_run=False, scorer="humaneval-plus")
    base.update(kw)
    return SimpleNamespace(**base)


@unittest.skipUnless(HAS_SANDBOX, "needs sandbox-exec (macOS)")
class TestRuns(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.store = store_mod.open_store(self.tmp / "bench.sqlite")
        for patcher in (mock.patch.object(E, "load_jsonl",
                                          side_effect=lambda key, rt=None: PROBLEMS),
                        mock.patch.dict(os.environ,
                                        {"BENCHLIB_RUNTIME": str(self.tmp / "rt")})):
            patcher.start()
            self.addCleanup(patcher.stop)

    def _receipt(self, run):
        return json.loads((self.tmp / "out" / run.run_id / "receipt.json")
                          .read_text(encoding="utf-8"))

    def test_run_scores_base_and_plus_per_mode(self):
        engine = FakeEngine()
        run = quality_gate.run(quality_gate.WORKLOAD, engine, self.store,
                               _args(str(self.tmp / "out")))
        self.assertEqual(run.verdict, "valid")
        doc = self._receipt(run)
        for mode in ("completion", "chat"):
            r = doc["results"][mode]
            self.assertEqual((r["base"]["passed"], r["plus"]["passed"], r["passed"]),
                             (3, 2, 2), mode)
            self.assertEqual(r["pass@1"], {"base": 0.75, "plus": 0.5})
        proto = doc["protocol"]
        self.assertEqual(proto["evaluator"]["min_time_limit"], 4.0)
        self.assertEqual(proto["dataset"]["files"]["humanevalplus"]["sha256"],
                         E.FILES["humanevalplus"]["sha256"])
        self.assertTrue(proto["deviations"])
        cells = {c["cell_id"]: c for c in self.store.query_cells(run.run_id)}
        self.assertEqual(sorted(cells)[0], "humaneval-plus.chat.000")
        third = self.store.query_samples(
            run.run_id, "humaneval-plus.completion.001")[0]["correctness_json"]
        self.assertEqual((third["base_ok"], third["plus_ok"], third["plus_fail_index"]),
                         (True, False, 1))
        self.assertTrue((self.tmp / "rt" / "corpus" / "evals").is_dir())

    def test_limit_and_contexts_options(self):
        run = quality_gate.run(quality_gate.WORKLOAD, FakeEngine(), self.store,
                               _args(str(self.tmp / "out"), limit=1,
                                     arm=["completion"]))
        doc = self._receipt(run)
        self.assertEqual(doc["results"]["completion"]["total"], 1)
        self.assertEqual(doc["protocol"]["limit"], 1)
        with self.assertRaises(ValueError):
            quality_gate.run(quality_gate.WORKLOAD, FakeEngine(), self.store,
                             _args(str(self.tmp / "out"), contexts=[4096]))

    def test_rescore_stored_humaneval_run(self):
        run_dir = self.tmp / "runs" / "quality-gate.X"
        run_dir.mkdir(parents=True)
        (run_dir / "receipt.json").write_text(json.dumps({
            "run_id": "quality-gate.X", "scorer": "humaneval",
            "results": {"completion": {"passed": 2, "total": 4}}}))
        replies = {"humaneval.completion.000": "    return a + b\n",
                   "humaneval.completion.001": "    return x / 3 if x < 9 else 1.0\n",
                   "humaneval.completion.002": "    return (a, b)\n",
                   "humaneval.completion.032": "    return 0.0\n"}
        with gzip.open(run_dir / Q.OUTPUTS_FILE, "wt", encoding="utf-8") as f:
            for cid, text in replies.items():
                f.write(json.dumps({"cell_id": cid, "content": text,
                                    "reasoning": "", "finish_reason": "stop"}) + "\n")
        report = H.rescore(run_dir, db_path=self.tmp / "absent.sqlite")
        m = report["modes"]["completion"]
        self.assertEqual((m["total"], m["base_passed"], m["plus_passed"]), (4, 3, 2))
        self.assertEqual(m["recorded_humaneval_passed"], 2)
        self.assertEqual(m["plus_only_failures"], ["HumanEval/1"])
        self.assertEqual(report["tasks"]["humaneval.completion.032"]["result"],
                         "base:fail@0 plus:fail@0")
        (run_dir / "receipt.json").write_text(json.dumps({"scorer": "gsm8k"}))
        with self.assertRaises(ValueError):
            H.rescore(run_dir, db_path=self.tmp / "absent.sqlite")


if __name__ == "__main__":
    unittest.main()
