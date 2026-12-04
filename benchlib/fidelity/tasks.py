"""Paired task comparison: reference vs candidate on the same items.

For two quality-gate runs of one scorer (any of them: gsm8k, humaneval,
humaneval-plus, ifeval, mmlu, ruler, gpqa), cells pair by mode and item
(``<scorer>.<mode>.<item>`` without the scorer, so a ``humaneval-plus`` run
pairs with a stored ``humaneval`` run re-scored by ``evals_humanevalplus
rescore``, whose JSON may stand in for a run id). Per mode we report what the external protocols
ask for:

* both accuracies and **recovery** = candidate / reference (Kurtic et al.);
* the paired difference with a 95% bootstrap CI over items, and McNemar's exact
  two-sided p on the discordant pairs (Miller 2024: paired, not two-sample);
* **flips** (Dutta et al. 2024): items whose right/wrong status changed, as
  ``ref_only`` (lost) and ``cand_only`` (gained) and a rate;
* the **floor**: the same statistics for a pair of runs that differ only by
  run-to-run nondeterminism (the reference twice), so a candidate's flips read
  against what re-running the reference already does.

Fractional scores (RULER's part-match) use the cell's ``score`` instead of
``ok`` for the accuracy and CI; flips use ``ok``. MMLU cells that carry the
four letter logprobs also get the mean KL between the two arms' answer
distributions over A-D.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

LETTER_KEYS = ("letter_logprobs", "logprobs")


def _key(cell_id: str) -> str:
    """``<scorer>.<mode>.<item>`` -> ``<mode>.<item>``: a live ``humaneval-plus``
    run pairs with a ``humaneval`` run re-scored under HumanEval+."""
    return cell_id.split(".", 1)[1]


def _cells(store, run_id: str) -> dict:
    """A run's cells keyed by ``<mode>.<item>``. ``run_id`` may also be the JSON
    written by ``evals_humanevalplus rescore`` (stored replies re-scored)."""
    out = {}
    path = Path(run_id)
    if run_id.endswith(".json") and path.exists():
        doc = json.loads(path.read_text())
        for cid, t in doc["tasks"].items():
            out[_key(cid)] = {"valid": t.get("reply_source") != "missing",
                              "arm": t["mode"], "scorer": t}
        return out
    for c in store.query_cells(run_id):
        cj = c.get("cell_json")
        cj = json.loads(cj) if isinstance(cj, str) else (cj or {})
        out[_key(c["cell_id"])] = {"valid": c["verdict"] == "valid", "arm": c["arm"],
                                   "scorer": cj.get("scorer") or {}}
    return out


def _binom_two_sided(k: int, n: int) -> float:
    if n == 0:
        return 1.0
    k = min(k, n - k)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def _letters(s: dict):
    for key in LETTER_KEYS:
        v = s.get(key)
        if isinstance(v, dict) and len(v) == 4:
            return [v.get(k) for k in "ABCD"]
        if isinstance(v, list) and len(v) == 4:
            return v
    return None


def _letter_kl(a, b) -> float | None:
    if a is None or b is None or any(x is None for x in a + b):
        return None
    def softmax(v):
        m = max(v)
        e = [math.exp(x - m) for x in v]
        z = sum(e)
        return [x / z for x in e]
    p, q = softmax(a), softmax(b)
    return sum(pi * math.log(pi / qi) for pi, qi in zip(p, q) if pi > 0)


def pair(store, ref_run: str, cand_run: str, *, n_boot: int = 2000, seed: int = 0) -> dict:
    A, B = _cells(store, ref_run), _cells(store, cand_run)
    modes = {}
    for cid in sorted(set(A) & set(B)):
        a, b = A[cid], B[cid]
        if not (a["valid"] and b["valid"]):
            continue
        modes.setdefault(a["arm"], []).append((cid, a["scorer"], b["scorer"]))
    out = {"reference_run": ref_run, "candidate_run": cand_run,
           "unpaired": len(set(A) ^ set(B)), "modes": {}}
    for mode, items in sorted(modes.items()):
        n = len(items)
        fractional = any("score" in sa and not isinstance(sa.get("score"), bool)
                         for _, sa, _ in items)
        def val(s):
            return float(s["score"]) if fractional and "score" in s else float(bool(s.get("ok")))
        va = [val(sa) for _, sa, _ in items]
        vb = [val(sb) for _, _, sb in items]
        ref_only = [cid for cid, sa, sb in items if sa.get("ok") and not sb.get("ok")]
        cand_only = [cid for cid, sa, sb in items if sb.get("ok") and not sa.get("ok")]
        acc_a, acc_b = sum(va) / n, sum(vb) / n
        rng = random.Random(seed)
        diffs = sorted(sum(vb[i] - va[i] for i in idx) / n
                       for idx in ([rng.randrange(n) for _ in range(n)]
                                   for _ in range(n_boot)))
        m = {"items": n, "reference": acc_a, "candidate": acc_b,
             "recovery": acc_b / acc_a if acc_a else None,
             "diff": acc_b - acc_a,
             "diff_ci95": [diffs[int(0.025 * n_boot)], diffs[int(0.975 * n_boot) - 1]],
             "flips": {"ref_only": len(ref_only), "cand_only": len(cand_only),
                       "rate": (len(ref_only) + len(cand_only)) / n,
                       "mcnemar_p": _binom_two_sided(len(cand_only),
                                                     len(ref_only) + len(cand_only)),
                       "ref_only_items": ref_only[:50], "cand_only_items": cand_only[:50]},
             "fractional": fractional}
        kls = [k for k in (_letter_kl(_letters(sa), _letters(sb)) for _, sa, sb in items)
               if k is not None]
        if kls:
            m["answer_kl_mean"] = sum(kls) / len(kls)
            m["answer_kl_items"] = len(kls)
        out["modes"][mode] = m
    return out


def compare(store, ref_run: str, cand_run: str, floor: tuple | None = None) -> dict:
    res = pair(store, ref_run, cand_run)
    if floor:
        fl = pair(store, floor[0], floor[1])
        res["floor"] = {"runs": list(floor), "modes": {
            k: {"flip_rate": v["flips"]["rate"], "ref_only": v["flips"]["ref_only"],
                "cand_only": v["flips"]["cand_only"], "items": v["items"],
                "diff": v["diff"], "diff_ci95": v["diff_ci95"]}
            for k, v in fl["modes"].items()}}
    return res
