"""Per-token distribution metrics against a reference, and their statistics.

Inputs per scored position are two top-K logprob maps from vLLM
``prompt_logprobs`` (token id -> logprob; vLLM always adds the actual next
token, so its logprob is exact even outside the top K) and the actual token id.

``KL(P_ref || Q_cand)`` uses the reference's top-K tokens plus one tail bucket:

    KL_K = sum_{t in S} p_t log(p_t / q_t) + p_rest log(p_rest / q_rest)

with S the reference's returned tokens, ``p_rest = 1 - sum_S p_t`` and
``q_rest = 1 - sum_S q_t``. A token of S missing from the candidate's top K
takes the candidate's smallest returned logprob, an upper bound on its true
value (counted in ``missing``). Grouping the vocabulary into S plus one bucket
makes ``KL_K`` a lower bound on the full-vocabulary KL (log-sum inequality) that
tightens as K grows; both arms of every comparison use the same K. llama.cpp's
``--kl-divergence`` uses the full vocabulary; we report ``top_k`` and the mean
reference mass covered (``p_mass``) with every number.

Statistics copy llama.cpp ``perplexity --kl-divergence``'s report (mean
PPL ratio, ln ratio, KLD mean/max/percentiles, Δp percentiles and RMS, "same top
p") and add sequence-clustered bootstrap CIs (Miller 2024: tokens within one
sequence are not independent, so the resampling unit is the sequence).
"""
from __future__ import annotations

import math
import random
import gzip
import json
from pathlib import Path

CONF_BUCKETS = ((0.0, 0.5), (0.5, 0.9), (0.9, 0.99), (0.99, 1.01))
KLD_PCTS = (99.9, 99, 95, 90, 50, 10, 5, 1, 0.1)
DP_PCTS = (99.9, 99, 95, 90, 75, 50, 25, 10, 5, 1, 0.1)


def _norm(entry) -> dict:
    """vLLM prompt_logprobs entry -> {token_id: logprob}."""
    if not entry:
        return {}
    out = {}
    for k, v in entry.items():
        lp = v["logprob"] if isinstance(v, dict) else v
        out[int(k)] = float(lp)
    return out


def position(ref: dict, cand: dict, token: int, top_k: int) -> dict:
    """Metrics of one position. ``ref``/``cand``: {token_id: logprob}, each
    holding at most ``top_k`` ranked tokens plus the actual token."""
    ref_top = sorted(ref.items(), key=lambda kv: -kv[1])[:top_k]
    cand_top = sorted(cand.items(), key=lambda kv: -kv[1])[:top_k]
    support = dict(ref_top)
    if token in ref:
        support[token] = ref[token]
    floor = min(lp for _, lp in cand_top) if cand_top else -1e9
    kl, p_mass, q_mass, missing = 0.0, 0.0, 0.0, 0
    for t, lp in support.items():
        p = math.exp(lp)
        lq = cand.get(t)
        if lq is None:
            lq, missing = floor, missing + 1
        p_mass += p
        q_mass += math.exp(lq)
        kl += p * (lp - lq)
    p_rest = max(0.0, 1.0 - p_mass)
    q_rest = max(1e-12, 1.0 - q_mass)
    if p_rest > 1e-12:
        kl += p_rest * math.log(p_rest / q_rest)
    ref_tok = ref.get(token)
    cand_tok = cand.get(token)
    return {
        "kl": max(0.0, kl),
        "nll_ref": -ref_tok if ref_tok is not None else None,
        "nll": -cand_tok if cand_tok is not None else None,
        "dp": (math.exp(cand_tok) - math.exp(ref_tok)
               if ref_tok is not None and cand_tok is not None else None),
        "same_top": bool(ref_top and cand_top and ref_top[0][0] == cand_top[0][0]),
        "ref_p1": math.exp(ref_top[0][1]) if ref_top else None,
        "p_mass": p_mass, "missing": missing,
    }


def _pct(sorted_vals: list, q: float) -> float:
    if not sorted_vals:
        return float("nan")
    idx = (len(sorted_vals) - 1) * q / 100.0
    lo, hi = math.floor(idx), math.ceil(idx)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (idx - lo)


def _mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def summarize(seqs: list) -> dict:
    """llama.cpp-style statistics over every scored token of ``seqs``.

    ``seqs``: [{"id", "kind", "rows": [position dicts + "pos"]}]."""
    rows = [r for s in seqs for r in s["rows"]]
    if not rows:
        return {"tokens": 0}
    kl = sorted(r["kl"] for r in rows)
    nll = [r["nll"] for r in rows if r["nll"] is not None and r["nll_ref"] is not None]
    nll_ref = [r["nll_ref"] for r in rows if r["nll"] is not None and r["nll_ref"] is not None]
    dp = sorted(r["dp"] for r in rows if r["dp"] is not None)
    ln_ratio = _mean(nll) - _mean(nll_ref)
    out = {
        "tokens": len(rows), "sequences": len(seqs),
        "ppl": math.exp(_mean(nll)), "ppl_ref": math.exp(_mean(nll_ref)),
        "ln_ppl_ratio": ln_ratio, "ppl_ratio": math.exp(ln_ratio),
        "kld_mean": _mean(kl), "kld_max": kl[-1], "kld_min": kl[0],
        "kld_pct": {str(q): _pct(kl, q) for q in KLD_PCTS},
        "dp_mean": _mean(dp), "dp_rms": math.sqrt(_mean([d * d for d in dp])),
        "dp_max": dp[-1] if dp else None, "dp_min": dp[0] if dp else None,
        "dp_pct": {str(q): _pct(dp, q) for q in DP_PCTS},
        "same_top": _mean([1.0 if r["same_top"] else 0.0 for r in rows]),
        "p_mass_mean": _mean([r["p_mass"] for r in rows]),
        "missing_tokens": sum(r["missing"] for r in rows),
    }
    out["by_confidence"] = {}
    for lo, hi in CONF_BUCKETS:
        rs = [r for r in rows if r["ref_p1"] is not None and lo <= r["ref_p1"] < hi]
        out["by_confidence"][f"{lo:g}-{min(hi, 1):g}"] = {
            "tokens": len(rs), "kld_mean": _mean([r["kl"] for r in rs]),
            "same_top": _mean([1.0 if r["same_top"] else 0.0 for r in rs])}
    return out


def _seq_sums(s: dict) -> tuple:
    rows = [r for r in s["rows"] if r["nll"] is not None and r["nll_ref"] is not None]
    return (len(s["rows"]), sum(r["kl"] for r in s["rows"]),
            sum(1 for r in s["rows"] if r["same_top"]),
            len(rows), sum(r["nll"] for r in rows), sum(r["nll_ref"] for r in rows))


def bootstrap(seqs: list, n: int = 2000, seed: int = 0) -> dict:
    """Sequence-clustered 95% CIs of mean KLD, same-top rate and PPL ratio."""
    sums = [_seq_sums(s) for s in seqs if s["rows"]]
    if not sums:
        return {}

    def stats(sample):
        t = sum(x[0] for x in sample) or 1
        m = sum(x[3] for x in sample) or 1
        return (sum(x[1] for x in sample) / t, sum(x[2] for x in sample) / t,
                math.exp((sum(x[4] for x in sample) - sum(x[5] for x in sample)) / m))
    rng = random.Random(seed)
    draws = [stats([rng.choice(sums) for _ in sums]) for _ in range(n)]
    out = {}
    for j, name in enumerate(("kld_mean", "same_top", "ppl_ratio")):
        vals = sorted(d[j] for d in draws)
        out[name] = [vals[int(0.025 * n)], vals[int(0.975 * n) - 1]]
    return out


def paired_ratio(a: list, b: list, n: int = 2000, seed: int = 0) -> dict:
    """Arm B against arm A on the same sequences: ratio of mean KLD and the
    difference in same-top rate and ln PPL, with paired cluster-bootstrap CIs."""
    A = {s["id"]: _seq_sums(s) for s in a if s["rows"]}
    B = {s["id"]: _seq_sums(s) for s in b if s["rows"]}
    keys = sorted(set(A) & set(B))
    if not keys:
        return {}

    def stats(ks):
        ta = sum(A[k][0] for k in ks) or 1
        tb = sum(B[k][0] for k in ks) or 1
        ma = sum(A[k][3] for k in ks) or 1
        mb = sum(B[k][3] for k in ks) or 1
        kla, klb = sum(A[k][1] for k in ks) / ta, sum(B[k][1] for k in ks) / tb
        return (klb / kla if kla else float("nan"),
                sum(B[k][2] for k in ks) / tb - sum(A[k][2] for k in ks) / ta,
                (sum(B[k][4] for k in ks) / mb) - (sum(A[k][4] for k in ks) / ma))
    point = stats(keys)
    rng = random.Random(seed)
    draws = [stats([rng.choice(keys) for _ in keys]) for _ in range(n)]
    out = {"sequences": len(keys)}
    for j, name in enumerate(("kld_ratio", "same_top_diff", "ln_nll_diff")):
        vals = sorted(d[j] for d in draws)
        out[name] = {"point": point[j],
                     "ci95": [vals[int(0.025 * n)], vals[int(0.975 * n) - 1]]}
    return out


def by_group(seqs: list, key) -> dict:
    groups = {}
    for s in seqs:
        groups.setdefault(key(s), []).append(s)
    return {g: summarize(v) for g, v in sorted(groups.items())}


def by_position(seqs: list, edges=(0, 256, 1024, 4096, 1 << 30)) -> dict:
    out = {}
    for lo, hi in zip(edges, edges[1:]):
        rows = [r for s in seqs for r in s["rows"] if lo <= r["pos"] < hi]
        if rows:
            out[f"{lo}-{hi if hi < 1 << 30 else 'end'}"] = {
                "tokens": len(rows), "kld_mean": _mean([r["kl"] for r in rows]),
                "same_top": _mean([1.0 if r["same_top"] else 0.0 for r in rows])}
    return out


# ---------------------------------------------------------------------------
# trajectory continuations: two runs prompt by prompt
# ---------------------------------------------------------------------------

def load_trajectories(run_dir) -> dict:
    """{prompt id: row} from a run's ``trajectory.jsonl.gz`` (rows with an
    error or no ids are kept, marked by ``ids is None``)."""
    path = Path(run_dir) / "trajectory.jsonl.gz"
    if not path.is_file():
        raise FileNotFoundError(f"{path}: run has no stored trajectory continuations "
                                "(recorded by an older trajectory arm, or not a trajectory run)")
    out = {}
    with gzip.open(path, "rt", encoding="utf-8") as fp:
        for line in fp:
            if line.strip():
                row = json.loads(line)
                out[row["id"]] = row
    return out


def compare_trajectories(a: dict, b: dict) -> dict:
    """Identical-continuation rate and mean common prefix of two runs over the
    prompts both answered (token ids; text is compared as a cross-check)."""
    common = sorted(k for k in set(a) & set(b)
                    if a[k].get("ids") is not None and b[k].get("ids") is not None)
    rows, by_kind = [], {}
    for k in common:
        x, y = a[k]["ids"], b[k]["ids"]
        prefix = 0
        for s, t in zip(x, y):
            if s != t:
                break
            prefix += 1
        same = x == y
        rows.append({"id": k, "identical": same, "common_prefix": prefix,
                     "len_a": len(x), "len_b": len(y)})
        g = by_kind.setdefault(a[k].get("kind") or "?", [0, 0, 0])
        g[0] += 1
        g[1] += same
        g[2] += prefix
    n = len(rows)
    text_mismatch = sum(1 for k in common if (a[k]["ids"] == b[k]["ids"])
                        and a[k].get("text") != b[k].get("text"))
    return {
        "prompts_compared": n,
        "only_in_a": sorted(set(a) - set(b)), "only_in_b": sorted(set(b) - set(a)),
        "errored_or_empty": sorted(k for k in set(a) & set(b) if k not in common),
        "identical_rate": sum(r["identical"] for r in rows) / n if n else None,
        "identical": sum(r["identical"] for r in rows),
        "mean_common_prefix": sum(r["common_prefix"] for r in rows) / n if n else None,
        "identical_ids_different_text": text_mismatch,
        "by_kind": {k: {"prompts": v[0], "identical_rate": v[1] / v[0],
                        "mean_common_prefix": v[2] / v[0]} for k, v in sorted(by_kind.items())},
        "first_divergent": [r for r in rows if not r["identical"]][:20],
    }
