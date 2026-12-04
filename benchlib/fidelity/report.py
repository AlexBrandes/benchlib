"""The Fidelity Report: one document per release, from recorded runs only.

Input is a spec (JSON) naming run ids; nothing is measured here::

    {"title": "...", "pack": "<pack dir>",
     "reference_label": "GLM-5.3-Flash original FP8 (vLLM, 8x H100)",
     "floor": {"logprobs": "<run>", "trajectory": "<run>"},
     "arms": {"production": {"logprobs": "<run>", "trajectory": "<run>"},
              "Q4N-X E4": {...}},
     "pairs": [["production", "Q4N-X E4"]],
     "tasks": [{"scorer": "gsm8k", "reference": "<run>",
                "reference_repeat": "<run>",
                "arms": {"production": "<run>", "Q4N-X E4": "<run>"}}],
     "notes": ["..."]}

Sections: (1) distance to the original, (2) behavioral stability,
(3) task recovery, (4) attribution between arms, (5) provenance. Every number
carries its noise floor or CI; there are no pass/fail thresholds.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

from benchlib.fidelity import metrics as M
from benchlib.fidelity import pack as P
from benchlib.fidelity import tasks as T


def _receipt(store, run_id):
    rows = store.query("SELECT receipt_path, verdict FROM runs WHERE run_id = ?", (run_id,))
    if not rows or not rows[0]["receipt_path"]:
        raise ValueError(f"run {run_id}: no receipt")
    path = Path(rows[0]["receipt_path"])
    return json.loads(path.read_text()), path.parent, rows[0]["verdict"]


def _rows(run_dir: Path) -> list:
    with gzip.open(run_dir / "fidelity_rows.jsonl.gz", "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def _f(x, nd=4):
    if x is None:
        return "–"
    if isinstance(x, float):
        return f"{x:.{nd}g}" if abs(x) < 1e-3 and x != 0 else f"{x:.{nd}f}"
    return str(x)


def _ci(ci, nd=4):
    return f"[{_f(ci[0], nd)}, {_f(ci[1], nd)}]" if ci else ""


def build(store, spec: dict) -> dict:
    pack = P.Pack(spec["pack"])
    out = {"title": spec.get("title"), "pack": pack.identity(),
           "reference_label": spec.get("reference_label"), "notes": spec.get("notes", []),
           "distribution": {}, "trajectory": {}, "pairs": [], "tasks": [], "runs": {}}
    arms = dict(spec.get("arms") or {})
    if spec.get("floor"):
        arms = {"floor (reference vs itself)": spec["floor"], **arms}
    for label, runs in arms.items():
        if runs.get("logprobs"):
            rec, _, verdict = _receipt(store, runs["logprobs"])
            out["distribution"][label] = rec["results"]["logprobs"]
            out["runs"][runs["logprobs"]] = verdict
        if runs.get("trajectory"):
            rec, _, verdict = _receipt(store, runs["trajectory"])
            out["trajectory"][label] = rec["results"]["trajectory"]
            out["runs"][runs["trajectory"]] = verdict
    for a, b in spec.get("pairs") or []:
        _, da, _ = _receipt(store, spec["arms"][a]["logprobs"])
        _, db, _ = _receipt(store, spec["arms"][b]["logprobs"])
        out["pairs"].append({"a": a, "b": b, **M.paired_ratio(_rows(da), _rows(db))})
    for t in spec.get("tasks") or []:
        entry = {"scorer": t["scorer"], "arms": {}}
        floor = (t["reference"], t["reference_repeat"]) if t.get("reference_repeat") else None
        for label, run in (t.get("arms") or {}).items():
            entry["arms"][label] = T.compare(store, t["reference"], run, floor)
        out["tasks"].append(entry)
    return out


def markdown(rep: dict) -> str:
    L = [f"# {rep.get('title') or 'Fidelity report'}", ""]
    pk = rep["pack"]
    L += [f"Reference: **{rep.get('reference_label')}**. Pack `{pk['pack_id']}` "
          f"({pk['protocol']}), model {json.dumps(pk.get('model'))}.", ""]
    if rep["distribution"]:
        L += ["## 1. Distance to the original (teacher-forced, serving path)", "",
              "| Arm | Slice | Tokens | Mean KLD [95% CI] | KLD p99 | KLD p99.9 | "
              "Same top token [95% CI] | PPL ratio [95% CI] | RMS Δp |",
              "|---|---|---:|---|---:|---:|---|---|---:|"]
        for label, d in rep["distribution"].items():
            for sl in ("chat", "wikitext", "wikitext-long"):
                s = d.get(sl)
                if not s or not s.get("tokens"):
                    continue
                ci = s.get("ci95", {})
                L.append(f"| {label} | {sl} | {s['tokens']} | {_f(s['kld_mean'])} "
                         f"{_ci(ci.get('kld_mean'))} | {_f(s['kld_pct']['99'])} | "
                         f"{_f(s['kld_pct']['99.9'])} | {_f(100 * s['same_top'], 3)}% "
                         f"{_ci([100 * x for x in ci['same_top']], 3) if ci.get('same_top') else ''} | "
                         f"{_f(s['ppl_ratio'])} {_ci(ci.get('ppl_ratio'))} | "
                         f"{_f(s['dp_rms'])} |")
        top_k = next(iter(rep["distribution"].values())).get("top_k")
        L += ["", f"KLD uses the reference's top-{top_k} tokens plus one tail bucket "
              "(a lower bound on full-vocabulary KLD; same K for every arm).", ""]
        L += ["### By content kind (mean KLD / same top token)", "",
              "| Kind | " + " | ".join(rep["distribution"]) + " |",
              "|---|" + "---|" * len(rep["distribution"])]
        kinds = sorted({k for d in rep["distribution"].values() for k in d.get("by_kind", {})})
        for k in kinds:
            cells = []
            for d in rep["distribution"].values():
                v = d.get("by_kind", {}).get(k)
                cells.append(f"{_f(v['kld_mean'])} / {_f(100 * v['same_top'], 3)}%" if v else "–")
            L.append(f"| {k} | " + " | ".join(cells) + " |")
        L.append("")
        pos = {lab: d.get("by_position_long") for lab, d in rep["distribution"].items()
               if d.get("by_position_long")}
        if pos:
            buckets = sorted({b for v in pos.values() for b in v},
                             key=lambda b: int(b.split("-")[0]))
            L += ["### Drift with position (Wikitext long chunks, mean KLD)", "",
                  "| Positions | " + " | ".join(pos) + " |", "|---|" + "---|" * len(pos)]
            for b in buckets:
                L.append(f"| {b} | " + " | ".join(_f(v.get(b, {}).get("kld_mean"))
                                                  for v in pos.values()) + " |")
            L.append("")
    if rep["trajectory"]:
        L += ["## 2. Behavioral stability", "",
              "32-token greedy continuations of every held-out prompt compared with the "
              "reference's (Unsloth's check).", "",
              "| Arm | Prompts | Exact 32-token match | Mean common prefix |",
              "|---|---:|---:|---:|"]
        for label, t in rep["trajectory"].items():
            L.append(f"| {label} | {t['prompts']} | {_f(100 * (t['exact_rate'] or 0), 3)}% | "
                     f"{_f(t['mean_common_prefix'], 3)} |")
        L.append("")
    if rep["tasks"]:
        L += ["## 3. Task recovery (paired with the reference, item by item)", "",
              "| Task | Mode | Arm | Items | Reference | Arm score | Recovery | Δ [95% CI] | "
              "Flips lost/gained (rate) | Floor flip rate | McNemar p |",
              "|---|---|---|---:|---:|---:|---:|---|---|---:|---:|"]
        for t in rep["tasks"]:
            for label, c in t["arms"].items():
                for mode, m in c["modes"].items():
                    fl = (c.get("floor") or {}).get("modes", {}).get(mode)
                    L.append(
                        f"| {t['scorer']} | {mode} | {label} | {m['items']} | "
                        f"{_f(100 * m['reference'], 3)}% | {_f(100 * m['candidate'], 3)}% | "
                        f"{_f(100 * m['recovery'], 4) + '%' if m['recovery'] else '–'} | "
                        f"{_f(100 * m['diff'], 3)} pp {_ci([100 * x for x in m['diff_ci95']], 3)} | "
                        f"{m['flips']['ref_only']}/{m['flips']['cand_only']} "
                        f"({_f(100 * m['flips']['rate'], 3)}%) | "
                        f"{_f(100 * fl['flip_rate'], 3) + '%' if fl else '–'} | "
                        f"{_f(m['flips']['mcnemar_p'], 3)} |")
        L.append("")
    if rep["pairs"]:
        L += ["## 4. Attribution between arms (same sequences, paired)", "",
              "| A → B | KLD ratio B/A [95% CI] | Same-top difference [95% CI] |",
              "|---|---|---|"]
        for p in rep["pairs"]:
            if not p.get("kld_ratio"):
                continue
            L.append(f"| {p['a']} → {p['b']} | {_f(p['kld_ratio']['point'])} "
                     f"{_ci(p['kld_ratio']['ci95'])} | "
                     f"{_f(100 * p['same_top_diff']['point'], 3)} pp "
                     f"{_ci([100 * x for x in p['same_top_diff']['ci95']], 3)} |")
        L.append("")
    L += ["## 5. Provenance", "", f"Pack files: `{json.dumps(pk.get('files'))}`", "",
          "Runs (verdict): " + ", ".join(f"`{r}` ({v})" for r, v in rep["runs"].items()), ""]
    for n in rep.get("notes") or []:
        L.append(f"- {n}")
    return "\n".join(L) + "\n"
