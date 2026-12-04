"""CLI: ``python3.11 -m benchlib.fidelity <command>``.

    init --pack-id ID --hf-repo REPO --revision SHA [--dtype fp8] [--dir DIR]
         [--calibration FILE ...]           create a pack with the frozen prompt set
    add-sequences --pack DIR --run RUN_ID   freeze a reference ``generate`` run
    add-reference --pack DIR --run RUN_ID   freeze a reference ``logprobs`` run
    add-floor --pack DIR --run RUN_ID --label L
                                            record a reference-vs-itself run as a floor
    compare-tasks --ref RUN --cand RUN [--floor RUN,RUN]
    compare-dist --a RUN --b RUN            paired KLD ratio of two arms on one pack
    compare-trajectory --a RUN --b RUN      identical-continuation rate and mean common
                                            prefix of two trajectory runs, per prompt
    report --spec SPEC.json [--out PREFIX]  render the Fidelity Report (md + json)

Plugins may add commands (``add_fidelity_commands(subparsers)``; a command sets
``plugin_run`` as its parser default).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from benchlib.fidelity import metrics as M
from benchlib.fidelity import pack as P
from benchlib.fidelity import report as R
from benchlib.fidelity import tasks as T
from benchlib.cli import _open_store
from benchlib import plugins
from benchlib.fidelity import prompts as PR


def _store():
    return _open_store()


def _run_dir(store, run_id):
    rows = store.query("SELECT receipt_path FROM runs WHERE run_id = ?", (run_id,))
    if not rows or not rows[0]["receipt_path"]:
        raise SystemExit(f"run {run_id}: no receipt in the store")
    path = Path(rows[0]["receipt_path"])
    return path.parent, json.loads(path.read_text())


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="benchlib.fidelity")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("init")
    s.add_argument("--pack-id", required=True)
    s.add_argument("--hf-repo", required=True)
    s.add_argument("--revision", required=True)
    s.add_argument("--dtype", default=None)
    s.add_argument("--dir", default=None)
    s.add_argument("--smoke", default=None, metavar="PER_KIND,WIKI,LONG",
                   help="pipeline smoke pack only: N prompts per kind, W wikitext "
                        "chunks, L long chunks (never a reference for claims)")
    s.add_argument("--calibration", action="append", default=[],
                   help="calibration text file to check for prompt overlap")
    for name in ("add-sequences", "add-reference"):
        s = sub.add_parser(name)
        s.add_argument("--pack", required=True)
        s.add_argument("--run", required=True)
    s = sub.add_parser("reset-reference", help="archive an unused reference (protocol fix)")
    s.add_argument("--pack", required=True)
    s.add_argument("--reason", required=True)
    s = sub.add_parser("add-floor")
    s.add_argument("--pack", required=True)
    s.add_argument("--run", required=True)
    s.add_argument("--label", required=True)
    s = sub.add_parser("compare-tasks")
    s.add_argument("--ref", required=True)
    s.add_argument("--cand", required=True)
    s.add_argument("--floor", default=None)
    s = sub.add_parser("compare-dist")
    s.add_argument("--a", required=True)
    s.add_argument("--b", required=True)
    s = sub.add_parser("compare-trajectory")
    s.add_argument("--a", required=True)
    s.add_argument("--b", required=True)
    s = sub.add_parser("report")
    s.add_argument("--spec", required=True)
    s.add_argument("--out", default=None)
    for add in plugins.hooks("add_fidelity_commands"):
        add(sub)
    a = p.parse_args(argv)
    if getattr(a, "plugin_run", None) is not None:
        return a.plugin_run(a)

    if a.cmd == "init":
        checks = []
        prompts = PR.build_prompts()
        for f in a.calibration:
            text = Path(f).read_text(encoding="utf-8", errors="replace")
            hits = PR.check_overlap(prompts, text)
            checks.append({"file": f, "chars": len(text),
                           "sha256": hashlib.sha256(Path(f).read_bytes()).hexdigest(),
                           "overlapping_prompts": hits})
            if hits:
                raise SystemExit(f"{f}: prompts overlap calibration data: {hits}")
        d = a.dir or P.default_dir(a.pack_id)
        smoke = None
        if a.smoke:
            n, w, l = (int(x) for x in a.smoke.split(","))
            smoke = {"per_kind": n, "wiki_chunks": w, "long_chunks": l}
        pk = P.init(d, pack_id=a.pack_id, calibration_checks=checks, smoke=smoke,
                    model={"hf_repo": a.hf_repo, "revision": a.revision, "dtype": a.dtype})
        print(json.dumps({"pack": str(pk.dir), "prompts": pk.manifest["prompt_count"]}))
        return 0
    if a.cmd == "reset-reference":
        pk = P.Pack(a.pack)
        pk.reset_reference(a.reason)
        print(json.dumps(pk.manifest.get("superseded"), indent=1))
        return 0
    store = _store()
    if a.cmd in ("add-sequences", "add-reference", "add-floor"):
        pk = P.Pack(a.pack)
        run_dir, receipt = _run_dir(store, a.run)
        if a.cmd == "add-sequences":
            pk.add_sequences(run_dir, a.run)
        elif a.cmd == "add-reference":
            pk.add_reference(run_dir, a.run, receipt["results"]["logprobs"]["top_k"])
        else:
            lp = receipt["results"]["logprobs"]
            pk.add_floor(a.run, a.label, {k: lp.get(k) for k in ("chat", "wikitext",
                                                                  "wikitext-long")})
        print(json.dumps(pk.identity(), indent=1))
        return 0
    if a.cmd == "compare-tasks":
        floor = tuple(a.floor.split(",")) if a.floor else None
        print(json.dumps(T.compare(store, a.ref, a.cand, floor), indent=1))
        return 0
    if a.cmd == "compare-dist":
        da, _ = _run_dir(store, a.a)
        db, _ = _run_dir(store, a.b)
        print(json.dumps(M.paired_ratio(R._rows(da), R._rows(db)), indent=1))
        return 0
    if a.cmd == "compare-trajectory":
        da, _ = _run_dir(store, a.a)
        db, _ = _run_dir(store, a.b)
        try:
            res = M.compare_trajectories(M.load_trajectories(da), M.load_trajectories(db))
        except FileNotFoundError as exc:
            raise SystemExit(str(exc)) from None
        print(json.dumps({"a": a.a, "b": a.b, **res}, indent=1))
        return 0
    if a.cmd == "report":
        spec = json.loads(Path(a.spec).read_text())
        rep = R.build(store, spec)
        md = R.markdown(rep)
        if a.out:
            Path(a.out + ".json").write_text(json.dumps(rep, indent=1))
            Path(a.out + ".md").write_text(md)
        print(md)
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
