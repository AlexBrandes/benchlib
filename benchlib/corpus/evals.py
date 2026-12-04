"""Public eval sets for the quality-gate scorers (``evals``).

GSM8K comes from vLLM's CI copy (the files ``tests/evals/gsm8k/gsm8k_eval.py``
downloads), HumanEval from OpenAI's reference repository, GPQA Diamond from
OpenAI's simple-evals copy (the CSV ``gpqa_eval.py`` reads; the dataset asks
that its questions not be republished, so keep item text out of anything
published and out of git). Each file is pinned
by sha256: ``fetch`` downloads into ``<runtime>/corpus/evals/`` and checks
the hash, and every load re-checks it, so a run never scores against a file
that differs from the pinned one. Runs never download; a missing file fails
closed with the fetch command in the error.

CLI::

    python3.11 -m benchlib.corpus.evals fetch
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

from benchlib.corpus.builder import corpus_root, default_runtime_dir
import csv

__all__ = ["EVALS_ID", "FILES", "EvalDataError", "eval_dir", "fetch",
           "path_for", "load_jsonl", "load_csv", "dataset_receipt"]

EVALS_ID = "evals"
_VLLM_GSM8K = ("https://vllm-public-assets.s3.us-west-2.amazonaws.com"
               "/ci-datasets/gsm8k")
FILES = {
    "gsm8k-train": {
        "name": "gsm8k_train.jsonl", "url": f"{_VLLM_GSM8K}/train.jsonl",
        "sha256": "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465",
        "rows": 7473},
    "gsm8k-test": {
        "name": "gsm8k_test.jsonl", "url": f"{_VLLM_GSM8K}/test.jsonl",
        "sha256": "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
        "rows": 1319},
    "humaneval": {
        "name": "HumanEval.jsonl.gz",
        "url": "https://github.com/openai/human-eval/raw/master/data/HumanEval.jsonl.gz",
        "sha256": "b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef",
        "rows": 164},
    "gpqa-diamond": {
        "name": "gpqa_diamond.csv",
        "url": "https://openaipublic.blob.core.windows.net/simple-evals/gpqa_diamond.csv",
        "sha256": "41d1213cd7a4998605a26c2798500652572007161b3a92817ba46b35befcd305",
        "rows": 198},
}


# Further pinned files live one JSON object per scorer in ``eval_pins/``
# (``{"<key>": {"name", "url", "sha256", "rows"}}``; ``rows`` may be null for
# files that are not row-oriented), merged here so ``fetch`` and every loader
# see them. A key may not repeat across pin files.
_PINS = Path(__file__).with_name("eval_pins")
for _pin in sorted(_PINS.glob("*.json")) if _PINS.is_dir() else []:
    for _key, _spec in json.loads(_pin.read_text()).items():
        if _key in FILES:
            raise RuntimeError(f"{_pin.name}: eval key {_key!r} already pinned")
        FILES[_key] = _spec


class EvalDataError(RuntimeError):
    """An eval file is missing or does not match its pinned hash."""


def eval_dir(runtime_dir=None) -> Path:
    return corpus_root(EVALS_ID, runtime_dir or default_runtime_dir())


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def path_for(key: str, runtime_dir=None) -> Path:
    """The verified local file for ``key`` (fails closed)."""
    spec = FILES[key]
    path = eval_dir(runtime_dir) / spec["name"]
    if not path.exists():
        raise EvalDataError(f"{path} missing; run `python3.11 -m "
                            "benchlib.corpus.evals fetch`")
    got = _sha256(path)
    if got != spec["sha256"]:
        raise EvalDataError(f"{path}: sha256 {got} does not match the pinned "
                            f"{spec['sha256']}")
    return path


def fetch(runtime_dir=None, *, opener=urllib.request.urlopen) -> dict:
    """Download every missing file and verify all of them."""
    out = eval_dir(runtime_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {}
    for key, spec in FILES.items():
        path = out / spec["name"]
        if not path.exists():
            tmp = path.with_suffix(path.suffix + ".part")
            with opener(spec["url"], timeout=120) as resp:
                tmp.write_bytes(resp.read())
            got = _sha256(tmp)
            if got != spec["sha256"]:
                tmp.unlink()
                raise EvalDataError(f"{spec['url']}: sha256 {got} does not "
                                    f"match the pinned {spec['sha256']}")
            tmp.rename(path)
        paths[key] = path_for(key, runtime_dir)
    return paths


def load_jsonl(key: str, runtime_dir=None) -> list:
    """Rows of one pinned file (gzip-aware); the row count is checked too."""
    path = path_for(key, runtime_dir)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f
                if line.strip() and not line.startswith("#")]
    if FILES[key]["rows"] is not None and len(rows) != FILES[key]["rows"]:
        raise EvalDataError(f"{path}: {len(rows)} rows, expected "
                            f"{FILES[key]['rows']}")
    return rows


def load_csv(key: str, runtime_dir=None) -> list:
    """Rows of one pinned CSV file as dicts; the row count is checked too."""
    path = path_for(key, runtime_dir)
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != FILES[key]["rows"]:
        raise EvalDataError(f"{path}: {len(rows)} rows, expected "
                            f"{FILES[key]['rows']}")
    return rows


def dataset_receipt(*keys: str) -> dict:
    """Provenance for a receipt: corpus id plus each file's source and hash."""
    return {"corpus_id": EVALS_ID,
            "files": {k: {"url": FILES[k]["url"], "sha256": FILES[k]["sha256"],
                          "rows": FILES[k]["rows"]} for k in keys}}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="benchlib.corpus.evals")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch", help="download and verify the pinned eval files")
    p.parse_args(argv)
    for key, path in fetch().items():
        print(f"{key}: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
