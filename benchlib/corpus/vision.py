"""Media corpus for the image/video probe class (``vision``; corpus ``vision``).

Five synthetic media files (three images from 64x64 to 4000x3000, two 4 s
H.264 MP4 clips; shipped in ``corpus/vision_media/``) and the seven probe
cases that use them.
The cases and every media file's sha256 are pinned here, in the repository;
``<runtime>/corpus/vision/`` holds copies of the files plus a
``manifest.json`` rendered from these pins. Every load re-checks both: a file
whose bytes differ from the manifest, or a manifest whose hashes or cases
differ from the pins, fails closed, so a run never probes with media or
expectations other than the pinned ones. Runs never build; a missing corpus
fails with the build command in the error.

Changing a case or a file is a new corpus id and a new class version, never an
edit of this one.

vision (2026-11-20): the same media and cases as vision except
``image-C-tiny-64x64``, whose fill is RGB (250, 220, 0) — within 5 per channel
of CSS ``gold`` (255, 215, 0), 35 below pure yellow on green — now accepts
"yellow" or "gold" (DeepSeek-V4.1 answered "Gold"). An ``expect`` entry may be
a list: any one of its strings satisfies it.

CLI::

    python3.11 -m benchlib.corpus.vision build [--source <dir with the media>]
    python3.11 -m benchlib.corpus.vision verify
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from benchlib.corpus.builder import default_runtime_dir
from benchlib.corpus.builder import corpus_root
from benchlib.corpus.builder import canonical_corpus

__all__ = ["CORPUS_ID", "SCHEMA_ID", "MEDIA", "CASES", "PROTOCOL",
           "VisionCorpusError", "VisionCorpus", "corpus_dir", "build", "load",
           "content_parts", "case_modalities"]

CORPUS_ID = "vision"
SCHEMA_ID = "benchlib.corpus.vision.v1"

#: Pinned media. Dimensions from the file headers, video facts from ffprobe
#: (2026-11-05); only ``sha256`` is enforced.
MEDIA = {
    "imgA.png": {
        "sha256": "5fc56dcd25de4cb7b466cb5bf548a38fc220b96baa99489e588720fc8212bc4b",
        "mime": "image/png", "bytes": 16797, "width": 1024, "height": 768},
    "imgB.jpg": {
        "sha256": "fd605c2f280322832c67329d03e87b3cd2aea0c86c3de9fbfbfc72c85ff99aca",
        "mime": "image/jpeg", "bytes": 264861, "width": 4000, "height": 3000},
    "imgC.png": {
        "sha256": "9e3d5b2c12409b77d455b0647b691cf85fdc8363eeeeae6cde33f8573815a1f4",
        "mime": "image/png", "bytes": 184, "width": 64, "height": 64},
    "ball.mp4": {
        "sha256": "387a4e1dc969775293610349569867cd57b92d6bfd0c915e5a67bb783d9991b8",
        "mime": "video/mp4", "bytes": 5752, "width": 640, "height": 360,
        "codec": "h264", "duration_s": 4.0, "fps": 10, "frames": 40},
    "digits.mp4": {
        "sha256": "3a40599703e8c4fb5489ddcdb316631d0ab691c9167b251786ea75dbd23fb789",
        "mime": "video/mp4", "bytes": 6681, "width": 640, "height": 360,
        "codec": "h264", "duration_s": 4.0, "fps": 4, "frames": 16},
}

#: The probe cases, in order. ``content`` parts are ``{"text": ...}``,
#: ``{"image": <media>}`` or ``{"video": <media>}``; a case passes when the
#: visible reply contains every ``expect`` entry, case-insensitive; an entry
#: that is a list is satisfied by any one of its strings.
CASES = [
    {"id": "text-control", "modality": "text",
     "content": [{"text": "What is 17 * 23? Reply with just the number."}],
     "expect": ["391"]},
    {"id": "image-A-number-shapes", "modality": "image",
     "content": [{"image": "imgA.png"},
                 {"text": "What number is written in this image? What shape is "
                          "red and what shape is blue? Answer briefly."}],
     "expect": ["4821", "circle", "square"]},
    {"id": "image-B-large-4000x3000", "modality": "image",
     "content": [{"image": "imgB.jpg"},
                 {"text": "What word is written in this image, and what green "
                          "shape is shown? Answer briefly."}],
     "expect": ["orchard", "triangle"]},
    {"id": "image-C-tiny-64x64", "modality": "image",
     "content": [{"image": "imgC.png"},
                 {"text": "What single color fills this image? One word."}],
     "expect": [["yellow", "gold"]]},
    {"id": "two-images", "modality": "multi-image",
     "content": [{"image": "imgA.png"}, {"image": "imgC.png"},
                 {"text": "Two images. Which one contains a number, the first "
                          "or the second? What is the number?"}],
     "expect": ["first", "4821"]},
    {"id": "video-ball-direction", "modality": "video",
     "content": [{"video": "ball.mp4"},
                 {"text": "In this video a red ball moves. Does it move from "
                          "left to right or from right to left? Answer briefly."}],
     "expect": ["left to right"]},
    {"id": "video-digits-sequence", "modality": "video",
     "content": [{"video": "digits.mp4"},
                 {"text": "This video shows a sequence of single digits one "
                          "after another. List the digits in order."}],
     "expect": ["1", "2", "3", "4"]},
]

#: Request protocol the cases were validated with (campaign 2026-11-04).
PROTOCOL = {"max_tokens": 300, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False},
            "pass_rule": "reply content contains every expected entry "
                         "(case-insensitive; a list entry: any one of its strings)"}


class VisionCorpusError(RuntimeError):
    """The vision corpus is missing or differs from the pinned one."""


@dataclass
class VisionCorpus:
    """A verified corpus: the manifest, its file hash and the media bytes."""
    manifest: dict
    manifest_sha256: str
    media: dict          # name -> bytes
    root: Path

    @property
    def cases(self) -> list:
        return self.manifest["cases"]

    def mime(self, name: str) -> str:
        return self.manifest_media()[name]["mime"]

    def manifest_media(self) -> dict:
        return {m["fixture_id"]: m for m in self.manifest["media"]}

    def data_url(self, name: str) -> str:
        return (f"data:{self.mime(name)};base64,"
                + base64.b64encode(self.media[name]).decode("ascii"))

    def receipt(self) -> dict:
        """Provenance for a run receipt: ids and hashes, never media bytes."""
        return {"corpus_id": self.manifest["corpus_id"],
                "version": self.manifest["version"],
                "manifest_sha256": self.manifest_sha256,
                "media": {m["fixture_id"]: m["sha256"]
                          for m in self.manifest["media"]}}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def corpus_dir(runtime_dir=None) -> Path:
    return corpus_root(CORPUS_ID, runtime_dir or default_runtime_dir())


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    tmp.write_bytes(data)
    os.replace(tmp, path)


#: The pinned media, shipped with the package.
MEDIA_DIR = Path(__file__).resolve().parent / "vision_media"


def build(source=MEDIA_DIR, runtime_dir=None, *, notes=()) -> Path:
    """Copy the pinned media from ``source`` (never moved) and write the
    manifest. Refuses a source file whose bytes differ from its pin."""
    source = Path(source)
    out = corpus_dir(runtime_dir)
    out.mkdir(parents=True, exist_ok=True)
    media = []
    for name, spec in MEDIA.items():
        src = source / name
        if not src.exists():
            raise VisionCorpusError(f"{src} missing")
        data = src.read_bytes()
        got = _sha256(data)
        if got != spec["sha256"]:
            raise VisionCorpusError(f"{src}: sha256 {got} does not match the "
                                    f"pinned {spec['sha256']}")
        dest = out / name
        if not (dest.exists() and _sha256(dest.read_bytes()) == got):
            _atomic_write(dest, data)
        media.append({"fixture_id": name, "file": name,
                      "source_path": str(src.resolve()), **spec})
    manifest = {
        "schema": SCHEMA_ID, "corpus_id": CORPUS_ID, "tier": "vision",
        "version": 2,
        "generated_utc": datetime.now(timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"),
        "notes": ["image/video probe cases for multimodal models: text "
                  "control, single images 64x64..4000x3000, two images in "
                  "one message, two short MP4 videos",
                  *notes],
        "protocol": PROTOCOL, "media": media, "cases": CASES}
    path = out / "manifest.json"
    _atomic_write(path, (json.dumps(manifest, indent=2, sort_keys=True)
                         + "\n").encode("utf-8"))
    return path


def load(runtime_dir=None) -> VisionCorpus:
    """The verified corpus (fails closed on any difference from the pins)."""
    root = corpus_dir(runtime_dir)
    path = root / "manifest.json"
    if not path.exists():
        raise VisionCorpusError(
            f"{path} missing; run `python3.11 -m benchlib.corpus.vision build`")
    raw = path.read_bytes()
    try:
        manifest = json.loads(raw.decode("utf-8"))
    except ValueError as exc:
        raise VisionCorpusError(f"{path}: unreadable manifest ({exc})") from None
    if (canonical_corpus(manifest.get("corpus_id") or "") != CORPUS_ID
            or manifest.get("schema") != SCHEMA_ID):
        raise VisionCorpusError(f"{path}: not a {CORPUS_ID} manifest")
    if manifest.get("cases") != CASES or manifest.get("protocol") != PROTOCOL:
        raise VisionCorpusError(f"{path}: cases/protocol differ from the pinned "
                                f"{CORPUS_ID} set; rebuild the corpus")
    listed = {m.get("fixture_id"): m for m in manifest.get("media") or []}
    if set(listed) != set(MEDIA):
        raise VisionCorpusError(f"{path}: media {sorted(listed)} differ from the "
                                f"pinned {sorted(MEDIA)}")
    media = {}
    for name, spec in MEDIA.items():
        if listed[name].get("sha256") != spec["sha256"]:
            raise VisionCorpusError(
                f"{path}: {name} sha256 {listed[name].get('sha256')} does not "
                f"match the pinned {spec['sha256']}")
        file = root / name
        if not file.exists():
            raise VisionCorpusError(f"{file} missing; rebuild the corpus")
        data = file.read_bytes()
        got = _sha256(data)
        if got != spec["sha256"]:
            raise VisionCorpusError(f"{file}: sha256 {got} does not match the "
                                    f"pinned {spec['sha256']}")
        media[name] = data
    return VisionCorpus(manifest=manifest, manifest_sha256=_sha256(raw),
                        media=media, root=root)


def content_parts(case: dict, corpus: VisionCorpus) -> list:
    """OpenAI chat content parts for one case: image_url / video_url data
    URLs in case order, then the question."""
    parts = []
    for part in case["content"]:
        if "text" in part:
            parts.append({"type": "text", "text": part["text"]})
        elif "image" in part:
            parts.append({"type": "image_url",
                          "image_url": {"url": corpus.data_url(part["image"])}})
        elif "video" in part:
            parts.append({"type": "video_url",
                          "video_url": {"url": corpus.data_url(part["video"])}})
        else:
            raise VisionCorpusError(f"case {case['id']}: unknown part {part!r}")
    return parts


def case_modalities(case: dict) -> list:
    """Media referenced by a case, in order: ``[(kind, name), ...]``."""
    return [(k, part[k]) for part in case["content"]
            for k in ("image", "video") if k in part]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="benchlib.corpus.vision")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="copy the pinned media and write the "
                                     "manifest")
    b.add_argument("--source", default=str(MEDIA_DIR),
                   help="directory holding imgA.png imgB.jpg imgC.png "
                        "ball.mp4 digits.mp4 (default: the bundled copies)")
    sub.add_parser("verify", help="check the corpus against the pins")
    args = p.parse_args(argv)
    try:
        if args.cmd == "build":
            print(build(args.source))
        corpus = load()
    except VisionCorpusError as exc:
        print(f"vision corpus: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(corpus.receipt(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
