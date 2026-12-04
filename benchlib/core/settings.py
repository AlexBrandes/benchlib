"""benchlib.core.settings — automatic engine/launch-config capture.

Every benchlib run records WHAT the serving engine was actually configured
as (spec decoding arms and knobs, KV cache placement, context size,
quantization flags, ...) without the agent remembering to supply it. This
is the historical answer to "which settings produced this number?"

Capture precedence (all automatic, per run, at pre-registration time):

1. ``target.settings_receipt()`` — the adapter's own authoritative source:
   - openai: the operator's launch-settings file plus what the server reports;
   - ds4 (direct): the live server process command line (``lsof`` + ``ps``);
   - oMLX: the engine's model-settings read-back (``/admin/api/models``);
   - mlx-serve: ``GET /health``;
   - llama.cpp: ``GET /props``.
2. Nothing available ⇒ ``settings=None, source="unknown"`` — recorded, and
   ``doctor`` reports the finding. Capture failure is never fatal: the run
   proceeds; the missing config is provenance debt, surfaced honestly.

Launch-args parsing is generic long-flag parsing (``--flag value`` /
bare ``--flag``), with a spec-decode alias table so ``--mtp``,
``--mtp-model``, ``--mtp-draft N``, ``--mtp-margin X``, ``--mtp-timing``,
``--dflash FILE``, ``--dspark*``, ``--mtp-exact-sampling`` become an
explicit ``spec`` block plus a derived ``spec_arms`` list — the exact
"dflash at length 5" / "MTP depth 3" facts the record store exists for.

Privacy: launch args are file paths and numeric knobs — no lease tokens,
no API keys, no prompt bodies. Host/port are transport facts already
carried by the target identity, so they are dropped from settings.

API: ``parse_launch_args``, ``derive_spec``, ``spec_arms_from``,
``process_args_for_url``, ``harvest_settings``; ``SCHEMA_VERSION`` lives in
``core.store``.
"""
from __future__ import annotations

import json
import re
import shlex
import urllib.parse
from pathlib import Path
import subprocess

__all__ = [
    "SPEC_ALIASES", "parse_launch_args", "derive_spec", "spec_arms_from",
    "process_args_for_url", "harvest_settings",
]

#: Spec-decode launch aliases (ds4-server / mlx-serve surfaces). Mapping
#: normalized launch flag -> settings key. Bare flags map to True.
SPEC_ALIASES = {
    "mtp": "spec.mtp",
    "mtp-model": "spec.mtp_model",
    "mtp-draft": "spec.mtp_draft_tokens",
    "mtp-margin": "spec.mtp_margin",
    "mtp-timing": "spec.mtp_timing",
    "mtp-depth": "spec.mtp_depth",
    "dflash": "spec.dflash",
    "dspark": "spec.dspark",
    "dspark-confidence": "spec.dspark_confidence",
    "dspark-strict": "spec.dspark_strict",
    "mtp-exact-sampling": "spec.mtp_exact_sampling",
    "pld": "spec.pld",
    "no-pld": "spec.pld_disabled",
    "no-mtp": "spec.mtp_disabled",
}

#: Spec arm labels a run may request, mapped to the launch flag that must
#: be present for the arm to be engaged.
_ARM_FLAGS = {
    "mtp": ("mtp", "mtp-model", "mtp-timing", "mtp-depth"),
    "dflash": ("dflash",),
    "dspark": ("dspark", "dspark-confidence", "dspark-strict"),
    "pld": ("pld",),
}



def _split_args(text: str) -> list[str] | None:
    """Split a command line into argv tokens, tolerating quoted paths.

    ``shlex.split`` handles quotes; when it fails (unbalanced quotes from
    ``ps`` flattening), fall back to whitespace splitting — imperfect but
    honest, and the failure mode is recorded by the caller.
    """
    try:
        return shlex.split(text or "")
    except ValueError:
        parts = (text or "").split()
        return parts or None


def _record(out: dict, key: str, value) -> None:
    norm = key.strip().lstrip("-").replace("_", "-")
    if not norm:
        return
    out[norm] = value


def _vllm_spec_config(args_dict: dict) -> dict | None:
    raw = args_dict.get("speculative-config")
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str):
        return None
    try:
        parsed = json.loads(raw)
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


def derive_spec(args_dict: dict) -> dict:
    """Project supported serving launch flags into a nested ``spec`` block."""
    vllm = _vllm_spec_config(args_dict)
    if vllm is not None:
        return dict(vllm)
    spec: dict = {}
    for alias, target in SPEC_ALIASES.items():
        if alias in args_dict:
            spec[target.split(".", 1)[1]] = args_dict[alias]
    return spec


def spec_arms_from(args_dict: dict, *, engine: str | None = None) -> list[str]:
    """Derive enabled arms; only identified mlx-serve inherits default PLD."""
    vllm = _vllm_spec_config(args_dict)
    if vllm is not None:
        method = str(vllm.get("method") or "").lower()
        return [method] if method in {"mtp", "dflash", "dspark"} else []
    arms: list[str] = []
    for arm, flags in _ARM_FLAGS.items():
        if arm == "pld":
            if args_dict.get("no-pld") in (True, "true"):
                continue
            if engine == "mlx-serve" or args_dict.get("pld") in (True, "true"):
                arms.append("pld")
            continue
        if any(f in args_dict for f in flags):
            arms.append(arm)
    return sorted(arms)


_INT_RE = re.compile(r"^-?\d+$")
_FLOAT_RE = re.compile(r"^-?\d+\.\d+$")


def _coerce(value):
    """Coerce numeric-looking values so comparisons read honestly
    (``mtp-draft 5`` -> 5, ``mtp-margin 3.0`` -> 3.0); paths and size
    strings stay verbatim."""
    if isinstance(value, str):
        if _INT_RE.fullmatch(value):
            return int(value)
        if _FLOAT_RE.fullmatch(value):
            return float(value)
    return value


def parse_launch_args(argv) -> dict:
    """Parse a launch command line into a flat settings dict.

    ``argv`` may be a list (a launcher's argument list) or a
    string (``ps`` command line). ``--flag value`` and ``--flag=value`` ->
    key ``flag`` (leading dashes stripped, underscores normalized to dashes:
    ``--max_model_len`` and ``--max-model-len`` are one key), bare ``--flag``
    -> ``True``, positional arguments are skipped, repeated flags -> last-wins; integer/float-looking values are coerced (draft
    lengths, depths, margins), paths and size strings stay verbatim.
    ``--host``/``--port`` are dropped (transport facts, carried by the
    target identity).
    """
    if isinstance(argv, str):
        tokens = _split_args(argv)
        if tokens is None:
            raise ValueError("parse_launch_args: cannot split command line")
    else:
        tokens = [str(a) for a in (argv or [])]
    out: dict = {}
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        if not tok.startswith("-") or tok in ("-",):
            i += 1
            continue
        flag = tok.lstrip("-")
        if "=" in flag:
            key, _, value = flag.partition("=")
            _record(out, key, _coerce(value))
            i += 1
            continue
        nxt = tokens[i + 1] if i + 1 < n else None
        if nxt is not None and not nxt.startswith("-"):
            _record(out, flag, _coerce(nxt))
            i += 2
        else:
            _record(out, flag, True)
            i += 1
    for drop in ("host", "port", "cors"):
        out.pop(drop, None)
    return out


def process_args_for_url(url: str, *, runner=None) -> tuple[dict, str] | None:
    """Find the live server process behind ``url`` and parse its argv.

    macOS path: ``lsof -nP -iTCP:<port> -sTCP:LISTEN`` locates the PID,
    then ``ps -o args= -ww -p <pid>`` yields the command line. Quoted
    paths are handled by :func:`_split_args`; a flattened ``ps`` line with
    unbalanced quotes falls back to whitespace splitting. ``runner``
    injects a fake command runner for unit tests.

    Returns ``(settings, source)`` with ``source="process-args:ps"`` or
    ``None`` when the port has no local listener / parsing failed.
    """
    def _run(cmd: list[str]) -> str:
        if runner is not None:
            return runner(cmd)
        out = subprocess.run(cmd, capture_output=True, text=True,
                             timeout=10)
        return out.stdout

    parsed = urllib.parse.urlparse(url or "")
    port = parsed.port
    if not port:
        return None
    listing = _run(["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN"])
    pid = None
    for line in (listing or "").splitlines():
        if "LISTEN" not in line:
            continue
        fields = line.split()
        if len(fields) >= 2 and fields[1].isdigit():
            pid = fields[1]
            break
    if pid is None:
        return None
    cmdline = _run(["ps", "-o", "args=", "-ww", "-p", pid]).strip()
    if not cmdline:
        return None
    try:
        argv = _split_args(cmdline)
        args_dict = parse_launch_args(argv)
    except ValueError:
        return None
    engine = Path(argv[0]).name if argv else None
    settings = {
        "pid": pid,
        "argv": argv,
        "args": args_dict,
        "spec": derive_spec(args_dict),
        "spec_arms": spec_arms_from(args_dict, engine=engine),
    }
    return settings, "process-args:ps"


def harvest_settings(target) -> tuple[dict | None, str]:
    """Automatic capture for one target, called by ``make_run``.

    Precedence: the adapter's own ``settings_receipt()`` first (it knows
    its authoritative source), then nothing. Errors degrade to
    ``source="error: <type>: <message>"`` — recorded, never fatal.
    """
    hook = getattr(target, "settings_receipt", None)
    if callable(hook):
        try:
            got = hook()
        except Exception as exc:  # noqa: BLE001 — capture must never block a run
            return None, f"error: {type(exc).__name__}: {exc}"
        if isinstance(got, tuple) and len(got) == 2:
            settings, source = got
            return settings, str(source or "unknown")
        if isinstance(got, dict):
            return got, "target"
    return None, "unknown"
