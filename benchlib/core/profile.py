"""benchlib.core.profile — default benchmark profiles.

Every agent on this machine runs benchmarks through one of the named
named profiles; per-agent judgment about bucket ladders / decode lengths
is exactly what this module removes. The default is ``standard``; an
agent MAY override for a specific situation (explicit ``contexts`` /
``output_target``), and the override is recorded: the run receipt names
``"override"`` so downstream comparisons can see that the run left the
default.

Profiles:

- **standard** — the standard ladder ``4k, 16k, 32k, 64k`` and the uniform
  decode ``output_target = 512`` (server-enforced ``max_tokens``).
- **extended** — the standard ladder plus ``128k`` for long-context work.
- **screen** — the development screen (METHODOLOGY §6, level L2): ``4k``
  and ``32k``, cold only, docqa plus the four specmix content kinds, decode
  512. Screen runs rank candidates and never back a claim: the CLI records
  them with purpose ``screen`` and ``compare --gate`` refuses to promote them.

Decode length is uniform (512 everywhere) because a decode-length change
is itself a confound: comparing a 512-token decode against a 128-token
decode compares different work. ``benchlib.cli compare`` refuses paired
cells whose ``output_target`` differs.

API: ``STANDARD_LADDER``, ``EXTENDED_LADDER``, ``DEFAULT_OUTPUT_TARGET``,
``PROFILES``, ``Profile``, ``ProfilePlan``, ``resolve_profile``,
``resolve``.
"""
from __future__ import annotations

from dataclasses import dataclass

__all__ = ["STANDARD_LADDER", "EXTENDED_LADDER", "SCREEN_LADDER",
           "SCREEN_CACHE_STATES", "SCREEN_CONTENT_KINDS", "DEFAULT_OUTPUT_TARGET",
           "PROFILES", "Profile", "ProfilePlan", "resolve_profile",
           "resolve"]

#: Default bucket ladder — efficient, no tiny sizes.
STANDARD_LADDER = ["4k", "16k", "32k", "64k"]
#: Extended ladder — adds the 128k long-context rung.
EXTENDED_LADDER = ["4k", "16k", "32k", "64k", "128k"]
#: Screen ladder — one short and one long rung, enough to rank candidates.
SCREEN_LADDER = ["4k", "32k"]
#: Screens measure cold cells only (warm cells need a seed per fixture).
SCREEN_CACHE_STATES = ["cold"]
#: Screens always cover every content kind (speculative decoding varies).
SCREEN_CONTENT_KINDS = ["docqa", "reasoning", "code", "structured", "prose"]
#: Uniform decode length across every workload class.
DEFAULT_OUTPUT_TARGET = 512


@dataclass(frozen=True)
class Profile:
    """One named profile."""
    name: str
    buckets: list
    output_target: int
    note: str
    #: Defaults the profile sets when the run does not (None = class default).
    cache_states: list | None = None
    content_kinds: list | None = None
    #: Purpose every run under this profile is recorded with (None = caller's).
    purpose: str | None = None


PROFILES = {
    "standard": Profile(
        "standard", list(STANDARD_LADDER), DEFAULT_OUTPUT_TARGET,
        "default: ladder 4k/16k/32k/64k, decode 512"),
    "extended": Profile(
        "extended", list(EXTENDED_LADDER), DEFAULT_OUTPUT_TARGET,
        "standard ladder + 128k long-context rung, decode 512"),
    "screen": Profile(
        "screen", list(SCREEN_LADDER), DEFAULT_OUTPUT_TARGET,
        "development screen: 4k/32k cold, docqa + specmix kinds, decode "
        "512; ranks only (purpose screen)",
        cache_states=list(SCREEN_CACHE_STATES),
        content_kinds=list(SCREEN_CONTENT_KINDS), purpose="screen"),
}


@dataclass(frozen=True)
class ProfilePlan:
    """Resolved profile for one run — recorded in receipts/dry-run plans."""
    name: str
    buckets: list
    output_target: int
    overridden: bool


def _read_list(args, name: str):
    value = getattr(args, name, None) if args is not None else None
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        return [x.strip() for x in text.split(",")] if text else None
    if isinstance(value, (list, tuple)):
        return list(value) or None
    return None


def _read_int(args, name: str):
    value = getattr(args, name, None) if args is not None else None
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def resolve_profile(args, cls=None) -> ProfilePlan:
    """Resolve the effective profile for one run.

    Precedence: explicit ``contexts`` / ``output_target`` override the
    profile (and the plan is named ``override``); otherwise the named
    profile (default ``standard``) decides both. ``compaction``
    declares ``profile_fixed_buckets`` — it probes the observed compaction
    size (47k), not the general ladder — so its buckets stay class-fixed
    while the profile still governs decode length.

    Raises ``ValueError`` on an unknown profile name.
    """
    buckets_explicit = _read_list(args, "contexts")
    out_explicit = _read_int(args, "output_target")
    name = (getattr(args, "profile", None) if args is not None else None) \
        or "standard"
    if name not in PROFILES:
        raise ValueError(
            f"unknown profile {name!r}; known profiles: "
            f"{sorted(PROFILES)}")
    prof = PROFILES[name]
    if buckets_explicit:
        buckets = list(buckets_explicit)
        effective = "override"
    elif cls is not None and getattr(cls, "profile_fixed_buckets", False):
        # class-specific probe grid (compaction's 47k): profile still
        # governs decode length, never the bucket ladder
        buckets = list(cls.context_buckets)
        effective = f"{name} (class-fixed buckets)"
    else:
        buckets = list(prof.buckets)
        effective = name
    output_target = out_explicit if out_explicit is not None \
        else prof.output_target
    return ProfilePlan(
        name=effective, buckets=buckets,
        output_target=output_target,
        overridden=bool(buckets_explicit or out_explicit is not None))

