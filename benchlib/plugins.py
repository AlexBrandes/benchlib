"""benchlib plugins — site-specific targets, CLI options and hooks.

benchlib's core knows nothing about a particular lab: targets that need leases,
fleet control or private registries live in plugins. A plugin is a plain module
that defines any of these optional attributes:

``TARGETS``                 ``{"--target name": "module.path"}``; the module
                            defines ``open_target(**opts)`` (see
                            ``benchlib.adapters.openai`` for the interface).
``DEFAULT_TARGET``          the ``--target`` default when this plugin is loaded.
``add_run_arguments(p)``    add options to ``benchlib run``'s parser.
``validate_run_args(a, p, target=None)`` reject bad option combinations
                            (``p.error``).
``target_options(a)``       extra ``open_target`` keyword arguments (dict).
``forced_purpose(a)``       a purpose the target forces (e.g. ``"screen"``), or None.
``after_run(a, result)``    called after a run finishes (e.g. a results registry).
``HOSTS``                   ``{host_id: HostIdentity}`` added to the host registry.
``detect_host(env)``        a ``HostIdentity`` for this machine, or None.
``default_runtime_dir()``   where records, corpora and receipts live, or None.
``IMPORTERS``               ``[(path marker, "module.path:function")]`` for
                            ``benchlib import`` of legacy result files.
``COMMANDS``                ``{"name": callable(argv) -> int}`` extra subcommands.
``WORKLOAD_ALIASES``        ``{other id: class id}``: other names a workload class
                            answers to (e.g. ids in older local records).
``VERSION_ALIASES``         ``{(class id, other version): version}``.
``CORPUS_ALIASES``          ``{other id: corpus id}``: corpus ids and runtime
                            directory names to accept.
``FILL_RESCORE_REASONS``    invalid-cell reasons whose stored reply ``--fill-from``
                            scores again instead of resampling.
``SECRET_PATH_PATTERNS``    regex strings: more secret locations for the specmix
                            sanitizer (turns that touched them are dropped).
``SPECMIX_PROVIDER``        default ``--provider`` filter for specmix builds.
``RULER_DEFAULT_SET``       the frozen RULER set the scorer reads by default.
``add_fidelity_commands(sub)`` extra ``benchlib.fidelity`` commands (set
                            ``plugin_run`` as the parser default).

Plugins are loaded once, in this order: the optional ``benchlib.site`` module
(a local, unpublished plugin next to the package), the comma-separated module
names in ``BENCHLIB_PLUGINS``, and installed distributions' entry points in the
``benchlib.plugins`` group.
"""
from __future__ import annotations

import importlib
import os
from types import ModuleType

__all__ = ["loaded", "hooks", "first", "merged", "targets", "reset"]

ENV_PLUGINS = "BENCHLIB_PLUGINS"
ENTRY_POINT_GROUP = "benchlib.plugins"
SITE_MODULE = "benchlib.site"

_LOADED: list[ModuleType] | None = None


def _import_site() -> ModuleType | None:
    try:
        return importlib.import_module(SITE_MODULE)
    except ModuleNotFoundError as exc:
        if exc.name != SITE_MODULE:   # the site module exists but is broken
            raise
        return None


def _entry_point_modules() -> list[ModuleType]:
    try:
        from importlib.metadata import entry_points
    except ImportError:  # pragma: no cover
        return []
    try:
        eps = entry_points(group=ENTRY_POINT_GROUP)
    except TypeError:  # pragma: no cover - Python < 3.10 API
        eps = entry_points().get(ENTRY_POINT_GROUP, [])
    return [ep.load() for ep in eps]


def loaded() -> list[ModuleType]:
    """All plugin modules, loaded on first use."""
    global _LOADED
    if _LOADED is None:
        mods: list[ModuleType] = []
        site = _import_site()
        if site is not None:
            mods.append(site)
        for name in (os.environ.get(ENV_PLUGINS) or "").split(","):
            if name.strip():
                mods.append(importlib.import_module(name.strip()))
        mods.extend(_entry_point_modules())
        seen, unique = set(), []
        for m in mods:
            if id(m) not in seen:
                seen.add(id(m))
                unique.append(m)
        _LOADED = unique
    return _LOADED


def reset() -> None:
    """Forget loaded plugins (tests)."""
    global _LOADED
    _LOADED = None


def hooks(name: str) -> list:
    """Every plugin's attribute ``name``, in load order."""
    return [getattr(m, name) for m in loaded() if hasattr(m, name)]


def first(name: str, *args, default=None, **kwargs):
    """The first non-None result of calling hook ``name`` across plugins."""
    for fn in hooks(name):
        value = fn(*args, **kwargs) if callable(fn) else fn
        if value is not None:
            return value
    return default


def merged(name: str) -> dict:
    """Every plugin's dict-valued hook ``name``, merged in load order."""
    out: dict = {}
    for table in hooks(name):
        out.update(table)
    return out


def targets() -> dict:
    """``--target`` name -> module path, built-ins overridden by plugins."""
    from benchlib.adapters import BUILTIN_TARGETS
    out = dict(BUILTIN_TARGETS)
    for table in hooks("TARGETS"):
        out.update(table)
    return out
