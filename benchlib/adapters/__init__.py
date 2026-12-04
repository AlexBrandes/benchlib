import importlib
from benchlib import plugins
"""benchlib.adapters — thin target adapters over the core primitives.

Plain package marker: no eager re-exports, so importing one adapter never
pulls in siblings (each module is standalone-importable by contract, and
``benchlib.cli`` resolves targets dynamically: ``--target <name>`` imports the
module that ``BUILTIN_TARGETS`` or a plugin's ``TARGETS`` maps it to and calls
its ``open_target(**opts)``; see ``benchlib.plugins``).

Module-level factory convention (all adapters):

    open_target(*, model=None, host=None, lease_token=None, url=None,
                out_dir=None, **_) -> Target   # unacquired

The target interface is ``benchlib.adapters.base.Target`` (and
``DirectEngineTarget`` for direct engine access); single-engine HTTP adapters
share ``benchlib.adapters.base.HttpTarget``.
"""

#: Built-in ``--target`` names -> adapter modules. Plugins add or override
#: entries (``benchlib.plugins.targets``).
BUILTIN_TARGETS = {
    "openai": "benchlib.adapters.openai",
    "llamacpp": "benchlib.adapters.llamacpp",
    "omlx": "benchlib.adapters.omlx",
    "mtplx": "benchlib.adapters.mtplx",
    "mlxserve": "benchlib.adapters.mlxserve",
    "ds4": "benchlib.adapters.ds4",
}


def open_target(name: str = "openai", **options):
    """An unacquired target by ``--target`` name (built-in or plugin).

    Options that are ``None`` are not passed, so each adapter's own defaults
    and environment variables apply.
    """

    table = plugins.targets()
    if name not in table:
        raise ValueError(f"unknown target {name!r}; known: {sorted(table)}")
    module = importlib.import_module(table[name])
    return module.open_target(**{k: v for k, v in options.items() if v is not None})
