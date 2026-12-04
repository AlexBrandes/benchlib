# Writing benchlib Plugins

`benchlib`'s core stays focused on talking to inference servers, enforcing measurement gates, and storing receipts. Environment-specific integrations—reverse proxies, cluster schedulers, GPU lease managers, private benchmark registries, custom aliases, or legacy importers—live in plugins so you never need to fork the core package.

---

## Discovery and load order

Plugins load once on first use in this order (later plugins override earlier ones when keys collide):

1. **`benchlib.site`**: An optional local package placed alongside `benchlib` (useful for internal monorepos; excluded from public releases).
2. **`BENCHLIB_PLUGINS`**: A comma-separated list of importable Python module names in the environment.
3. **Distribution entry points**: Any installed package declaring an entry point under the `benchlib.plugins` group:

   ```toml
   [project.entry-points."benchlib.plugins"]
   mylab = "mylab_benchlib"
   ```

---

## Example plugin

A plugin is a plain Python module defining any subset of the hook attributes below. Here is a minimal plugin that registers a named host and adds a custom target behind an authenticating reverse proxy:

```python
# mylab_benchlib.py
from benchlib.adapters.openai import OpenAITarget
from benchlib.core.model import HostIdentity

TARGETS = {"myproxy": "mylab_benchlib"}

HOSTS = {
    "gpu-box-1": HostIdentity(
        host_id="gpu-box-1",
        platform="linux",
        gpu="4x H100 80GB",
        memory_gb=512,
    ),
}

class ProxyTarget(OpenAITarget):
    name = "myproxy"

    def _headers(self, extra=None):
        headers = super()._headers(extra)
        headers["x-lab-client"] = "benchlib"
        return headers

def open_target(*, model=None, host=None, url=None, timing_mode=None,
                server_settings=None, contention=None, **_):
    return ProxyTarget(
        url=url,
        model=model,
        host_id=host,
        timing_mode=timing_mode,
        settings_path=server_settings,
        contention=contention,
    )
```

Use it with:

```sh
BENCHLIB_PLUGINS=mylab_benchlib benchlib run --target myproxy --host gpu-box-1 --url http://127.0.0.1:8000 --class sparkdash
```

---

## Plugin hooks

Every attribute is optional; define only what your integration needs.

| Attribute | Signature / shape | Purpose |
|---|---|---|
| `TARGETS` | `dict[str, str]` (`{"name": "module.path"}`) | Register `--target` adapters; each module exports `open_target(**opts)` |
| `DEFAULT_TARGET` | `str` | Override the default `--target` value (core default: `"openai"`) |
| `add_run_arguments` | `fn(parser)` | Add custom CLI flags to `benchlib run` before parsing (grouped under a plugin section in `--help`) |
| `validate_run_args` | `fn(args, parser, target=None)` | Validate flag combinations after parsing (call `parser.error(...)` to reject) |
| `target_options` | `fn(args) -> dict` | Return extra keyword arguments forwarded to `open_target(...)` |
| `forced_purpose` | `fn(args) -> str \| None` | Force a specific `--purpose` (for example, `"screen"` for a lab target) |
| `after_run` | `fn(args, result)` | Post-run hook (for example, publishing summaries to a private registry) |
| `HOSTS` | `dict[str, HostIdentity]` | Add named machines to the host registry |
| `detect_host` | `fn(env) -> HostIdentity \| None` | Custom auto-detection when `--host` / `BENCHLIB_HOST_ID` is unset |
| `default_runtime_dir` | `fn() -> Path \| str \| None` | Override the default data directory when `BENCHLIB_RUNTIME` is unset |
| `IMPORTERS` | `list[tuple[str, str]]` (`[(path_marker, "mod:fn")]`) | Register legacy result importers and enable `benchlib import` |
| `COMMANDS` | `dict[str, Callable[[list[str]], int]]` | Add top-level `benchlib <subcommand>` commands |
| `WORKLOAD_ALIASES` | `dict[str, str]` (`{"alias": "class-id"}`) | Map additional workload names to canonical class IDs (for example, older local records) |
| `VERSION_ALIASES` | `dict[tuple[str, str], str]` (`{(class_id, old_ver): ver}`) | Map alternative recorded version strings for `compare` |
| `CORPUS_ALIASES` | `dict[str, str]` (`{"alias": "corpus-id"}`) | Map additional corpus IDs and on-disk corpus directory names |
| `FILL_RESCORE_REASONS` | `Iterable[str]` | Invalid-cell reasons whose stored reply `--fill-from` re-scores instead of resampling |
| `SECRET_PATH_PATTERNS` | `Iterable[str]` | Extra regex patterns for secret files dropped by `benchlib corpus specmix` |
| `SPECMIX_PROVIDER` | `str` | Default `--provider` filter for `benchlib corpus specmix build` |
| `RULER_DEFAULT_SET` | `str` | Default frozen RULER set loaded by the `ruler` scorer |
| `add_fidelity_commands` | `fn(subparsers)` | Add subcommands to `benchlib fidelity` (attach handler via `set_defaults(plugin_run=fn)`) |

---

## Target adapter interface

A target module exports:

```python
def open_target(*, model=None, host=None, lease_token=None,
                url=None, out_dir=None, **options):
    ...
```

`open_target` returns an unacquired target object. Both `benchlib run` and `benchlib.run_workload` rely on the target being acquired before execution (`acquire()` if present) and closed afterward (`close()` in a `finally` block).

The target contract is defined by two `typing.Protocol` classes in `benchlib.adapters.base`: **`Target`** (standard serving workloads) and **`DirectEngineTarget`** (workloads requiring direct engine HTTP access). Because they are structural protocols, adapters do not need to inherit from them:

| Member | Required | Responsibility |
|---|---|---|
| `name`, `model`, `host_id`, `engine` | Yes | Identity metadata (`engine` is an `EngineIdentity`) |
| `send(cell, sample_plan) -> Sample` | Yes | Execute one request and attach timings plus `timing_source` |
| `clear_cache() -> dict` | Yes | Isolate cache state before a cold cell and return an honest receipt |
| `engagement_receipt(cell) -> dict` | Yes | Return server-side evidence of active features for the cell |
| `settings_receipt() -> tuple[dict \| None, str]` | Recommended | Return `(settings_dict, source_label)` describing server launch flags |
| `contention_receipt() -> ContentionReceipt \| None` | Recommended | Sample hardware contention during a repetition window |
| `cache_state_slack` | If block-aligned | Uncached token slack allowed on a full warm-prefix hit |
| `engine_url() -> str` | For `sparkdash` | Direct OpenAI base URL of the inference engine |
| `raw_post(path, body)`, `timed(fn)` | For `correctness`, evals | Direct HTTP requests and serial server-side timing wrapper |
| `check_concurrency(levels)` | Optional | Pre-flight validation before running concurrent lanes |

For OpenAI-compatible servers behind a proxy or lease manager, subclassing `benchlib.adapters.openai.OpenAITarget` is the fastest starting point. For a different single-engine HTTP server, build on `benchlib.adapters.base.HttpTarget` (URL/key resolution, injectable transport, secret redaction, JSON helpers) and `benchlib.adapters.chat` (request body builders, usage counts, reply parsing).

Workloads read their parameters from `benchlib.RunOptions`; custom CLI flags registered via `add_run_arguments` reach your target through `target_options(args)`.
