# 鱼群（dsh-plugin-ant-nest）

DSH Host-only bundle **鱼群 / Fish School** exposing the local [ANT NEST](../README.md) engine as model tools. The package name and all `ant_nest_*` tool names stay unchanged for compatibility.

## Tools

| Tool | Purpose |
|---|---|
| `ant_nest_run` | Run a goal to completion; optional `mode` (`fast`/`balanced`/`deep`/`legacy`), `budget_usd`, `token_budget`, `api_call_budget`, `no_cloud_workers` |
| `ant_nest_demo` | Run the offline fixed-response demo (`config/demo.env`); no API key or network |
| `ant_nest_status` | List recent goals or inspect one goal |
| `ant_nest_export` | Export a goal report as Markdown or JSON under `data/exports` |
| `ant_nest_resume` | Resume a paused goal, optionally adding USD/token/API-call budget or removing caps |
| `ant_nest_usage` | Show V0.3 token/cache/cost statistics for a goal without model calls |

Each call spawns the ANT NEST project's `.venv` Python with `-m ant_nest` in the project root. `ANT_LOG_TO_CONSOLE=false` and `PYTHONUTF8=1` are set for the child process; logs still go to `data/logs`.

## Requirements

- The ANT NEST repository with dependencies installed in `.venv` (or `ANT_NEST_PYTHON`/config `pythonPath`)
- A real goal also needs a configured `.env` (DeepSeek key and/or Ollama). `ant_nest_demo` works without a key.

## Install

From this checkout, install the local directory with the DSH plugin manager (`install_bundle`) or **Plugins → Add plugin** and select this `dsh-plugin` directory. The bundle is local (`private`) and has no npm dependencies.

Configuration is optional because a linked local install finds the repository one level up. To point at another checkout, set `ANT_NEST_HOME` or configure:

```yaml
- id: ant-nest-dsh
  name: dsh-plugin-ant-nest
  config:
    projectRoot: E:\path\to\ant-nest
    # pythonPath: E:\path\to\ant-nest\.venv\Scripts\python.exe
    # timeoutMs: 1800000
```

## Limitations

- `ant_nest_run` and `ant_nest_resume` wait for the CLI to finish. A long multi-task goal can keep the tool call open; the default limit is 30 minutes. Use `ant_nest_status` to check a goal while another process is running.
- The plugin only bridges the local CLI. It does not expose a visual page or a progress stream.
- One ANT NEST engine per database can run at a time (engine lease); a second concurrent run is rejected by ANT NEST.
- Real goals call paid DeepSeek APIs and local Ollama; use budget arguments. Demo calls are free and synthetic.
