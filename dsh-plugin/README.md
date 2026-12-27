# 鱼群（dsh-plugin-ant-nest）

DSH Host-only bundle **鱼群 / Fish School** exposing the local [ANT NEST](../README.md) engine as model tools. The package name and all `ant_nest_*` tool names stay unchanged for compatibility.

## Tools

| Tool | Purpose |
|---|---|
| `ant_nest_setup` | First-run wizard: creates `.venv`, installs Python dependencies automatically, creates `.env` from the template, and checks for a DeepSeek key without exposing it |
| `ant_nest_run` | Run a goal to completion; defaults to `mode=fast`; optional `balanced`/`deep`/`legacy`, `budget_usd`, `token_budget`, `api_call_budget`, `no_cloud_workers` |
| `ant_nest_demo` | Run the offline fixed-response demo (`config/demo.env`); no API key or network |
| `ant_nest_status` | List recent goals or inspect one goal |
| `ant_nest_export` | Export a goal report as Markdown or JSON under `data/exports` |
| `ant_nest_resume` | Resume a paused goal, optionally adding USD/token/API-call budget or removing caps |
| `ant_nest_usage` | Show V0.3 token/cache/cost statistics for a goal without model calls |

Each call spawns the ANT NEST project's `.venv` Python with `-m ant_nest` in the project root. `ANT_LOG_TO_CONSOLE=false` and `PYTHONUTF8=1` are set for the child process; logs still go to `data/logs`.

## Requirements

- **Python 3.11+** on the machine (the plugin finds it, creates `.venv`, and installs dependencies on first use; `ANT_NEST_PYTHON`/config `pythonPath` can override the interpreter)
- **DeepSeek API Key** in `.env` for real goals (`ant_nest_demo` works without a key)
- **Ollama is optional**: if no local model is configured, workers automatically use DeepSeek cloud workers

## Install

Recommended: install the **repository root** (which contains this plugin plus the embedded Python engine):

- DSH **Plugins → Add plugin** → GitHub repository `https://github.com/zu250/ant-nest`
- or plugin manager `install_bundle` target `github:zu250/ant-nest`

Then call `ant_nest_setup`, fill `DEEPSEEK_API_KEY` in the `.env` path it reports, and call `ant_nest_run`. The first call may take a few minutes while Python dependencies are installed; later calls reuse `.venv`. Existing `.env` files are never overwritten.

Local checkout/development install is still supported: install the `dsh-plugin` directory with `install_bundle` or point at its parent repository. No npm dependencies are needed.

To point at another checkout, set `ANT_NEST_HOME` or configure:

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
- Real goals call paid DeepSeek APIs; use budget arguments. Ollama workers are optional; demo calls are free and synthetic.
