# ANT NEST

> 把一个目标，交给一支会协作的 AI 蚁群。

ANT NEST 是一个运行在 Windows 10/11 上的**本地优先、多模型任务编排引擎**。你给出一句自然语言目标，DeepSeek 蚁后负责分析、拆分任务和验收，Ollama 本地模型（或 DeepSeek 云端模型）作为工蚁动态并行执行；SQLite 持久化任务、工件、共享记忆和预算账本，最后交付可追溯的 Markdown 文件。

*ANT NEST is a local-first multi-model task orchestration engine for Windows: a DeepSeek queen plans, reviews and synthesizes while Ollama workers execute in parallel, with budgets, resumable tasks, validation and plugins.*

## 核心能力

- **自动规划**：蚁后把目标拆成带依赖关系的任务 DAG，并声明验收标准。
- **动态调度**：按任务复杂度、优先级、本地资源、并发上限选择本地小/强模型或 DeepSeek 云端工蚁。
- **本地优先**：Ollama 工蚁运行在本机 GPU；没有本地模型或资源不足时回退云端。
- **共享记忆与工件**：上游任务成果自动传给下游；经过验证的记忆进入共享记忆。
- **验收与重试**：合同校验 → 插件校验器 → 蚁后验收；不合格时带反馈重试，失败快速停止。
- **预算与用量**：每次模型调用前预留、后结算；美元/Token 双预算，超支暂停、补齐后恢复。
- **暂停 / 恢复 / 取消 / 导出**：SQLite 持久化状态，支持中断恢复与目标报告导出。
- **资源准入**：按 CPU、可用内存、空闲显存决定是否允许本地工蚁执行。
- **单引擎租约**：同一数据库同一时刻只允许一个引擎执行；带心跳续期与租约丢失保护。
- **插件系统**：工具、校验器、Provider 三类扩展点；仅显式启用并信任的插件会加载。
- **Windows 使用体验**：`start.bat` 一键启动、桌面快捷方式、每日定时目标、源码发布包构建脚本。

## 工作流程

```text
你的目标
   ↓
DeepSeek 蚁后：分析 → 生成带依赖的任务 DAG
   ↓
调度器：优先级 + 复杂度 + 本地/云端资源
   ├── Ollama 本地工蚁（优先）
   └── DeepSeek 云端工蚁（回退）
   ↓
工蚁输出结构化成果 → 工件传递 / 共享记忆
   ↓
合同校验 → 插件校验器 → 蚁后验收
   ↓（不通过则带反馈重试）
蚁后综合 → final.md + SQLite 账本 + 可导出的目标报告
```

## 环境要求

- Windows 10 22H2 或 Windows 11
- Python 3.11
- 必填：DeepSeek API Key（蚁后、验证者、综合仍使用 DeepSeek）
- 可选：Ollama 与本地模型（用于工蚁本地执行）
- 可选：NVIDIA GPU 与驱动（本地模型显存准入；也支持纯 CPU）

## 快速开始

### 方式一：在 DSH 安装鱼群（推荐，最少步骤）

DSH 用户只需准备 **Python 3.11+** 和 **DeepSeek API Key**。Ollama 不是必需项，未安装时会自动使用 DeepSeek 云端工蚁。

1. 在 DSH 的 **Plugins → Add plugin** 安装 GitHub 仓库根目录 `https://github.com/zu250/ant-nest`（或插件管理器执行 `install_bundle` 目标 `github:zu250/ant-nest`）。请安装**仓库根目录**，它会带上 Python 引擎和鱼群插件；不要只下载 `dsh-plugin` 子目录。
2. 在 DSH 调用 `ant_nest_setup`。首次调用会自动创建 `.venv`、安装 Python 依赖并从模板生成 `.env`，可能需要几分钟。
3. 按 `ant_nest_setup` 返回的路径打开 `.env`，填写 `DEEPSEEK_API_KEY=你的Key`，保存后再次调用 `ant_nest_setup`。
4. 直接调用 `ant_nest_run` 开始使用。默认 `mode=fast`（一次直答）；更复杂的任务可指定 `mode=balanced` 或 `mode=deep`。

> 首次安装 Python 依赖需要联网；不会覆盖已有 `.env`。若使用本地 Ollama，可继续看下文「接入 Ollama 本地工蚁（可选）」把它作为免费本地工蚁接入。

### 方式二：本地仓库一键启动（开发者）

```powershell
git clone https://github.com/zu250/ant-nest.git
cd ant-nest
```

```powershell
.\start.bat
```

首次运行会创建 `.venv`、安装依赖、从 `.env.example` 复制出 `.env` 并打开记事本，然后运行 `doctor` 并询问目标。在 `.env` 中填写：

```dotenv
DEEPSEEK_API_KEY=你的Key
```

保存后重新运行 `start.bat` 或直接：

```powershell
.\.venv\Scripts\python.exe -m ant_nest run "用三句话说明太阳能的优势"
```

> 请不要把 `.env` 或真实 Key 提交到仓库。`.env`、`.env.*`（`.env.example` 除外）和 `data/` 已在 `.gitignore` 中排除。

### 方式三：手动安装

```powershell
cd ant-nest
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
Copy-Item .env.example .env
notepad .env
.\.venv\Scripts\python.exe -m ant_nest doctor
.\.venv\Scripts\python.exe -m ant_nest run "用三句话说明太阳能的优势"
```

结果打印到控制台，最终交付物写入 `data\outputs\<goal_id>\final.md`。

## 离线演示（无需 API Key）

安装后想先验证完整流程，可以使用固定假响应的演示 Provider；不联网、不消耗模型费用：

```powershell
.\.venv\Scripts\python.exe -m ant_nest --env-file config\demo.env run "用三句话说明太阳能的优势"
```

`config/demo.env` 启用 `plugins/offline_demo.py`（provider=`offline_demo`）。交付物会明确标注“离线演示”，仅用于安装冒烟测试，不代表真实模型能力。真实使用请改回 `.env`。

## 接入 Ollama 本地工蚁（可选）

1. 安装 [Ollama for Windows](https://ollama.com/download/windows)。可选择自定义安装目录与模型目录：
   ```powershell
   $env:OLLAMA_MODELS = "E:\Ollama\models"
   ```
2. 拉取模型：
   ```powershell
   ollama pull qwen2.5:3b
   # 可选轻量模型
   ollama pull qwen2.5:1.5b
   ```
3. 在 `.env` 中配置：
   ```dotenv
   ANT_OLLAMA_BASE_URL=http://127.0.0.1:11434
   ANT_OLLAMA_MODEL_SMALL=qwen2.5:3b
   ANT_OLLAMA_MODEL_STRONG=qwen2.5:3b
   ANT_OLLAMA_NUM_CTX=4096
   ANT_MAX_LOCAL_WORKERS=1
   ```
4. 运行 `doctor` 确认 `[PASS] Ollama 本地模型`，然后正常 `run`。

在 4GB 显存（如 GTX 1650 Ti）、8GB 内存环境下，一个实测可用的保守配置是：

```dotenv
ANT_OLLAMA_MODEL_SMALL=qwen2.5:3b
ANT_OLLAMA_MODEL_STRONG=qwen2.5:3b
ANT_OLLAMA_MODEL_SMALL_VRAM_MB=256
ANT_OLLAMA_MODEL_STRONG_VRAM_MB=256
ANT_OLLAMA_MODEL_SMALL_RAM_MB=512
ANT_OLLAMA_MODEL_STRONG_RAM_MB=1024
ANT_OLLAMA_NUM_CTX=4096
ANT_MAX_LOCAL_WORKERS=1
ANT_MIN_AVAILABLE_RAM_MB=256
ANT_MIN_FREE_VRAM_MB=64
```

资源阈值应按机器实际显存/内存与并发调整。本地准入不通过且目标允许云端时，会自动回退 DeepSeek 云端工蚁。

### 性能相关配置

默认启用以下不增加模型调用的优化：

- 单任务快速交付：只有一个任务且唯一成果通过验收时，直接使用已验收成果作为最终交付物，不再额外调用一次蚁后综合。设置 `ANT_SINGLE_TASK_FAST_SYNTHESIS=false` 可恢复旧行为。
- 综合思考独立配置：最终综合默认不再使用规划阶段的高强度 thinking；可用 `ANT_QUEEN_SYNTHESIS_THINKING`、`ANT_QUEEN_SYNTHESIS_REASONING_EFFORT` 单独调整。
- 本地模型常驻：`ANT_OLLAMA_KEEP_ALIVE` 默认 `30m`，减少冷启动加载时间。该设置会占用显存/内存；不需要常驻时改成 `5m` 等较短值。
- 本地模型预热：普通目标启动时可在后台用空 prompt 的 `/api/generate` 轻量预热首选本地模型（不产生文本输出、不进入模型账本）；简单直答目标不预热。若资源检查不允许，跳过预热并把后续 `keep_alive` 降为 `ANT_OLLAMA_KEEP_ALIVE_LOW_MEMORY`（默认 `1m`）。资源检查会读取 Ollama `/api/ps`，对已加载模型不再重复计入其内存/显存需求。
- 验收与工蚁槽位解耦：工蚁推理结束后立即释放本地/云端槽位，验收在独立并发上限内进行（仍不超过 `ANT_MAX_WORKERS` 个验收并发）。下游任务仍在验收通过后才启动。
- 模型请求队列等待上限：`ANT_MODEL_QUEUE_WAIT_TIMEOUT_SECONDS` 默认 900 秒，超时返回 `model_queue_timeout`，不会无限等待；取消或失败会释放队列槽位。
- 共享记忆按内容精确去重后再注入工蚁上下文，并只保留最近 20 条互不重复的记忆。

查看某个目标的本地性能账本（只读 SQLite，不调用模型、不增加 Token）：

```powershell
python -m ant_nest perf <goal_id>
python -m ant_nest perf <goal_id> --json
```

当前性能账本汇总阶段耗时、各模型调用次数、云端 input/output/cached/reasoning Token，以及 Ollama 冷/热加载与 prompt/gen 计时。首次响应、工蚁排队和资源采样尚需后续持久化事件才能获得。

### 智能并行调度

- **DAG 就绪队列**：每个任务只在其直接依赖全部 `completed` 后才进入 READY；调度器在任一工蚁完成或释放槽位时立即被事件唤醒，不等待整批任务。依赖失败时会传播取消未开始的后续任务。
- **动态本地并发**：`AdaptiveConcurrency` 在 `ANT_MAX_LOCAL_WORKERS` 硬上限内，结合 CPU/内存/GPU 利用率/显存余量、模型是否已有计时样本（冷启动先只开 1 个槽）、最近一次本地耗时是否显著变慢以及 READY 等待数量动态决定有效并发。资源准入仍由 `ResourceGuard` 兜底；4GB 显存示例配置下有效并发仍为 1。若要允许同一本地模型超过 1 个并发请求，需同时提高 `ANT_MAX_LOCAL_WORKERS` 和 `ANT_MODEL_QUEUE_LOCAL_LIMIT`，并让自适应采样通过。
- **独立模型请求队列**：`ModelRequestGate` 为每个 `(provider, model)` 建立独立信号量，按 cloud（DeepSeek）/local（Ollama）/other 三类使用不同上限；规划、验收、综合、工蚁和插件 Provider 的所有模型请求都经过同一队列。队列等待发生在真正请求前，错误重试退避不占用队列槽。
- **快速路径**：`ANT_FAST_PATH_ENABLED=true` 时，短小、自包含、无工具/约束/文件等意图的简单问题由蚁后一次调用直接回答，不规划、不启动工蚁、不验收、不综合；分类器保守，不满足时自动走完整 DAG 流程。单任务已验收成果仍跳过综合（上一节）。
- **超时与部分交付**：每个工蚁尝试受 `ANT_TASK_TIMEOUT_SECONDS` 限制（0 关闭），超时进入原有有限重试；`ANT_ALLOW_PARTIAL_RESULTS=true` 时，一个分支永久失败只取消它的下游，独立分支继续，最终交付已验收部分并附未完成任务说明。默认仍保持原失败即停止语义。

Token 保护：调度仅改变调用时机，不改变工蚁上下文构成；仍只发送该任务的上游成果和去重后的共享记忆，不携带完整聊天历史。可用 `python -m ant_nest perf <goal_id>` 对照改动前后每阶段及每个任务的云端输入/输出 Token。

### 流式响应与实时状态

- DeepSeek（SSE）与 Ollama（NDJSON）都支持原生流式调用；现有非流式接口保持不变，不支持流式的插件 Provider 会自动回退为一次性返回。
- CLI 在交互终端默认开启流式显示；脚本/管道/DSH 插件默认保持原有输出。也可显式使用 `run "<目标>" --stream` 或 `--no-stream`；`ANT_STREAMING_ENABLED=false` 可关闭自动流式。
- 状态事件使用 `QUEUED → PLANNING → RUNNING → PARTIAL → REVIEWING → COMPLETED / FAILED`。状态与阶段成果输出到 stderr；最终答案增量输出到 stdout。
- 只有通过验收的工件会以 `[阶段性成果] ...（已通过验收，非最终答案）` 展示；最终答案只在蚁后收尾的流式文本中输出，`COMPLETED` 仅在最终工件写入后发出。简单问题可走快速直答，不经过规划/拆分；普通问题仍保留单任务短路径，复杂问题保留 DAG 与审核。
- 流式请求只在产生实际内容 token 时触发回调，不用无意义状态文字充当首响；流式输出中途失败不会自动重试，避免向用户重复输出半截内容。

### 上下文、共享记忆与结果缓存

- **任务隔离**：每次工蚁请求只包含当前目标/任务、直接依赖的已验收成果、最近去重后的共享记忆和本次验收反馈；不发送整段聊天历史。
- **摘要优先**：上游工件超过 `ANT_UPSTREAM_SMALL_CONTENT_CHARS`（默认 1200 字符）时，优先发送工蚁生成的 `summary`、Markdown 标题索引和有限摘录，不再复制整篇正文。默认每个工件最多 6000 字符、每个任务上游总计 16000 字符、共享记忆总计 8000 字符；均低于旧版上限，且可单独调整或关闭 `ANT_CONTEXT_SUMMARY_FIRST` 回退到旧拼接方式。
- **共享任务空间**：验收通过的工件会写入 `data/workspaces/<goal_id>/shared/artifacts/<artifact_id>.md` 及同名 `.json` 索引（摘要、sha256、标题索引）；大工件的工蚁上下文会附带该工作区相对路径。未启用文件时只使用数据库摘要。
- **结果缓存**：只缓存已经通过验收的 `WorkerOutput`。键由完整工蚁消息（目标、任务、上游内容、验证反馈）、模型 provider/model、工蚁提示词版本、输出格式、关键参数组成；共享记忆变化另存快照并校验兼容性，新增无关记忆会使缓存失配。相同/高度重复任务命中缓存时跳过工蚁调用和蚁后验收，但计划仍正常执行。
- **安全边界**：TTL 默认 3600 秒、最多 500 条；含 API Key、密码、令牌、私钥等敏感内容或“最新/实时/今天/新闻/天气/股价”等时效内容的上下文和结果不缓存。`ANT_TASK_CACHE_ENABLED=false` 可完全关闭缓存。

### V0.3 云端 API 成本控制

- 执行模式通过 `--mode fast|balanced|deep` 或 `ANT_EXECUTION_MODE` 选择；默认 `legacy` 保留旧调用结构，便于回滚和 A/B 对比。
- `FAST`：一次直接回答，不规划、不拆任务、不调用工蚁。`BALANCED`：不调用云端规划，先生成单个本地任务；Python 确定性质量门先审，只有代码/高风险任务才调用 Queen 审核；已验收成果由 Python 合并。`DEEP`：一次精简云端规划，本地工蚁执行，Python 质量门与合并，只对代码/高复杂度任务调用云端审核。
- 每个目标有独立的云端 API 尝试次数硬上限：`ANT_API_CALL_BUDGET_FAST=1`、`ANT_API_CALL_BUDGET_BALANCED=2`、`ANT_API_CALL_BUDGET_DEEP=3`（0=不限）。重试、规划修复和审核修复同样消耗名额；超限会 pause 并给出 `scope=api_calls`，不会偷偷多调。用户可用 `resume <goal_id> --add-api-calls N` 或 `--api-calls-unlimited` 明确加预算。
- 规划/验收/综合的上下文预算收紧（`ANT_REVIEW_MAX_ARTIFACT_CHARS`、`ANT_SYNTHESIS_MAX_TOTAL_CHARS` 等）；review/synthesis 使用摘要优先；修复回显和工具结果默认截断；规划与工蚁的 system prompt 保持静态，把动态任务/工具信息后置到 user message 以提高前缀缓存命中。
- `python -m ant_nest perf <goal_id>` / `usage <goal_id>` 展示按用途/Provider 的调用数、prompt cache hit/miss、输入/输出/总 Token 与实际美元费用；`llm_calls.attempt_no` 标记网关重试。
- 只读调用审计与真实代码位置见 `docs/API_CALL_AUDIT_V0.3.md`；五类固定任务对照报告见 `docs/V0.3_BENCHMARK_REPORT.md`。

## DSH 插件：鱼群

仓库中的 [`dsh-plugin/`](dsh-plugin/README.md) 是 **鱼群（Fish School）**：一个 Host-only DSH bundle。显示名为「鱼群」，使用原创蓝色鲸鱼群图标；包名 `dsh-plugin-ant-nest` 与 `ant_nest_*` 工具名保持不变。在当前 DSH 中提供以下工具：

| 工具 | 作用 |
|---|---|
| `ant_nest_setup` | 开箱即用向导：首次自动创建 `.venv`、安装依赖、生成 `.env` 并检测 DeepSeek Key；不读取/回显 Key |
| `ant_nest_run` | 运行一个目标并等待完成；默认 `mode=fast`，可传 `balanced`/`deep`/`legacy`、`budget_usd`、`token_budget`、`api_call_budget`、`no_cloud_workers` |
| `ant_nest_demo` | 运行固定假响应的离线演示（无需 API Key） |
| `ant_nest_status` | 查看最近目标或指定目标的状态、预算与任务 |
| `ant_nest_export` | 导出 Markdown/JSON 目标报告 |
| `ant_nest_resume` | 恢复暂停的目标，可追加或取消美元/Token/API 调用预算上限 |
| `ant_nest_usage` | 查看指定目标的 V0.3 Token、缓存命中/未命中、实际费用与本地调用统计 |

在 DSH 的 **Plugins → Add plugin** 中安装 GitHub 仓库根目录（或本地克隆后的项目根目录），即可同时获得 `ant_nest_*` 工具与 Python 引擎源码。首次调用自动准备 `.venv`；原先用 `install_bundle` 链接本地 `dsh-plugin` 子目录的方式仍保留兼容。本地仓库开发者也可以设置 `ANT_NEST_HOME` 或插件配置 `projectRoot` 指向其他 checkout。该插件只提供工具桥接，不包含额外页面。

## 常用命令

```powershell
python -m ant_nest doctor
python -m ant_nest run "<目标>" [--budget-usd USD] [--token-budget N] [--no-cloud-workers] [--stream] [--mode fast|balanced|deep] [--api-call-budget N]
python -m ant_nest status [goal_id] [--limit N]
python -m ant_nest resume <goal_id> [--add-budget-usd USD | --usd-unlimited] [--add-budget-tokens N | --tokens-unlimited] [--add-api-calls N | --api-calls-unlimited]
python -m ant_nest usage <goal_id> [--json]
python -m ant_nest cancel <goal_id>
python -m ant_nest export <goal_id> [--format md|json] [--output PATH|-]
python -m ant_nest perf <goal_id> [--json]
python -m ant_nest.benchmark --requests 6 --concurrency 1,2,3,4
python -m ant_nest version

# 离线演示
python -m ant_nest --env-file config\demo.env run "<目标>"
```

- 退出码：`0` 完成，`1` 失败/无法启动，`2` 预算暂停。
- 预算暂停后：`resume <goal_id> --add-budget-usd 1.00` 或 `--usd-unlimited`。
- 导出报告默认写入 `data\exports\<goal_id>.md`（或 `.json`），不需要 API Key。

## 配置摘要

基础配置示例见 [`.env.example`](.env.example)；新增调度与快速路径配置见下表。

| 配置 | 作用 |
|---|---|
| `DEEPSEEK_API_KEY` | DeepSeek Key（仅从环境或 `.env` 读取；不会写入日志/报告） |
| `DEEPSEEK_BASE_URL` | DeepSeek API 基地址，默认 `https://api.deepseek.com` |
| `ANT_DEFAULT_BUDGET_USD` / `ANT_DEFAULT_TOKEN_BUDGET` | 默认单目标预算；`0` 表示不限 |
| `ANT_ROUTING_MODE` | `local_first` / `hybrid_complex_cloud` / `local_only` / `cloud_only_workers` |
| `ANT_MAX_WORKERS` / `ANT_MAX_LOCAL_WORKERS` / `ANT_MAX_CLOUD_WORKERS` | 并发工蚁上限 |
| `ANT_OLLAMA_MODEL_SMALL` / `ANT_OLLAMA_MODEL_STRONG` | 本地小/强模型名 |
| `ANT_OLLAMA_NUM_CTX` | Ollama 上下文长度（默认 8192；4GB 显存建议 4096） |
| `ANT_OLLAMA_KEEP_ALIVE` | Ollama 模型空闲保留时间（默认 `30m`；减少冷启动加载） |
| `ANT_OLLAMA_KEEP_ALIVE_LOW_MEMORY` | 资源检查不通过时的模型保留时间（默认 `1m`） |
| `ANT_OLLAMA_WARMUP_ENABLED` / `ANT_OLLAMA_WARMUP_TIMEOUT_SECONDS` | 启动时后台预热本地模型与超时（默认开启 / 60 秒） |
| `ANT_SINGLE_TASK_FAST_SYNTHESIS` | 单任务验收通过后直接交付，跳过额外综合调用（默认 `true`） |
| `ANT_QUEEN_SYNTHESIS_THINKING` / `ANT_QUEEN_SYNTHESIS_REASONING_EFFORT` | 综合阶段独立的思考开关与强度（默认关闭） |
| `ANT_FAST_PATH_ENABLED` | 简单问题由蚁后单次直答（默认 `true`） |
| `ANT_FAST_PATH_MAX_PROMPT_CHARS` / `ANT_FAST_PATH_MAX_TOKENS` | 快速路径长度阈值与输出上限（默认 180 / 2048） |
| `ANT_STREAMING_ENABLED` | 交互终端自动流式输出开关（默认 `true`；`--stream`/`--no-stream` 可逐次覆盖） |
| `ANT_TASK_TIMEOUT_SECONDS` | 单次工蚁任务超时秒数，`0` 关闭（默认 900） |
| `ANT_ALLOW_PARTIAL_RESULTS` | 允许独立分支在部分任务失败后交付已验收部分（默认 `false`） |
| `ANT_ADAPTIVE_CONCURRENCY_ENABLED` / `ANT_GPU_HIGH_PERCENT` / `ANT_LOCAL_SLOWDOWN_RATIO` | 动态本地并发开关、GPU 利用率阈值、本地变慢倍率 |
| `ANT_MODEL_QUEUE_CLOUD_LIMIT` / `ANT_MODEL_QUEUE_LOCAL_LIMIT` / `ANT_MODEL_QUEUE_OTHER_LIMIT` | 每个云端/本地/其他模型的独立请求并发上限 |
| `ANT_MODEL_QUEUE_WAIT_TIMEOUT_SECONDS` | 模型请求队列最长等待秒数（默认 900） |
| `ANT_CONTEXT_SUMMARY_FIRST` | 大工件使用摘要 + 索引 + 摘录（默认 `true`） |
| `ANT_UPSTREAM_MAX_TOTAL_CHARS` / `ANT_UPSTREAM_PER_ARTIFACT_CHARS` / `ANT_UPSTREAM_SMALL_CONTENT_CHARS` | 上游上下文总/单工件/小工件阈值字符数（默认 16000 / 6000 / 1200） |
| `ANT_WORKER_MEMORY_MAX_CHARS` | 工蚁共享记忆长度预算（默认 8000 字符，保留最近去重记忆） |
| `ANT_SHARED_ARTIFACT_FILES_ENABLED` | 验收后写入共享工件文件与索引（默认 `true`） |
| `ANT_TASK_CACHE_ENABLED` / `ANT_TASK_CACHE_TTL_SECONDS` / `ANT_TASK_CACHE_MAX_ENTRIES` | 验收结果缓存开关、TTL 与容量（默认开启 / 3600 秒 / 500） |
| `ANT_ENGINE_LEASE_TTL_SECONDS` / `ANT_HEARTBEAT_INTERVAL_SECONDS` | 单引擎租约 TTL 与心跳续期间隔 |
| `ANT_ENABLED_PLUGINS` / `ANT_PLUGIN_DIRS` | 启用插件白名单与搜索目录（默认 []，不加载插件） |
| `ANT_QUEEN_PROVIDER` / `ANT_CLOUD_WORKER_PROVIDER` | 内置 `deepseek`/`ollama` 或 Provider 插件名 |

## 插件

仅显式列在 `ANT_ENABLED_PLUGINS` 中且位于 `ANT_PLUGIN_DIRS` 的插件会被加载。启用插件等于信任并执行它的 Python 代码；不要启用不可信插件。

| 示例插件 | 能力 | 作用 |
|---|---|---|
| `plugins/workspace_reader.py` | 工具 `read_workspace_file` | 工蚁读取 `data\workspaces\<goal_id>\` 内的相对路径文本文件（拒绝路径穿越/绝对路径，最多 20000 字节） |
| `plugins/placeholder_validator.py` | 校验器 `no_placeholders` | 拒绝交付物中的 `TODO`、`TBD`、`PLACEHOLDER`、`待补充`，触发重试 |
| `plugins/openai_compatible.py` | Provider `openai_compat` | 接入 OpenAI 兼容 `/chat/completions` 端点；配置 `ANT_PLUGIN_OPENAI_BASE_URL` 与可选 `ANT_PLUGIN_OPENAI_API_KEY` |
| `plugins/offline_demo.py` | Provider `offline_demo` | 固定假响应，仅用于离线安装冒烟测试 |

启用示例：

```dotenv
ANT_ENABLED_PLUGINS=["workspace_reader", "placeholder_validator"]
ANT_PLUGIN_DIRS=["plugins"]
```

工具调用受风险白名单（`ANT_ALLOWED_TOOL_RISKS`，默认仅 `read_only`）、超时、最大步数与调用次数限制；校验器超时/异常按拒绝处理（失败关闭见 `ANT_VALIDATOR_TIMEOUT_SECONDS`）。

## 数据与目录

```text
data/
├─ ant_nest.db            SQLite：目标、任务、运行、工件、记忆、账本、租约
├─ logs/                  JSON Lines 日志
├─ outputs/<goal_id>/     final.md
├─ exports/               目标报告（export）
└─ workspaces/<goal_id>/  工蚁工具可访问的工作区
```

`data/`、`.env`、`.tmp/` 和虚拟环境均不纳入版本控制。

## 项目结构

```text
src/ant_nest/
├─ core/        引擎、调度、恢复、取消、租约
├─ queen/       DeepSeek 蚁后：规划/验收/综合
├─ workers/     工蚁执行、工具循环、输出校验
├─ providers/   DeepSeek / Ollama / OpenAI 兼容示例 / 重试网关
├─ budget/      定价、预留与结算账本
├─ resources/   CPU/RAM/GPU 资源监控与准入
├─ plugins/     插件 API、加载、工具/校验器/Provider
├─ storage/     SQLite 仓库
├─ schemas/     Pydantic 契约
└─ cli.py       命令行入口
config/         价格表、离线演示配置
plugins/        可选示例插件
scripts/        Windows 启动、快捷方式、定时目标、发布包
tests/          自动测试
```

## 性能基准与回归守卫

固定任务在 `benchmarks/perf_tasks.json`（simple / medium / complex）。复现命令：

```powershell
# 用 v0.1.0 工作树或当前版本采集同一任务集
python scripts/perf_benchmark.py run --label baseline-v0.1.0 \
  --code-root .tmp/benchmark-v0.1.0 --repeats 3 --preload \
  --output data/benchmarks/baseline_v0.1.0.json
python scripts/perf_benchmark.py run --label candidate-v0.2 \
  --repeats 3 --preload --stream \
  --output data/benchmarks/candidate_v0.2.json

python scripts/perf_benchmark.py compare \
  --baseline data/benchmarks/baseline_v0.1.0.json \
  --candidate data/benchmarks/candidate_v0.2.json
```

守卫检查云端平均/P95 Token、云端调用次数、完成率；本地调用次数单独警告。基准报告包含 wall/TTFT、Token、调用次数、工蚁任务数/尝试数/最大并发、资源采样和最终答案。当前实测对照见 `benchmarks/results/`；未通过守卫的候选不能宣布升级成功。

## 测试

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## 安全与边界

- API Key 只放在环境变量或本机 `.env`；`.env` 不进入 Git/发布包，日志和报告不包含 Key。
- 插件是受信任的 Python 代码，没有沙箱；只启用来源可信的插件。
- 模型调用可能产生真实费用。默认美元预算为 `$2.00`；请按需调整 `--budget-usd`。
- 本机 4GB 显存环境下一次只常驻一个 3B 模型（`OLLAMA_MAX_LOADED_MODELS=1`）；本地资源不足会回退云端或等待。
- Ollama/DeepSeek 模型名、价格与上下文限制会随服务变化；预算与上下文参数请按实际账户和硬件调整。
- 本项目当前版本为 `0.4.0`；真实运行已验证 Windows 10 + GTX 1650 Ti 4GB + DeepSeek，其他硬件/服务需自行验证。

## 许可证

[MIT](LICENSE) © 2026 zu250
