# ANT NEST V0.3 — DeepSeek 云端调用只读审计

审计基线：`6bf2de9`（v0.2 代码 + 性能守卫），只读检查，未修改运行代码。

## 1. 全部云端调用入口

### 1.1 唯一内置 DeepSeek HTTP 出口

| 代码位置 | 用途 | 说明 |
|---|---|---|
| `src/ant_nest/providers/deepseek.py:274` | DeepSeek `/chat/completions` 非流式 | `DeepSeekProvider.complete()`，一次网络尝试 |
| `src/ant_nest/providers/deepseek.py:326` | DeepSeek SSE 流式 | `complete_stream()`，一次网络尝试；只有请求 `on_delta` 时由网关选择 |
| `src/ant_nest/providers/gateway.py:240-243` | 统一调用分发 | `LLMGateway.complete()` 根据是否有 `on_delta` 调 `complete()` 或 `complete_stream()` |
| `src/ant_nest/cli.py:208-214` | Provider 构造 | 只有 `queen_provider=deepseek` 或 `cloud_worker_provider=deepseek` 时构造 DeepSeek |

项目没有 `chat.completions.create` / `responses.create`（这是 Python 原生项目，不使用 OpenAI SDK）。没有第二个绕过网关的 DeepSeek 出口。

### 1.2 所有生产调用链（都经过 LLMGateway）

| 调用方 | purpose 标签 | 代码位置 | 触发条件 |
|---|---|---|---|
| 蚁后初始规划 | `queen_plan` | `queen/queen.py:99-149` → `_complete_structured` `:321-375` → `gateway.complete` `:349` | 目标还没有计划；最多 `1+plan_repair_attempts` 次结构化尝试 |
| 规划 JSON 修复 | `queen_plan_repair` | `queen/queen.py:140,349-374` | 规划 JSON/Schema 无效后的修复；与初始规划合计 `1+plan_repair_attempts` 次 |
| 验收初始/修复 | `queen_review` | `queen/queen.py:151-202` → `_complete_structured` `:336-375` | **每个工蚁草稿都会调用**；包括所有任务和失败重试；同样复用 `plan_repair_attempts` 做契约修复 |
| 最终综合 | `queen_synthesize` | `queen/queen.py:204-257` → `gateway.complete` `:244` | 所有任务收尾时调用；engine 只在“单任务单成果”时跳过 |
| 快速直答 | `queen_synthesize`（复用了同标签） | `queen/queen.py:259-296` → `gateway.complete` `:283` | `engine._can_use_direct_fast_path()` 为真；每个简单目标 1 次 |
| 云端工蚁 | `worker_execute` | `workers/executor.py:424-447`；工具循环 `:460-560` | 当路由选择 `CLOUD`（`router.py:118-157`）：`local_first` 本地不可用/忙碌时回退、`hybrid_complex_cloud` 超过阈值、`cloud_only_workers` |
| 云端工蚁工具循环 | `worker_execute`（同标签） | `workers/executor.py:459-560` | 云端工蚁每多一轮工具调用就多一次模型请求，受 `tool_max_steps`、`tool_max_calls_per_run` 限制 |

### 1.3 其他封装/插件

| 位置 | 是否调用 DeepSeek | 说明 |
|---|---|---|
| `plugins/openai_compatible.py:253` | 间接可能 | 通用 OpenAI 兼容插件；若配置为 DeepSeek 兼容端点，则云端调用走同一个 `LLMGateway`；`performance.py` 只按 `provider == "deepseek"` 统计，会漏算这类云端 Provider |
| `src/ant_nest/benchmark.py:72,90` | 否 | 只直连本地 Ollama `/api/generate`、`/api/chat`；不经过 LLMGateway，也不产生 DeepSeek 调用 |
| `scripts/perf_benchmark.py` | 间接通过 CLI | 只启动 CLI 子进程和读 SQLite，不直接请求 DeepSeek |
| `dsh-plugin/index.js:81` | 否 | 只 `execFile` 启动 CLI；插件没有直接 HTTP 调用 |
| `src/ant_nest/plugins/offline_demo.py` | 否 | 固定离线假 Provider（`offline_demo`），无网络 |

`performance.py:99`、`performance.py:132-135` 和测试/账单汇总只统计 `provider == "deepseek"`，因此插件式云端 Provider 的 Token 不会出现在 `ant_nest perf` 的云端合计中。V0.3 应改为按“本地/云端”能力分类，而不是硬编码 provider 名称。

## 2. 重试与放大链

| 层级 | 代码位置 | 上限 | 影响 |
|---|---|---:|---|
| HTTP/Provider 重试 | `providers/gateway.py:205-307`、`_can_retry:310-313`；`providers/deepseek.py` | `1 + provider_max_retries`，默认 3 | 每次真实网络尝试写一条 `llm_calls`，但都复用同一个 `purpose`，无法从 purpose 区分 retry |
| 结构化 JSON 修复 | `queen/queen.py:336`；`settings.plan_repair_attempts` 默认 1 | `1 + plan_repair_attempts` = 2 | **同用于规划与验收**；每轮都带完整上一轮 JSON（`queen.py:43` 上限 12,000 字符）重新发送；所以一次 review 可能变成 2 次计费调用 |
| 工蚁任务重试 | `core/engine.py:1149-1160`（`_handle_task_exception`）、`engine.py:1108-1126`（验收失败） | `max_task_attempts` 默认 3 | 每个失败重试都会重新调工蚁，并在通过后再次调 Queen review；review 契约修复还会叠乘 |
| 流式网络失败 | `providers/gateway.py:259-262` | 一旦已输出增量不重试 | 避免重复输出，但失败的 partial usage 没有记账 |
| 工具轮次 | `workers/executor.py:460-560`，`settings.tool_max_steps=4,tool_max_calls_per_run=8` | 有界 | 云端工蚁每轮都计一次 `worker_execute` 调用 |
| 无限重试 | 全部路径 | 未发现无限循环 | 所有循环都有上界；但默认 3 次任务尝试 × 最多 2 次 review × 最多 3 次网关尝试会显著放大账单 |

`settings.require_llm_review` 定义在 `config.py:148`，但代码中没有任何地方读取它；**所有非 cache-hit 草稿都强制走 DeepSeek review**。这是死配置，也是最大浪费点之一。

## 3. Token 浪费来源（带代码和实测）

1. **每次工蚁完成都调用蚁后**：`core/engine.py:949-955`（正常执行）与 `498-503`（恢复 VALIDATING）。`_contract_validation` 只检查 `output_format == json`（`:1041-1055`）；即使 JSON 校验通过仍无条件调用 Queen review。没有按风险、复杂度或本地确定性检查结果跳过。
2. **规划输出/思考 Token 很大**：`config.py:75-78` 默认 `queen_thinking=True, reasoning_effort=high`，`queen_max_tokens=32768`；`queen.py:103-144` 规划 prompt 里带完整 JSON Schema 和两条示例。候选版本 9 次固定任务中 6 次 `queen_plan`：输入 8,655，输出 22,536，其中 reasoning 15,773；规划本身不是主要输入，但占大量输出计费。
3. **把全部已验收成果送进综合**：`queen/prompts.py:18-21` 默认 `MAX_REVIEW_ARTIFACT_CHARS=80,000`、`MAX_UPSTREAM_CONTEXT_CHARS=20,000`、`MAX_SYNTHESIS_TOTAL_CHARS=120,000`、`MAX_SYNTHESIS_PER_ARTIFACT_CHARS=30,000`；`engine.py:328-353` 把全部 accepted artifacts 交给 `Queen.synthesize`；`prompts.py:227-293` 的 synthesis prompt 还重复每个任务的验收标准。已有 summary-first 只在 worker-to-worker 的 `_upstream_text` 中，**review 和 synthesis 没有使用摘要优先**。
4. **没有完整聊天历史，但有累积式修复上下文**：规划/验收/综合每次都重新构造 prompt，未发送完整历史；但 `_complete_structured` 在修复时把上一轮完整 JSON 作为 assistant 消息追加，且上限 12,000 字符（`queen.py:43,361-373`）。连续修复/工具轮次会累积。  
5. **完整 Python 日志**：未发现把 logger 或完整日志发给 DeepSeek。Worker 的 `upstream`、memory、validation_feedback 是业务内容；但工具结果 `worker/executor.py:555-560` 把插件返回的 `result.content` 原样塞进 TOOL message，没有长度上限——长工具结果可能变成额外输入。
6. **前缀缓存不稳定**：`prompts.py:94-137` 的规划 system prompt 把动态 `max_tasks` 和 `available_tools` 放在 system 中；`workers/executor.py:212-250` 把动态 `tool_names` 写进 system 规则；worker 的 `content` 在 system 后接 schema/示例。不同任务/配置改变前缀会使 DeepSeek prefix cache 失效。已有 usage 能读 `prompt_cache_hit_tokens`（`deepseek.py:71-102`），但 `performance.py` 只展示 cached 输入，没单独展示 `prompt_cache_hit/miss`、`prompt_tokens`、`completion_tokens`、`total_tokens`。
7. **简单任务仍可能进复杂蚁群**：`core/fast_path.py:40-77` 只有不超过 180 字、无换行/反引号/工具/约束、且命中 `_SIMPLE_START` 或以问号结尾的短问题才直答；很多“请整理一下 / 请写一份……”的普通任务不匹配，会进入规划 + 工蚁 + 每次 acceptance review。
8. **上下文/工件重复**：每个 task review 的 user prompt 都重复完整 goal prompt、目标和任务验收标准（`prompts.py:198-211`）；每个 task 的 worker prompt 也重复 goal 和 task 全部验收标准（`executor.py:270-290`）。这是必要的 control context 一部分，但可以压缩为固定摘要/引用。
9. **审查契约修复与规划共用配置**：`queen.py:336` 用 `1+plan_repair_attempts` 同时控制 `plan` 和 `review`；验收输出不符合 JSON 时最多额外多一次 DeepSeek 调用，不能按 review 单独关闭。
10. **故障/流式的用量漏记**：`gateway.py:244-258` 捕获任何异常后写失败记录而不带 `response.usage`；流式已经产出部分输出再超时/断开时，真实 API 已计费但账本 usage 为 0。`gateway.py:259-262` 不重试（策略正确），但需要显式记录 partial usage/不可得标记，否则成本统计偏小。

## 4. 现有账本的真实统计

### 4.1 本地 `data/ant_nest.db`（仅 `provider='deepseek'`，历史真实运行）

| 用途 | 次数 | 输入 Token | 缓存命中输入 | 输出 Token | 推理 Token | API 费用 |
|---|---:|---:|---:|---:|---:|---:|
| queen_plan | 7 | 9,661 | 7,680 | 6,421 | 4,962 | $0.014190 |
| queen_plan_repair | 1 | 1,678 | 1,280 | 445 | 227 | $0.001172 |
| queen_review | 10 | 10,622 | 6,244 | 1,456 | 0 | $0.001564 |
| queen_synthesize | 8 | 2,677 | 1,024 | 2,223 | 1,876 | $0.005515 |
| worker_execute（云端） | 2 | 1,484 | 384 | 239 | 0 | $0.000310 |
| **合计** | **28** | **26,122** | **16,512** | **10,784** | **7,065** | **$0.022750** |

对应 prompt_cache_miss_tokens = `26,122 - 16,512 = 9,610`；实际 prompt_tokens = 26,122；completion_tokens = 10,784；total_tokens = 36,906。  
注意：此库还包含 `offline_demo` 调用；上表已排除它，否则会把演示 Provider 误算成云 API。缓存命中输入必须包含在输入总量中，不能从实际 Token 中删掉。

### 4.2 V0.2 固定性能基准的 9 次运行（`.tmp/perf-suite/candidate-v0.2`，按 purpose 汇总）

| 用途 | 次数 | 输入 Token | 缓存命中输入 | 输出 Token | 推理 Token |
|---|---:|---:|---:|---:|---:|
| queen_plan | 6 | 8,655 | 8,448 | 22,536 | 15,773 |
| queen_review | 44 | 84,590 | 38,144 | 16,197 | 0 |
| queen_synthesize（含直答） | 7 | 10,352 | 640 | 6,417 | 0 |
| worker_execute（DeepSeek 云端） | 11 | 15,068 | 4,352 | 24,436 | 0 |
| worker_execute（Ollama 本地） | 33 | 46,835 | 16,044 | 17,899 | 0 |

候选的 `queen_review` 调用次数（44）远高于其他用途，输入合计 84,590；规划输出 22,536（其中 reasoning 15,773）；synthesis 的缓存命中只有 640/10,352，说明大段可变成果正文把前缀缓存收益摊薄。

## 5. V0.3 改造优先级（对应代码位置）

1. 增加网关级用量事件/归一化缓存统计与 provider 分类（`gateway.py`, `performance.py`, `schemas/usage.py`）；失败/流式 partial usage 标记不可得，不伪造 0。
2. 增加 hard API-call budget（按 goal + mode）：在 `BudgetManager.reserve()`（`budget/manager.py:136-218`）里按真实云端 attempt 预留调用名额；`LLMPurpose` 之外新增调用来源/重试序号/模式快照，防止隐藏调用；超预算抛出明确 `BudgetExceededError` 并暂停，不自动重试。
3. 让 `require_llm_review` 真正生效；引入 BALANCED/DEEP 的 Python-first 验收（Schema/JSON/代码 AST/结构/遗漏风险），只有风险或关键检查需要时才调 DeepSeek review；FAST 一调用直答。
4. 对规划设置模式化 thinking/task 上限，移动动态 `max_tasks`/`tool_names` 出 system prompt；减少修复回显 12,000 字符上限；输出结构化摘要。
5. Review/Synthesis 使用 summary-first + 引用，限制每个 artifact/总上下文；Python 合并已验收成果，避免多任务再调一次大型 synthesis；worker 上游预算/内存上下文按模式收紧。
6. 新默认模式保持旧行为可回退（legacy / execution_mode 显式选择），所有改动必须可由配置关闭。

## 6. 只读审计结论

当前 Token 成本不是由 DeepSeek 单一“主调用”造成，而是由 **每个任务一次 review × 修复尝试 × 任务重试 × 网关重试** 的放大结构、规划的高 reasoning 输出、以及把全部成果重复送给 review/synthesis 共同造成。V0.3 应先修调用结构（review 条件化、Python 验收/合并、预算硬上限），再改上下文预算和前缀稳定性。仅降低单体 prompt 字数不会解决调用次数放大问题。
