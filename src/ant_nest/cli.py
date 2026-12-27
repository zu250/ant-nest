"""Command line interface for ANT NEST.

Commands:
  * ``doctor`` - check configuration, runtime directories and pricing file;
  * ``run "<goal>"`` - run the goal end to end and export final.md;
  * ``resume <goal_id>`` - resume a paused/interrupted goal, optionally adding budget;
  * ``status [goal_id]`` - show goal status, budgets and task progress;
  * ``cancel <goal_id>`` - cancel a paused or running goal;
  * ``export <goal_id>`` - export a goal report (Markdown or JSON);
  * ``perf <goal_id>`` - show the local performance ledger without model calls;
  * ``version`` - show the package version.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Literal, Sequence, TextIO

from dotenv import dotenv_values
from pydantic import ValidationError

from ant_nest import __version__
from ant_nest.budget import BudgetManager
from ant_nest.config import Settings, load_settings
from ant_nest.core import NestEngine, RunResult
from ant_nest.core.control import cancel_goal
from ant_nest.core.progress import ProgressEvent
from ant_nest.errors import AntNestError, ConfigError, OutputParseError, ProviderError
from ant_nest.logging_setup import setup_logging
from ant_nest.performance import build_performance_report, format_performance_report
from ant_nest.plugins import PluginManager
from ant_nest.providers import DeepSeekProvider, LLMGateway, OllamaProvider
from ant_nest.providers.queues import ModelRequestGate
from ant_nest.providers.router import ModelRouter
from ant_nest.queen import Queen
from ant_nest.resources import ResourceGuard
from ant_nest.schemas import ExecutionMode, Goal, GoalCreate, GoalStatus, LLMCallRecord, RouteTier
from ant_nest.storage import (
    ArtifactRepository,
    Database,
    GoalRepository,
    LLMCallRepository,
    TaskRepository,
)
from ant_nest.workers import WorkerExecutor

CheckLevel = Literal["PASS", "WARN", "FAIL"]
_PRICE_KEYS = ("input_cache_hit", "input_cache_miss", "output")


@dataclass(frozen=True)
class CheckResult:
    level: CheckLevel
    name: str
    detail: str


def _check_runtime_dirs(settings: Settings) -> CheckResult:
    probe = settings.logs_dir / f".write-test-{os.getpid()}"
    try:
        settings.ensure_runtime_dirs()
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
    except (OSError, ConfigError) as exc:
        return CheckResult("FAIL", "运行时目录", f"不可写: {exc}")
    return CheckResult("PASS", "运行时目录", f"{settings.data_dir} 可创建、可写入")


def _check_pricing_file(settings: Settings) -> CheckResult:
    path = settings.pricing_file
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return CheckResult("FAIL", "定价配置", f"文件不存在: {path}")
    except (OSError, json.JSONDecodeError) as exc:
        return CheckResult("FAIL", "定价配置", f"无法读取或解析 {path}: {exc}")

    if not isinstance(data, dict) or data.get("schema_version") != 1:
        return CheckResult("FAIL", "定价配置", "结构不合法：schema_version 必须为 1")
    models = data.get("models")
    if not isinstance(models, dict) or not models:
        return CheckResult("FAIL", "定价配置", "结构不合法：models 必须是非空对象")
    for model_name, model in models.items():
        if not isinstance(model, dict):
            return CheckResult("FAIL", "定价配置", f"模型 {model_name} 的价格必须是对象")
        for key in _PRICE_KEYS:
            entry = model.get(key)
            if not isinstance(entry, dict) or not {"peak", "off_peak"} <= set(entry):
                return CheckResult(
                    "FAIL", "定价配置", f"模型 {model_name} 的 {key} 缺少 peak/off_peak"
                )
            for label in ("peak", "off_peak"):
                try:
                    value = Decimal(str(entry[label]))
                except (InvalidOperation, ValueError):
                    return CheckResult(
                        "FAIL", "定价配置", f"模型 {model_name} 的 {key}.{label} 不是合法数字"
                    )
                if not value.is_finite() or value < 0:
                    return CheckResult(
                        "FAIL", "定价配置", f"模型 {model_name} 的 {key}.{label} 必须是非负数"
                    )
    return CheckResult("PASS", "定价配置", f"{path} 合法（{len(models)} 个云端模型）")


def _check_deepseek_secret(settings: Settings) -> CheckResult:
    needs_key = (
        settings.queen_provider == "deepseek"
        or settings.cloud_worker_provider == "deepseek"
    )
    if not needs_key:
        return CheckResult(
            "PASS",
            "DEEPSEEK_API_KEY",
            "当前 Provider 配置无需 DeepSeek Key"
            f"（queen={settings.queen_provider}, cloud_worker={settings.cloud_worker_provider}）",
        )
    if settings.has_deepseek_key:
        return CheckResult("PASS", "DEEPSEEK_API_KEY", "已设置（值不会显示）")
    return CheckResult(
        "WARN", "DEEPSEEK_API_KEY", "未设置；真实调用蚁后前必须在环境变量或本地 .env 中配置"
    )


def _check_ollama_models(settings: Settings) -> CheckResult:
    local_models = [
        (label, model)
        for label, model in (
            ("small", settings.ollama_model_small),
            ("strong", settings.ollama_model_strong),
        )
        if model is not None
    ]
    if not local_models:
        return CheckResult(
            "WARN", "Ollama 本地模型",
            "未配置 ANT_OLLAMA_MODEL_SMALL / ANT_OLLAMA_MODEL_STRONG；"
            "真实运行时只能回退到云端工蚁（若目标允许）",
        )
    detail = ", ".join(f"{label}={model}" for label, model in local_models)
    return CheckResult(
        "PASS", "Ollama 本地模型", f"已配置 {detail}（运行时会检查连通性与模型是否存在）"
    )


def _check_runtime_policy(settings: Settings) -> CheckResult:
    budget = (
        "不设美元上限"
        if settings.default_budget_usd == 0
        else f"默认预算 ${settings.default_budget_usd}"
    )
    detail = (
        f"routing={settings.routing_mode}, workers={settings.max_workers}"
        f"（本地 {settings.max_local_workers}/云端 {settings.max_cloud_workers}），"
        f"{budget}，最多 {settings.max_tasks} 个任务"
    )
    return CheckResult("PASS", "运行策略", detail)


def _format_validation_error(exc: ValidationError) -> str:
    """Format field locations and messages without echoing input values."""
    lines: list[str] = []
    for error in exc.errors():
        location = ".".join(str(part) for part in error.get("loc", ())) or "<root>"
        message = str(error.get("msg", "invalid value"))
        lines.append(f"  - {location}: {message}")
    return "\n".join(lines)


def run_doctor(settings: Settings, *, stream: TextIO | None = None) -> int:
    """Run configuration checks and print ``[PASS]/[WARN]/[FAIL]`` lines."""
    out = stream if stream is not None else sys.stdout
    checks: list[CheckResult] = [
        CheckResult("PASS", "Python", f"{sys.version.split()[0]}（需要 >= 3.11）"),
        _check_runtime_dirs(settings),
        _check_pricing_file(settings),
        _check_deepseek_secret(settings),
        _check_ollama_models(settings),
        _check_runtime_policy(settings),
    ]
    for check in checks:
        print(f"[{check.level}] {check.name}: {check.detail}", file=out)
    passed = sum(1 for check in checks if check.level == "PASS")
    warned = sum(1 for check in checks if check.level == "WARN")
    failed = sum(1 for check in checks if check.level == "FAIL")
    print(f"检查完成：PASS={passed}，WARN={warned}，FAIL={failed}", file=out)
    if failed:
        print("存在失败项，请先修复后再继续。", file=out)
        return 1
    if warned:
        print("配置骨架可用；WARN 项会在真实运行前需要补齐。", file=out)
    return 0


# ------------------------------------------------------------------ runtime assembly
def _require_provider_keys(settings: Settings) -> None:
    if (
        settings.queen_provider == "deepseek"
        or settings.cloud_worker_provider == "deepseek"
    ):
        settings.require_deepseek_api_key()


def _build_provider(name: str, settings: Settings, plugin_manager: PluginManager) -> Any:
    if name == "deepseek":
        return DeepSeekProvider.from_settings(settings)
    if name == "ollama":
        return OllamaProvider.from_settings(settings)
    return plugin_manager.create_provider(name, settings)


class _Runtime:
    def __init__(
        self,
        *,
        engine: NestEngine,
        llm_calls: LLMCallRepository,
        queen_gateway: LLMGateway,
        cloud_gateway: LLMGateway,
        local_gateway: LLMGateway | None = None,
        ollama_provider: OllamaProvider | None = None,
        resource_guard: ResourceGuard | None = None,
        settings: Settings | None = None,
        small_model: str | None = None,
        strong_model: str | None = None,
    ) -> None:
        self.engine = engine
        self.llm_calls = llm_calls
        self._queen_gateway = queen_gateway
        self._cloud_gateway = cloud_gateway
        self._local_gateway = local_gateway
        self._ollama_provider = ollama_provider
        self._resource_guard = resource_guard
        self._settings = settings
        self._small_model = small_model
        self._strong_model = strong_model
        self._warmup_task: asyncio.Task[None] | None = None

    async def start_local_warmup(
        self, settings: Settings, goal_create: GoalCreate | None = None
    ) -> None:
        """Optionally preload the preferred local model in the background."""
        if self._ollama_provider is None or self._resource_guard is None:
            return
        if not self._small_model and not self._strong_model:
            return
        if goal_create is not None:
            probe = Goal(
                prompt=goal_create.prompt,
                title=goal_create.resolved_title(),
                constraints=goal_create.constraints,
                acceptance_criteria=goal_create.acceptance_criteria,
            )
            if self.engine._can_use_direct_fast_path(probe):
                return
        if self._warmup_task is not None and not self._warmup_task.done():
            return
        if self._small_model:
            model, tier = self._small_model, RouteTier.LOCAL_SMALL
        else:
            assert self._strong_model is not None
            model, tier = self._strong_model, RouteTier.LOCAL_STRONG
        decision = await self._resource_guard.check(tier)
        if not decision.allowed:
            self._ollama_provider.set_keep_alive(settings.ollama_keep_alive_low_memory)
            return
        if not settings.ollama_warmup_enabled:
            return
        self._warmup_task = asyncio.create_task(
            self._warm_model(model, settings), name="ant-nest-local-warmup"
        )

    async def _warm_model(self, model: str, settings: Settings) -> None:
        assert self._ollama_provider is not None
        try:
            await self._ollama_provider.preload(
                model,
                keep_alive=settings.ollama_keep_alive,
                timeout_seconds=settings.ollama_warmup_timeout_seconds,
            )
        except Exception as exc:  # noqa: BLE001 - warmup must never fail a goal
            print(f"[WARN] 本地模型预热失败（{model}）：{exc}", file=sys.stderr)

    async def aclose(self) -> None:
        if self._warmup_task is not None:
            await asyncio.gather(self._warmup_task, return_exceptions=True)
        closed: set[int] = set()
        for gateway in (self._queen_gateway, self._cloud_gateway, self._local_gateway):
            if gateway is not None and id(gateway) not in closed:
                closed.add(id(gateway))
                await gateway.aclose()
        if self._local_gateway is None and self._ollama_provider is not None:
            await self._ollama_provider.aclose()
        if self._resource_guard is not None:
            await self._resource_guard.aclose()


class _ProgressPrinter:
    """Opt-in terminal renderer; status/partials go to stderr, answer deltas stdout."""

    def __init__(self, out: TextIO | None = None, err: TextIO | None = None) -> None:
        self._out = out if out is not None else sys.stdout
        self._err = err if err is not None else sys.stderr
        self._answer_open = False

    def finish(self) -> None:
        if self._answer_open:
            self._out.write("\n")
            self._out.flush()
            self._answer_open = False

    async def __call__(self, event: ProgressEvent) -> None:
        if event.kind == "status":
            if self._answer_open:
                self.finish()
            print(f"[{event.status.value}] {event.text}", file=self._err, flush=True)
            return
        if event.kind == "partial":
            if self._answer_open:
                self.finish()
            print(
                f"\n[阶段性成果] {event.title or '已验收任务'}（已通过验收，非最终答案）",
                file=self._out,
            )
            self._out.write(event.text.rstrip() + "\n")
            self._out.flush()
            return
        if event.kind == "delta":
            if not self._answer_open:
                self._out.write("\n--- 最终答案（流式生成中） ---\n")
                self._answer_open = True
            self._out.write(event.text)
            self._out.flush()


def _use_stream_output(args: argparse.Namespace, settings: Settings) -> bool:
    requested = getattr(args, "stream", None)
    if requested is not None:
        return bool(requested)
    return settings.streaming_enabled and sys.stdout.isatty()


def _normalize_model_name(name: str) -> str:
    value = name.strip()
    return value[: -len(":latest")] if value.endswith(":latest") else value


async def _open_runtime(
    settings: Settings, db: Database, *, progress: _ProgressPrinter | None = None
) -> _Runtime:
    plugin_manager = PluginManager.from_settings(settings)
    llm_calls = LLMCallRepository(db)
    budget_manager = BudgetManager(settings, db)
    queen_provider = _build_provider(settings.queen_provider, settings, plugin_manager)
    request_gate = ModelRequestGate.from_settings(settings)
    queen_gateway = LLMGateway.from_settings(
        settings, queen_provider, llm_calls=llm_calls, meter=budget_manager,
        request_gate=request_gate,
    )
    if settings.cloud_worker_provider == settings.queen_provider:
        cloud_gateway = queen_gateway
    else:
        cloud_provider = _build_provider(
            settings.cloud_worker_provider, settings, plugin_manager
        )
        cloud_gateway = LLMGateway.from_settings(
            settings, cloud_provider, llm_calls=llm_calls, meter=budget_manager,
            request_gate=request_gate,
        )
    small_model: str | None = None
    strong_model: str | None = None
    ollama_provider: OllamaProvider | None = None
    local_gateway: LLMGateway | None = None
    if settings.ollama_model_small or settings.ollama_model_strong:
        ollama_provider = OllamaProvider.from_settings(settings)
        try:
            installed_models = await ollama_provider.list_models()
        except (ProviderError, OutputParseError) as exc:
            print(f"[WARN] 无法读取 Ollama 模型列表，本次不使用本地工蚁：{exc}", file=sys.stderr)
            installed_models = []
        installed: set[str] = set()
        for info in installed_models:
            installed.add(_normalize_model_name(info.name))
            if info.model:
                installed.add(_normalize_model_name(info.model))
        for label, configured in (
            ("小模型", settings.ollama_model_small),
            ("强模型", settings.ollama_model_strong),
        ):
            if not configured:
                continue
            if _normalize_model_name(configured) in installed:
                if label == "小模型":
                    small_model = configured
                else:
                    strong_model = configured
            else:
                print(
                    f"[WARN] 本地{label}未安装：{configured}（请执行 ollama pull，或检查模型名）",
                    file=sys.stderr,
                )
        if small_model or strong_model:
            local_gateway = LLMGateway.from_settings(
                settings, ollama_provider, llm_calls=llm_calls, meter=budget_manager,
                request_gate=request_gate,
            )
        else:
            await ollama_provider.aclose()
            ollama_provider = None
    router = ModelRouter(
        settings,
        cloud_gateway=cloud_gateway,
        local_gateway=local_gateway,
        local_small_model=small_model,
        local_strong_model=strong_model,
    )
    resource_guard = (
        ResourceGuard(
            settings,
            loaded_models=(
                ollama_provider.list_loaded_models if ollama_provider is not None else None
            ),
        )
        if local_gateway is not None
        else None
    )
    engine = NestEngine(
        settings=settings,
        db=db,
        queen=Queen(queen_gateway, settings),
        worker_executor=WorkerExecutor(settings, plugin_manager=plugin_manager),
        router=router,
        resource_guard=resource_guard,
        plugin_manager=plugin_manager,
        progress=progress,
    )
    return _Runtime(
        engine=engine,
        llm_calls=llm_calls,
        queen_gateway=queen_gateway,
        cloud_gateway=cloud_gateway,
        local_gateway=local_gateway,
        ollama_provider=ollama_provider,
        resource_guard=resource_guard,
        settings=settings,
        small_model=small_model,
        strong_model=strong_model,
    )


def _print_result(result: RunResult, records: Sequence[LLMCallRecord]) -> int:
    goal = result.goal
    total_tokens = sum(record.usage.total_tokens for record in records)
    total_cost = sum((record.cost.total_cost_usd for record in records), Decimal("0"))
    if goal.status is GoalStatus.COMPLETED:
        print(f"目标完成：{goal.title}")
        print(f"目标 ID：{goal.id}")
        print(f"任务：{result.completed_tasks}/{result.task_count} 完成")
        print(f"最终交付物：{result.final_path}")
        print(
            f"LLM 调用：{len(records)} 次，总 Token：{total_tokens}，"
            f"已记账成本：${total_cost}"
        )
        return 0
    if goal.status is GoalStatus.PAUSED:
        print(f"目标已暂停：{goal.title}")
        print(f"目标 ID：{goal.id}")
        print(f"暂停原因：{goal.pause_reason or goal.error_message or '预算不足'}")
        print(f"任务：{result.completed_tasks}/{result.task_count} 完成")
        print(f"LLM 调用：{len(records)} 次，总 Token：{total_tokens}，已记账成本：${total_cost}")
        print(f"继续运行：python -m ant_nest resume {goal.id} --add-budget-usd 1.00")
        return 2
    print(f"目标失败：{goal.title}", file=sys.stderr)
    print(f"目标 ID：{goal.id}", file=sys.stderr)
    print(
        f"任务：{result.completed_tasks}/{result.task_count} 完成，{result.failed_tasks} 失败",
        file=sys.stderr,
    )
    print(f"原因：{goal.error_message or goal.error_code}", file=sys.stderr)
    return 1


# ------------------------------------------------------------------ commands
async def _run_goal(settings: Settings, args: argparse.Namespace) -> int:
    setup_logging(settings)
    try:
        _require_provider_keys(settings)
    except ConfigError as exc:
        print(f"无法启动：{exc}", file=sys.stderr)
        return 1
    settings.ensure_runtime_dirs()
    db = Database(settings.db_path)
    runtime: _Runtime | None = None
    renderer = _ProgressPrinter() if _use_stream_output(args, settings) else None
    try:
        await db.initialize()
        runtime = await _open_runtime(settings, db, progress=renderer)
        goal_create = GoalCreate(
            prompt=args.prompt,
            budget_usd=args.budget_usd,
            token_budget=args.token_budget,
            allow_cloud_workers=False if args.no_cloud_workers else None,
            execution_mode=getattr(args, "mode", None),
            api_call_budget=getattr(args, "api_call_budget", None),
        )
        await runtime.start_local_warmup(settings, goal_create)
        result = await runtime.engine.run_goal(goal_create)
        records = await runtime.llm_calls.list_by_goal(result.goal.id)
        if renderer is not None:
            renderer.finish()
        return _print_result(result, records)
    finally:
        if runtime is not None:
            await runtime.aclose()
        await db.close()


async def _resume_goal_command(settings: Settings, args: argparse.Namespace) -> int:
    db = Database(settings.db_path)
    runtime: _Runtime | None = None
    renderer = _ProgressPrinter() if _use_stream_output(args, settings) else None
    try:
        await db.initialize()
        existing = await GoalRepository(db).get(args.goal_id)
        if existing is None:
            print(f"目标不存在：{args.goal_id}", file=sys.stderr)
            return 1
        if existing.is_terminal:
            print(f"目标已处于终态：{existing.status.value}，无需恢复。")
            return 0 if existing.status is GoalStatus.COMPLETED else 1
        setup_logging(settings)
        try:
            _require_provider_keys(settings)
        except ConfigError as exc:
            print(f"无法启动：{exc}", file=sys.stderr)
            return 1
        settings.ensure_runtime_dirs()
        runtime = await _open_runtime(settings, db, progress=renderer)
        await runtime.start_local_warmup(settings)
        result = await runtime.engine.resume_goal(
            args.goal_id,
            add_budget_usd=args.add_budget_usd if args.add_budget_usd is not None else Decimal("0"),
            add_budget_tokens=args.add_budget_tokens if args.add_budget_tokens is not None else 0,
            set_budget_usd=Decimal("0") if args.usd_unlimited else None,
            set_token_budget=0 if args.tokens_unlimited else None,
            add_api_calls=getattr(args, "add_api_calls", 0) or 0,
            set_api_call_budget=0 if getattr(args, "api_calls_unlimited", False) else None,
        )
        records = await runtime.llm_calls.list_by_goal(result.goal.id)
        if renderer is not None:
            renderer.finish()
        return _print_result(result, records)
    finally:
        if runtime is not None:
            await runtime.aclose()
        await db.close()


async def _status_command(settings: Settings, goal_id: str | None, limit: int) -> int:
    db = Database(settings.db_path)
    try:
        await db.initialize()
        goals_repo = GoalRepository(db)
        if goal_id is None:
            goals = await goals_repo.list(limit=limit)
            if not goals:
                print("暂无目标。")
                return 0
            print("最近目标：")
            for goal in goals:
                print(f"{goal.id}  {goal.status.value:<10}  {goal.title}")
            return 0
        goal = await goals_repo.get(goal_id)
        if goal is None:
            print(f"目标不存在：{goal_id}", file=sys.stderr)
            return 1
        tasks = await TaskRepository(db).list_by_goal(goal_id)
        print(f"目标：{goal.title}")
        print(f"ID：{goal.id}")
        print(f"状态：{goal.status.value}")
        if goal.pause_reason:
            print(f"暂停原因：{goal.pause_reason}")
        if goal.error_message or goal.error_code:
            print(f"错误：[{goal.error_code or '-'}] {goal.error_message or ''}")
        try:
            state = await BudgetManager(settings, db).budget_state(goal.id)
        except ConfigError as exc:
            state = None
            print(f"预算信息不可用：{exc}")
        if state is not None:
            remaining_usd = "不限" if state.remaining_usd is None else f"${state.remaining_usd}"
            remaining_tokens = "不限" if state.remaining_tokens is None else str(state.remaining_tokens)
            print(
                f"美元预算：${state.budget_usd}（0=不限）；已花费 ${state.spent_usd}；"
                f"活动预留 ${state.reserved_usd}；剩余 {remaining_usd}"
            )
            print(
                f"Token 预算：{state.token_budget}（0=不限）；已用 {state.spent_tokens}；"
                f"活动预留 {state.reserved_tokens}；剩余 {remaining_tokens}"
            )
        if tasks:
            counts: dict[str, int] = {}
            for task in tasks:
                counts[task.status.value] = counts.get(task.status.value, 0) + 1
            summary = ", ".join(f"{key}={value}" for key, value in sorted(counts.items()))
            print(f"任务：{len(tasks)} 个（{summary}）")
        else:
            print("任务：0 个")
        final_path = settings.outputs_dir / goal.id / "final.md"
        if final_path.is_file():
            print(f"最终交付物：{final_path}")
        return 0
    finally:
        await db.close()


async def _cancel_command(settings: Settings, goal_id: str) -> int:
    db = Database(settings.db_path)
    try:
        await db.initialize()
        goal = await GoalRepository(db).get(goal_id)
        if goal is None:
            print(f"目标不存在：{goal_id}", file=sys.stderr)
            return 1
        if goal.is_terminal:
            print(f"目标已处于终态：{goal.status.value}，无需取消。")
            return 0
        was_active = goal.status in {
            GoalStatus.PLANNING, GoalStatus.RUNNING, GoalStatus.FINALIZING
        }
        cancelled = await cancel_goal(db, goal_id)
        print(f"目标已取消：{cancelled.title}（{cancelled.id}）")
        if was_active:
            print("若引擎仍在运行，它会在下一次调度检查时停止并清理活动调用。")
        return 0
    finally:
        await db.close()


def _format_report_time(value: Any) -> str:
    return value.isoformat() if value is not None else "-"


def _report_cell(value: Any) -> str:
    text = str(value if value is not None else "-")
    return text.replace("|", "\\|").replace("\n", " ")[:200]


def _build_json_report(
    goal: Any, budget_state: Any, tasks: Sequence[Any], artifacts: Sequence[Any],
    final: Any, records: Sequence[Any],
) -> dict[str, Any]:
    return {
        "goal": goal.model_dump(mode="json"),
        "budget": budget_state.model_dump(mode="json") if budget_state is not None else None,
        "final_artifact": final.model_dump(mode="json") if final is not None else None,
        "tasks": [task.model_dump(mode="json") for task in tasks],
        "artifacts": [item.model_dump(mode="json", exclude={"content"}) for item in artifacts],
        "llm_calls": [record.model_dump(mode="json") for record in records],
    }


def _build_markdown_report(
    goal: Any, budget_state: Any, tasks: Sequence[Any], artifacts: Sequence[Any],
    final: Any, records: Sequence[Any],
) -> str:
    total_tokens = sum(record.usage.total_tokens for record in records)
    total_cost = sum((record.cost.total_cost_usd for record in records), Decimal("0"))
    lines = [
        "# ANT NEST 目标报告",
        "",
        "## 基本信息",
        f"- 标题：{goal.title}",
        f"- 目标 ID：{goal.id}",
        f"- 状态：{goal.status.value}",
        f"- 创建时间：{_format_report_time(goal.created_at)}",
        f"- 更新时间：{_format_report_time(goal.updated_at)}",
        f"- 完成时间：{_format_report_time(goal.finished_at)}",
    ]
    if goal.pause_reason:
        lines.append(f"- 暂停原因：{goal.pause_reason}")
    if goal.error_code or goal.error_message:
        lines.append(f"- 错误：[{goal.error_code or '-'}] {goal.error_message or ''}")
    lines += ["", "## 最终交付物", ""]
    lines.append(final.content if final is not None else "（尚未生成最终交付物）")
    lines += ["", "## 任务", ""]
    if tasks:
        lines += ["| 标识 | 标题 | 状态 | 尝试 | 输出格式 |", "| --- | --- | --- | --- | --- |"]
        for task in tasks:
            lines.append(
                f"| {_report_cell(task.plan_key or task.id)} | {_report_cell(task.title)} | "
                f"{task.status.value} | {task.attempts}/{task.max_attempts} | {task.output_format.value} |"
            )
    else:
        lines.append("（无任务）")
    lines += ["", "## 预算与用量", ""]
    if budget_state is not None:
        usd_remaining = "不限" if budget_state.remaining_usd is None else f"${budget_state.remaining_usd}"
        token_remaining = "不限" if budget_state.remaining_tokens is None else str(budget_state.remaining_tokens)
        lines += [
            f"- 美元预算：${budget_state.budget_usd}（0=不限）；已花费 ${budget_state.spent_usd}；"
            f"活动预留 ${budget_state.reserved_usd}；剩余 {usd_remaining}",
            f"- Token 预算：{budget_state.token_budget}（0=不限）；已用 {budget_state.spent_tokens}；"
            f"活动预留 {budget_state.reserved_tokens}；剩余 {token_remaining}",
        ]
    else:
        lines.append("- 预算信息不可用（定价文件无效或缺失）")
    lines += [
        f"- LLM 调用次数：{len(records)}",
        f"- 总 Token：{total_tokens}",
        f"- 已记账成本：${total_cost}",
        "",
        "## 产物统计",
        "",
    ]
    counts: dict[str, int] = {}
    for item in artifacts:
        counts[item.status.value] = counts.get(item.status.value, 0) + 1
    lines.append("- " + "；".join(f"{key}={value}" for key, value in sorted(counts.items())) if counts else "（无产物）")
    lines.append("")
    return "\n".join(lines)


async def _export_command(settings: Settings, args: argparse.Namespace) -> int:
    db = Database(settings.db_path)
    try:
        await db.initialize()
        goal = await GoalRepository(db).get(args.goal_id)
        if goal is None:
            print(f"目标不存在：{args.goal_id}", file=sys.stderr)
            return 1
        task_repo = TaskRepository(db)
        artifact_repo = ArtifactRepository(db)
        llm_calls = LLMCallRepository(db)
        tasks = await task_repo.list_by_goal(goal.id)
        artifacts = await artifact_repo.list_by_goal(goal.id)
        final = await artifact_repo.get_final(goal.id)
        records = await llm_calls.list_by_goal(goal.id)
        try:
            budget_state = await BudgetManager(settings, db).budget_state(goal.id)
        except ConfigError:
            budget_state = None
        if args.format == "json":
            report = _build_json_report(goal, budget_state, tasks, artifacts, final, records)
            text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        else:
            text = _build_markdown_report(goal, budget_state, tasks, artifacts, final, records)
        if args.output == "-":
            sys.stdout.write(text)
            return 0
        extension = "json" if args.format == "json" else "md"
        output_path = (
            Path(args.output)
            if args.output
            else settings.data_dir / "exports" / f"{goal.id}.{extension}"
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text, encoding="utf-8")
        print(f"已导出：{output_path}")
        return 0
    finally:
        await db.close()


async def _perf_command(settings: Settings, goal_id: str, as_json: bool) -> int:
    db = Database(settings.db_path)
    try:
        await db.initialize()
        goal = await GoalRepository(db).get(goal_id)
        if goal is None:
            print(f"目标不存在：{goal_id}", file=sys.stderr)
            return 1
        records = await LLMCallRepository(db).list_by_goal(goal.id)
        report = build_performance_report(goal, records)
        if as_json:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            print(format_performance_report(report))
        return 0
    finally:
        await db.close()


# ------------------------------------------------------------------ CLI
def _non_negative_decimal(raw: str) -> Decimal:
    try:
        value = Decimal(raw)
    except InvalidOperation as exc:
        raise argparse.ArgumentTypeError("必须是合法数字") from exc
    if not value.is_finite() or value < 0:
        raise argparse.ArgumentTypeError("必须是非负有限数字")
    return value


def _non_negative_int(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("必须是整数") from exc
    if value < 0:
        raise argparse.ArgumentTypeError("必须是非负整数")
    return value


def _execution_mode_arg(raw: str) -> ExecutionMode:
    try:
        return ExecutionMode(raw.strip().lower())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("模式必须是 fast、balanced、deep 或 legacy") from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ant-nest",
        description="ANT NEST - 异步蚁群 AI 编排引擎",
    )
    parser.add_argument(
        "--env-file",
        default=".env",
        metavar="PATH",
        help="dotenv 文件路径（默认 .env；环境变量始终优先）",
    )
    parser.add_argument("--version", action="version", version=f"ant-nest {__version__}")
    subparsers = parser.add_subparsers(dest="command", metavar="<command>")
    subparsers.add_parser("doctor", help="检查环境、配置与运行时目录")
    run_parser = subparsers.add_parser("run", help="运行一个目标：规划 -> 执行 -> 验收 -> 最终交付")
    run_parser.add_argument("prompt", help="要完成的用户目标描述")
    run_parser.add_argument(
        "--budget-usd", type=_non_negative_decimal, metavar="USD",
        help="本次目标美元预算（0=不限；默认取 ANT_DEFAULT_BUDGET_USD）",
    )
    run_parser.add_argument(
        "--token-budget", type=_non_negative_int, metavar="N",
        help="本次目标 Token 预算（0=不限；默认取 ANT_DEFAULT_TOKEN_BUDGET）",
    )
    run_parser.add_argument(
        "--no-cloud-workers", action="store_true", help="本次目标禁止云端工蚁，只使用本地模型",
    )
    run_parser.add_argument(
        "--stream", action=argparse.BooleanOptionalAction, default=None,
        help="流式输出最终答案与阶段状态；--no-stream 关闭（默认仅在交互终端自动开启）",
    )
    run_parser.add_argument(
        "--mode", type=_execution_mode_arg, default=None,
        help="执行模式：fast / balanced / deep / legacy（默认取 ANT_EXECUTION_MODE）",
    )
    run_parser.add_argument(
        "--api-call-budget", type=_non_negative_int, default=None, metavar="N",
        help="本目标云端 API 尝试次数硬上限（0=不限；默认按模式）",
    )
    resume_parser = subparsers.add_parser("resume", help="恢复暂停或中断的目标")
    resume_parser.add_argument("goal_id", help="目标 ID")
    usd_group = resume_parser.add_mutually_exclusive_group()
    usd_group.add_argument("--add-budget-usd", type=_non_negative_decimal, metavar="USD", help="追加美元预算")
    usd_group.add_argument("--usd-unlimited", action="store_true", help="取消美元预算上限")
    token_group = resume_parser.add_mutually_exclusive_group()
    token_group.add_argument("--add-budget-tokens", type=_non_negative_int, metavar="N", help="追加 Token 预算")
    token_group.add_argument("--tokens-unlimited", action="store_true", help="取消 Token 预算上限")
    resume_parser.add_argument(
        "--stream", action=argparse.BooleanOptionalAction, default=None,
        help="流式输出最终答案与阶段状态；--no-stream 关闭（默认仅在交互终端自动开启）",
    )
    api_calls_group = resume_parser.add_mutually_exclusive_group()
    api_calls_group.add_argument(
        "--add-api-calls", type=_non_negative_int, metavar="N", default=0,
        help="用户明确追加云端 API 尝试次数预算",
    )
    api_calls_group.add_argument(
        "--api-calls-unlimited", action="store_true",
        help="用户明确取消本目标的云端 API 调用次数上限",
    )
    status_parser = subparsers.add_parser("status", help="查看目标状态、预算与任务进度")
    status_parser.add_argument("goal_id", nargs="?", help="目标 ID；省略时列出最近目标")
    status_parser.add_argument("--limit", type=_non_negative_int, default=10, help="列出最近目标的数量")
    cancel_parser = subparsers.add_parser("cancel", help="取消暂停或运行中的目标")
    cancel_parser.add_argument("goal_id", help="目标 ID")
    export_parser = subparsers.add_parser("export", help="导出目标报告（Markdown 或 JSON）")
    export_parser.add_argument("goal_id", help="目标 ID")
    export_parser.add_argument("--format", choices=["md", "json"], default="md", help="报告格式（默认 md）")
    export_parser.add_argument(
        "--output", "-o", help="输出文件路径；使用 - 输出到标准输出；省略时写入 data/exports/<goal_id>.<ext>",
    )
    perf_parser = subparsers.add_parser("perf", help="查看目标性能账本（不调用模型）")
    perf_parser.add_argument("goal_id", help="目标 ID")
    perf_parser.add_argument("--json", action="store_true", help="以 JSON 输出")
    usage_parser = subparsers.add_parser("usage", help="按用途/Provider 查看 API Token 统计（不调用模型）")
    usage_parser.add_argument("goal_id", help="目标 ID")
    usage_parser.add_argument("--json", action="store_true", help="以 JSON 输出")
    subparsers.add_parser("version", help="显示版本")
    return parser


def _load_dotenv_defaults(env_file: str) -> None:
    """Export .env values as process env defaults for plugin code.

    Existing process environment variables always win. This lets plugins that
    need their own ``ANT_PLUGIN_*`` settings read them from the same .env file
    as the core CLI, without adding plugin-specific fields to Settings.
    """
    path = Path(env_file)
    if not path.is_file():
        return
    try:
        values = dotenv_values(path, interpolate=False)
    except (OSError, ValueError):
        return
    for key, value in values.items():
        if value is not None and key not in os.environ:
            os.environ[key] = value


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 0
    if args.command == "version":
        print(f"ant-nest {__version__}")
        return 0

    env_file = args.env_file
    if env_file != ".env" and not Path(env_file).is_file():
        print(f"错误：指定的环境文件不存在：{env_file}", file=sys.stderr)
        return 1

    try:
        settings = load_settings(env_file=env_file)
    except ValidationError as exc:
        print("配置校验失败：", file=sys.stderr)
        print(_format_validation_error(exc), file=sys.stderr)
        return 1
    except ConfigError as exc:
        print(f"配置错误：{exc}", file=sys.stderr)
        return 1

    _load_dotenv_defaults(env_file)

    if args.command == "doctor":
        return run_doctor(settings)
    if args.command in {"run", "resume", "status", "cancel", "export", "perf", "usage"}:
        try:
            if args.command == "run":
                return asyncio.run(_run_goal(settings, args))
            if args.command == "resume":
                return asyncio.run(_resume_goal_command(settings, args))
            if args.command == "status":
                return asyncio.run(_status_command(settings, args.goal_id, args.limit))
            if args.command == "export":
                return asyncio.run(_export_command(settings, args))
            if args.command in {"perf", "usage"}:
                return asyncio.run(_perf_command(settings, args.goal_id, args.json))
            return asyncio.run(_cancel_command(settings, args.goal_id))
        except KeyboardInterrupt:
            print("\n已中断。", file=sys.stderr)
            return 130
        except AntNestError as exc:
            print(f"运行失败：{exc}", file=sys.stderr)
            return 1

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
