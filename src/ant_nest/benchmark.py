"""Local Ollama concurrency benchmark (no cloud calls, no config mutation).

Run from the repository root:
    python -m ant_nest.benchmark --requests 6 --concurrency 1,2,3,4
"""

from __future__ import annotations

import argparse
import asyncio
import json
import platform
import time
from pathlib import Path
from typing import Any

import httpx
import psutil

from ant_nest.config import Settings, load_settings
from ant_nest.resources.monitor import ResourceMonitor
from ant_nest.schemas import Goal, OutputFormat, Task
from ant_nest.workers.executor import WORKER_OUTPUT_SCHEMA, build_worker_messages


def _percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * p / 100.0
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    fraction = position - low
    return ordered[low] + (ordered[high] - ordered[low]) * fraction


def _stats(values: list[float]) -> dict[str, float | None]:
    return {
        "mean": round(sum(values) / len(values), 1) if values else None,
        "p95": round(_percentile(values, 95), 1) if values else None,
    }


def _worker_payload(settings: Settings, *, model: str, num_ctx: int, num_predict: int, keep_alive: str) -> dict[str, Any]:
    goal = Goal(prompt="用三句话说明太阳能的优势", title="说明太阳能优势")
    task = Task(
        goal_id=goal.id,
        title="说明太阳能优势",
        description="用三句话说明太阳能的优势。",
        acceptance_criteria=["恰好三句话，分别说明优势"],
        output_format=OutputFormat.MARKDOWN,
    )
    messages = build_worker_messages(goal, task)
    return {
        "model": model,
        "messages": [
            {"role": message.role.value, "content": message.content} for message in messages
        ],
        "stream": True,
        "think": False,
        "format": WORKER_OUTPUT_SCHEMA,
        "keep_alive": keep_alive,
        "options": {"num_ctx": num_ctx, "num_predict": num_predict},
    }


async def _warm(client: httpx.AsyncClient, base_url: str, payload: dict[str, Any]) -> float:
    warm_payload = {"model": payload["model"], "stream": False, "keep_alive": payload["keep_alive"]}
    if "options" in payload:
        warm_payload["options"] = {"num_ctx": payload["options"]["num_ctx"]}
    started = time.perf_counter()
    response = await client.post(f"{base_url}/api/generate", json=warm_payload)
    response.raise_for_status()
    return time.perf_counter() - started


async def _one_request(
    client: httpx.AsyncClient,
    base_url: str,
    payload: dict[str, Any],
    semaphore: asyncio.Semaphore,
) -> dict[str, Any]:
    queued_at = time.perf_counter()
    await semaphore.acquire()
    request_started = time.perf_counter()
    first_token: float | None = None
    final: dict[str, Any] = {}
    error: str | None = None
    try:
        async with client.stream("POST", f"{base_url}/api/chat", json=payload) as response:
            if response.status_code < 200 or response.status_code >= 300:
                body = (await response.aread()).decode("utf-8", errors="replace")[:500]
                raise RuntimeError(f"HTTP {response.status_code}: {body}")
            async for line in response.aiter_lines():
                if not line.strip():
                    continue
                chunk = json.loads(line)
                if isinstance(chunk, dict):
                    message = chunk.get("message")
                    if isinstance(message, dict) and (message.get("content") or message.get("thinking")):
                        if first_token is None:
                            first_token = time.perf_counter() - request_started
                    if chunk.get("done"):
                        final = chunk
    except Exception as exc:  # noqa: BLE001 - benchmark keeps other requests going
        error = f"{type(exc).__name__}: {exc}"[:500]
    finally:
        semaphore.release()
    finished = time.perf_counter()
    return {
        "queue_s": request_started - queued_at,
        "latency_s": finished - request_started,
        "ttft_s": first_token,
        "prompt_eval_count": final.get("prompt_eval_count"),
        "eval_count": final.get("eval_count"),
        "load_duration_ns": final.get("load_duration"),
        "error": error,
    }


def _resource_summary(samples: list[Any]) -> dict[str, float | None]:
    if not samples:
        return {}
    cpu = [float(sample.cpu_percent) for sample in samples]
    ram = [float(sample.available_ram_mb) for sample in samples]
    gpu_util = [
        float(sample.gpu_utilization_percent)
        for sample in samples
        if sample.gpu_utilization_percent is not None
    ]
    vram_used = [
        float(sample.gpu_total_vram_mb - sample.gpu_free_vram_mb)
        for sample in samples
        if sample.gpu_total_vram_mb is not None and sample.gpu_free_vram_mb is not None
    ]
    vram_free = [
        float(sample.gpu_free_vram_mb)
        for sample in samples
        if sample.gpu_free_vram_mb is not None
    ]
    return {
        "samples": len(samples),
        "cpu_percent_mean": round(sum(cpu) / len(cpu), 1),
        "cpu_percent_max": round(max(cpu), 1),
        "available_ram_mb_min": round(min(ram), 1),
        "gpu_util_percent_mean": round(sum(gpu_util) / len(gpu_util), 1) if gpu_util else None,
        "gpu_util_percent_max": round(max(gpu_util), 1) if gpu_util else None,
        "vram_used_mb_max": round(max(vram_used), 1) if vram_used else None,
        "vram_free_mb_min": round(min(vram_free), 1) if vram_free else None,
    }


async def run_benchmark(
    settings: Settings,
    *,
    model: str,
    concurrency: list[int],
    requests: int,
    num_predict: int,
    output: Path | None,
) -> dict[str, Any]:
    base_url = settings.ollama_base_url.rstrip("/")
    payload = _worker_payload(
        settings,
        model=model,
        num_ctx=settings.ollama_num_ctx,
        num_predict=num_predict,
        keep_alive=settings.ollama_keep_alive,
    )
    monitor = ResourceMonitor(settings)
    memory = psutil.virtual_memory()
    initial_snapshot = await monitor.sample()
    hardware = {
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "cpu_logical": psutil.cpu_count(),
        "cpu_physical": psutil.cpu_count(logical=False),
        "ram_total_mb": round(memory.total / 1_048_576),
        "gpu_name": initial_snapshot.gpu_name,
        "gpu_total_vram_mb": initial_snapshot.gpu_total_vram_mb,
    }
    limits = httpx.Limits(max_connections=max(concurrency) + 2, max_keepalive_connections=max(concurrency) + 2)
    report: dict[str, Any] = {
        "hardware": hardware,
        "config": {
            "base_url": base_url,
            "model": model,
            "num_ctx": settings.ollama_num_ctx,
            "keep_alive": settings.ollama_keep_alive,
            "num_predict": num_predict,
            "requests_per_level": requests,
            "prompt": "real WorkerExecutor prompt with WorkerOutput JSON schema",
        },
        "levels": [],
    }
    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(300.0, connect=10.0), limits=limits
        ) as client:
            report["warmup_s"] = round(await _warm(client, base_url, payload), 3)
            for level in concurrency:
                samples: list[Any] = [await monitor.sample()]
                stop = asyncio.Event()

                async def sample_loop() -> None:
                    while not stop.is_set():
                        try:
                            samples.append(await monitor.sample())
                        except Exception:
                            pass
                        try:
                            await asyncio.wait_for(stop.wait(), timeout=0.25)
                        except TimeoutError:
                            pass

                sampler = asyncio.create_task(sample_loop())
                semaphore = asyncio.Semaphore(level)
                started = time.perf_counter()
                rows = await asyncio.gather(
                    *[
                        _one_request(client, base_url, payload, semaphore)
                        for _ in range(requests)
                    ]
                )
                wall_s = time.perf_counter() - started
                stop.set()
                await sampler
                samples.append(await monitor.sample())
                errors = sum(1 for row in rows if row["error"])
                report["levels"].append({
                    "concurrency": level,
                    "requests": requests,
                    "wall_s": round(wall_s, 2),
                    "errors": errors,
                    "queue_ms": _stats([row["queue_s"] * 1000 for row in rows]),
                    "latency_ms": _stats([row["latency_s"] * 1000 for row in rows]),
                    "ttft_ms": _stats([row["ttft_s"] * 1000 for row in rows if row["ttft_s"] is not None]),
                    "prompt_eval_tokens": _stats([float(row["prompt_eval_count"]) for row in rows if row["prompt_eval_count"] is not None]),
                    "eval_tokens": _stats([float(row["eval_count"]) for row in rows if row["eval_count"] is not None]),
                    "resources": _resource_summary(samples),
                    "errors_detail": [row["error"] for row in rows if row["error"]],
                })
                print(
                    f"c={level} wall={wall_s:.2f}s latency_avg={report['levels'][-1]['latency_ms']['mean']}ms "
                    f"ttft_avg={report['levels'][-1]['ttft_ms']['mean']}ms errors={errors}",
                    flush=True,
                )
    finally:
        await monitor.aclose()
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        report["output_path"] = str(output)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ANT NEST local Ollama concurrency benchmark")
    parser.add_argument("--model", default=None)
    parser.add_argument("--requests", type=int, default=6)
    parser.add_argument("--concurrency", default="1,2,3,4")
    parser.add_argument("--num-predict", type=int, default=None)
    parser.add_argument("--output", default="data/benchmarks/local_worker_benchmark.json")
    args = parser.parse_args(argv)
    settings = load_settings(".env")
    model = args.model or settings.ollama_model_small or settings.ollama_model_strong
    if not model:
        print("未配置本地模型：请设置 ANT_OLLAMA_MODEL_SMALL 或传入 --model")
        return 2
    concurrency = [int(item.strip()) for item in args.concurrency.split(",") if item.strip()]
    if any(level < 1 for level in concurrency) or args.requests < 1:
        print("并发数与请求数必须为正整数")
        return 2
    output = Path(args.output) if args.output else None
    asyncio.run(
        run_benchmark(
            settings,
            model=model,
            concurrency=concurrency,
            requests=args.requests,
            num_predict=args.num_predict or settings.ollama_max_output_tokens,
            output=output,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
