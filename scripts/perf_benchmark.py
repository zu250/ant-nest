"""Run the fixed performance suite for one code version and compare reports.

The benchmark uses the same prompts, models and hardware for both versions.
It never writes to an existing data directory: every run gets a fresh
``ANT_DATA_DIR`` under ``.tmp/perf-suite``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.request
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import psutil

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ant_nest.perf_guard import evaluate_regression, summarize_runs  # noqa: E402


def _load_tasks(path: Path) -> list[dict[str, Any]]:
    return list(json.loads(path.read_text(encoding="utf-8"))["tasks"])


def _preload(ollama_url: str, model: str) -> float:
    payload = json.dumps({
        "model": model, "stream": False, "keep_alive": "30m",
        "options": {"num_ctx": 4096},
    }).encode("utf-8")
    request = urllib.request.Request(
        ollama_url.rstrip("/") + "/api/generate", data=payload,
        headers={"Content-Type": "application/json"}, method="POST",
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=180) as response:
        response.read()
    return time.perf_counter() - started


def _unload(ollama_url: str, model: str) -> None:
    """Best-effort request to evict the model before a cold-start repeat."""
    payload = json.dumps({
        "model": model, "prompt": "", "stream": False, "keep_alive": 0,
    }).encode("utf-8")
    request = urllib.request.Request(
        ollama_url.rstrip("/") + "/api/generate", data=payload,
        headers={"Content-Type": "application/json"}, method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            response.read()
    except Exception:
        pass


def _read_stream(stream: Any, start: float) -> tuple[bytearray, float | None]:
    data = bytearray()
    first: float | None = None
    try:
        while True:
            chunk = os.read(stream.fileno(), 4096)
            if not chunk:
                break
            if first is None:
                first = time.perf_counter() - start
            data.extend(chunk)
    finally:
        stream.close()
    return data, first


def _reader(stream: Any, start: float, box: dict[str, Any]) -> None:
    data, first = _read_stream(stream, start)
    box["data"] = data
    box["first"] = first


def _resource_summary(samples: list[dict[str, float | None]]) -> dict[str, Any]:
    if not samples:
        return {"samples": 0}
    def values(key: str) -> list[float]:
        return [float(sample[key]) for sample in samples if sample.get(key) is not None]
    cpu = values("cpu_percent"); ram = values("ram_available_mb")
    gpu = values("gpu_util_percent"); used = values("vram_used_mb"); free = values("vram_free_mb")
    return {
        "samples": len(samples),
        "cpu_percent_mean": round(sum(cpu) / len(cpu), 1) if cpu else None,
        "cpu_percent_max": round(max(cpu), 1) if cpu else None,
        "ram_available_min_mb": round(min(ram), 1) if ram else None,
        "ram_available_mean_mb": round(sum(ram) / len(ram), 1) if ram else None,
        "gpu_util_mean": round(sum(gpu) / len(gpu), 1) if gpu else None,
        "gpu_util_max": round(max(gpu), 1) if gpu else None,
        "vram_used_max_mb": round(max(used), 1) if used else None,
        "vram_free_min_mb": round(min(free), 1) if free else None,
    }


def _sample_loop(proc: subprocess.Popen[bytes], stop: threading.Event, samples: list[dict[str, Any]]) -> None:
    try:
        import pynvml
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        nvml_ok = True
    except Exception:
        pynvml = None  # type: ignore[assignment]
        handle = None
        nvml_ok = False
    psutil.cpu_percent(interval=None)
    while not stop.is_set() and proc.poll() is None:
        sample: dict[str, Any] = {}
        try:
            sample["cpu_percent"] = psutil.cpu_percent(interval=None)
            sample["ram_available_mb"] = psutil.virtual_memory().available / 1_048_576
        except Exception:
            pass
        if nvml_ok:
            try:
                mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                sample["vram_used_mb"] = (mem.total - mem.free) / 1_048_576
                sample["vram_free_mb"] = mem.free / 1_048_576
                rates = pynvml.nvmlDeviceGetUtilizationRates(handle)
                sample["gpu_util_percent"] = float(rates.gpu)
            except Exception:
                pass
        samples.append(sample)
        time.sleep(0.25)
    if nvml_ok:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass


def _max_concurrency(rows: list[sqlite3.Row]) -> int:
    events: list[tuple[str, int]] = []
    for row in rows:
        start = row["started_at"]
        end = row["finished_at"] or start
        events.append((start, 1))
        events.append((end, -1))
    events.sort(key=lambda item: (item[0], item[1]))
    active = 0
    peak = 0
    for _, delta in events:
        active += delta
        peak = max(peak, active)
    return peak


def _collect_db(db_path: Path) -> dict[str, Any]:
    if not db_path.is_file():
        return {}
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    try:
        goals = list(con.execute("SELECT * FROM goals ORDER BY created_at DESC LIMIT 1"))
        if not goals:
            return {}
        goal = goals[0]
        calls = list(con.execute("SELECT * FROM llm_calls WHERE goal_id = ?", (goal["id"],)))
        tasks = list(con.execute("SELECT * FROM tasks WHERE goal_id = ?", (goal["id"],)))
        runs = list(con.execute("SELECT * FROM task_runs WHERE goal_id = ?", (goal["id"],)))
        final = con.execute(
            "SELECT content FROM artifacts WHERE goal_id = ? AND kind = 'final' "
            "ORDER BY created_at DESC, rowid DESC LIMIT 1",
            (goal["id"],),
        ).fetchone()
        cloud = [c for c in calls if c["provider"] == "deepseek"]
        local = [c for c in calls if c["provider"] == "ollama"]
        goal_columns = {row[1] for row in con.execute("PRAGMA table_info(goals)")}
        tables = {row[0] for row in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        api_usage = (
            con.execute(
                "SELECT used FROM api_call_usage WHERE goal_id = ?", (goal["id"],)
            ).fetchone()
            if "api_call_usage" in tables else None
        )
        return {
            "goal_id": goal["id"],
            "status": goal["status"],
            "execution_mode": goal["execution_mode"] if "execution_mode" in goal_columns else None,
            "api_call_budget": goal["api_call_budget"] if "api_call_budget" in goal_columns else None,
            "api_calls_used": int(api_usage["used"]) if api_usage is not None else 0,
            "goal_ms": round(
                max(0.0, (
                    datetime.fromisoformat(goal["finished_at"].replace("Z", "+00:00"))
                    - datetime.fromisoformat(goal["created_at"].replace("Z", "+00:00"))
                ).total_seconds() * 1000)
                if goal["finished_at"] else 0.0,
                1,
            ),
            "cloud_calls": len(cloud),
            "cloud_input_tokens": sum(int(c["input_tokens"] or 0) for c in cloud),
            "cloud_output_tokens": sum(int(c["output_tokens"] or 0) for c in cloud),
            "cloud_cached_input_tokens": sum(int(c["cached_input_tokens"] or 0) for c in cloud),
            "cloud_cache_miss_input_tokens": sum(
                int(c["input_tokens"] or 0) - int(c["cached_input_tokens"] or 0) for c in cloud
            ),
            "cloud_reasoning_tokens": sum(int(c["reasoning_tokens"] or 0) for c in cloud),
            "cloud_api_cost_usd": str(sum(
                (Decimal(str(c["api_cost_usd"] or "0")) for c in cloud), Decimal("0")
            )),
            "local_calls": len(local),
            "local_input_tokens": sum(int(c["input_tokens"] or 0) for c in local),
            "local_output_tokens": sum(int(c["output_tokens"] or 0) for c in local),
            "tasks_planned": len(tasks),
            "completed_tasks": sum(1 for t in tasks if t["status"] == "completed"),
            "failed_tasks": sum(1 for t in tasks if t["status"] == "failed"),
            "worker_attempts": len(runs),
            "max_concurrency": _max_concurrency(runs),
            "final_answer": final["content"] if final else None,
        }
    finally:
        con.close()


def run_suite(args: argparse.Namespace) -> dict[str, Any]:
    tasks = _load_tasks(Path(args.tasks_file))
    label_dir = ROOT / ".tmp" / "perf-suite" / args.label
    if label_dir.exists():
        shutil.rmtree(label_dir)
    label_dir.mkdir(parents=True)
    report: dict[str, Any] = {
        "label": args.label,
        "code_root": str(Path(args.code_root).resolve()),
        "env_file": str(Path(args.env_file).resolve()),
        "started_at": datetime.now().astimezone().isoformat(),
        "tasks": tasks,
        "repeats": args.repeats,
        "preload_s": None,
        "cold_first_per_task": bool(args.cold_first_per_task),
        "use_task_modes": bool(args.use_task_modes),
        "runs": [],
    }
    if args.preload:
        report["preload_s"] = round(_preload(args.ollama_url, args.model), 3)
        print(f"preload {args.model}: {report['preload_s']}s", flush=True)
    for task in tasks:
        prompt = task.get("prompt")
        if task.get("prompt_file"):
            prompt = (ROOT / task["prompt_file"]).read_text(encoding="utf-8")
        if not prompt:
            raise ValueError(f"task {task.get('id')} has no prompt")
        for repeat in range(1, args.repeats + 1):
            cold_warm = "warm"
            if args.cold_first_per_task and repeat == 1:
                _unload(args.ollama_url, args.model)
                cold_warm = "cold"
            run_dir = label_dir / task["id"] / f"r{repeat}"
            run_dir.mkdir(parents=True)
            command = [
                sys.executable, "-m", "ant_nest", "--env-file", str(Path(args.env_file).resolve()),
                "run", prompt, "--budget-usd", str(args.budget_usd),
            ]
            if args.stream:
                command.append("--stream")
            if args.use_task_modes and task.get("mode"):
                command.extend(["--mode", task["mode"]])
            env = os.environ.copy()
            env["PYTHONPATH"] = str(Path(args.code_root).resolve() / "src")
            env["ANT_DATA_DIR"] = str(run_dir)
            env["ANT_LOG_TO_CONSOLE"] = "false"
            env["PYTHONUNBUFFERED"] = "1"
            samples: list[dict[str, Any]] = []
            stop = threading.Event()
            start = time.perf_counter()
            proc = subprocess.Popen(
                command, cwd=Path(args.code_root).resolve(), env=env,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )
            assert proc.stdout is not None and proc.stderr is not None
            out_box: dict[str, Any] = {}
            err_box: dict[str, Any] = {}
            t_out = threading.Thread(target=_reader, args=(proc.stdout, start, out_box))
            t_err = threading.Thread(target=_reader, args=(proc.stderr, start, err_box))
            t_out.start(); t_err.start()
            sampler = threading.Thread(target=_sample_loop, args=(proc, stop, samples))
            sampler.start()
            proc.wait()
            stop.set(); sampler.join()
            t_out.join(); t_err.join()
            wall_s = time.perf_counter() - start
            stdout_data = out_box.get("data") or b""
            stderr_data = err_box.get("data") or b""
            first_stdout = out_box.get("first")
            db_metrics = _collect_db(run_dir / "ant_nest.db")
            ok = proc.returncode == 0 and db_metrics.get("status") == "completed"
            run = {
                "task_id": task["id"], "category": task["category"], "repeat": repeat,
                "cold_warm": cold_warm, "mode": task.get("mode") if args.use_task_modes else None,
                "ok": ok, "returncode": proc.returncode, "error": None,
                "wall_ms": round(wall_s * 1000, 1),
                "ttft_ms": round(first_stdout * 1000, 1) if first_stdout is not None else None,
                **db_metrics,
                "resources": _resource_summary(samples),
            }
            if not ok:
                run["error"] = (stderr_data or stdout_data).decode("utf-8", errors="replace")[-800:]
            report["runs"].append(run)
            print(
                f"{args.label} {task['id']} r{repeat} {cold_warm} ok={ok} wall={run['wall_ms']}ms "
                f"ttft={run['ttft_ms']}ms cloud_in={run.get('cloud_input_tokens')} "
                f"cloud_out={run.get('cloud_output_tokens')} calls={run.get('cloud_calls')} "
                f"local={run.get('local_calls')}",
                flush=True,
            )
    report["finished_at"] = datetime.now().astimezone().isoformat()
    report["summary"] = summarize_runs(report["runs"])
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    return report


def _fmt(value: Any, digits: int = 1) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def compare_command(args: argparse.Namespace) -> int:
    baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    candidate = json.loads(Path(args.candidate).read_text(encoding="utf-8"))
    guard = evaluate_regression(baseline, candidate)
    b = summarize_runs(baseline["runs"]); c = summarize_runs(candidate["runs"])
    print("| 指标 | 原版本 | 新版本 | 变化 |")
    print("|---|---:|---:|---:|")
    rows = [
        ("首响时间 ms", "ttft_ms", "mean"),
        ("总耗时 ms", "wall_ms", "mean"),
        ("云端输入Token", "cloud_input_tokens", "mean"),
        ("云端输出Token", "cloud_output_tokens", "mean"),
        ("云端Token合计", "cloud_tokens", "mean"),
        ("API调用次数", "cloud_calls", "mean"),
        ("本地模型调用次数", "local_calls", "mean"),
    ]
    for label, metric, stat in rows:
        bv = b.get("overall", {}).get(metric, {}).get(stat)
        cv = c.get("overall", {}).get(metric, {}).get(stat)
        delta = f"{(cv - bv):+.1f}" if bv is not None and cv is not None else "-"
        print(f"| {label} | {_fmt(bv)} | {_fmt(cv)} | {delta} |")
    print(f"| 任务完成率 | {b.get('overall', {}).get('completion_rate', 0):.0%} | {c.get('overall', {}).get('completion_rate', 0):.0%} | {c.get('overall', {}).get('completion_rate', 0) - b.get('overall', {}).get('completion_rate', 0):+.0%} |")
    print()
    print("Guard:", "PASS" if guard["passed"] else "FAIL")
    for failure in guard["failures"]:
        print("  FAIL:", failure)
    for warning in guard["warnings"]:
        print("  WARN:", warning)
    if args.output:
        Path(args.output).write_text(
            json.dumps({"baseline": baseline["label"], "candidate": candidate["label"],
                        "summary": {"baseline": b, "candidate": c}, "guard": guard},
                       ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return 0 if guard["passed"] else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="ANT NEST fixed performance suite")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--label", required=True)
    run.add_argument("--code-root", default=str(ROOT))
    run.add_argument("--tasks-file", default=str(ROOT / "benchmarks" / "perf_tasks.json"))
    run.add_argument("--env-file", default=str(ROOT / ".env"))
    run.add_argument("--repeats", type=int, default=3)
    run.add_argument("--budget-usd", type=float, default=1.0)
    run.add_argument("--stream", action="store_true")
    run.add_argument("--use-task-modes", action="store_true")
    run.add_argument("--cold-first-per-task", action="store_true")
    run.add_argument("--preload", action="store_true")
    run.add_argument("--model", default="qwen2.5:3b")
    run.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    run.add_argument("--output", required=True)
    compare = sub.add_parser("compare")
    compare.add_argument("--baseline", required=True)
    compare.add_argument("--candidate", required=True)
    compare.add_argument("--output")
    args = parser.parse_args()
    if args.command == "run":
        run_suite(args)
        return 0
    return compare_command(args)


if __name__ == "__main__":
    raise SystemExit(main())
