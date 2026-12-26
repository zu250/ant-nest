"""Conservative heuristic for choosing the one-call Queen fast path."""

from __future__ import annotations

import re

from ant_nest.config import Settings
from ant_nest.schemas import Goal

_SIMPLE_START = re.compile(
    r"^(?:请|请你|麻烦|帮我)?\s*"
    r"(?:(?:用|以)?\s*(?:一句话|两句话|三句话|四句话|简短|简单|通俗)?\s*"
    r"(?:说明|解释|介绍|概括|总结|列出|列举|写(?:一句话|两句话|三句话|一首|一段|一句|一个)?|"
    r"告诉|谈谈|比较|描述)|"
    r"(?:what\s+(?:is|are)|explain|define|describe|list|give\s+me)\b)",
    re.IGNORECASE,
)

# These intents normally need the planner, repository tools, or review path.
_NON_SIMPLE_TERMS = (
    "代码", "编程", "程序", "脚本", "文件", "目录", "仓库", "项目", "网页", "网站",
    "搜索", "联网", "查询", "查一下", "最新", "实时", "今天", "新闻", "下载", "安装",
    "运行", "测试", "修复", "调试", "重构", "部署", "表格", "数据库", "接口", "json",
    "yaml", "markdown", "命令行", "终端", "实现",
    "code", "python", "javascript", "script", "file", "directory", "repo", "project",
    "web", "http://", "https://", "search", "latest", "today", "news", "download",
    "install", "debug", "fix", "deploy", "json", "yaml", "markdown", "api", "sql",
)


def should_use_direct_fast_path(
    goal: Goal,
    *,
    settings: Settings,
    available_tools: tuple[str, ...] = (),
) -> bool:
    """Return True only for short, self-contained, low-risk Q&A goals.

    The check is deliberately conservative. Anything that mentions files,
    code, live information, tools, or explicit acceptance constraints keeps
    the full planning/worker path.
    """
    if not settings.fast_path_enabled:
        return False
    prompt = goal.prompt.strip()
    if not prompt or len(prompt) > settings.fast_path_max_prompt_chars:
        return False
    if "\n" in prompt or "\r" in prompt or "`" in prompt:
        return False
    if goal.constraints or goal.acceptance_criteria or available_tools:
        return False
    lowered = prompt.casefold()
    if any(term in lowered for term in _NON_SIMPLE_TERMS):
        return False
    if "\\" in prompt or "/" in prompt:
        return False
    if _SIMPLE_START.search(prompt) is not None:
        return True
    # Short standalone questions are also cheap enough for a direct answer.
    return prompt.endswith(("？", "?")) and len(prompt) <= 80


__all__ = ["should_use_direct_fast_path"]
