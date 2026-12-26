"""Offline demo provider for installation smoke tests only.

This provider returns fixed, deterministic responses and never calls a model or
the network. It exists so the full CLI pipeline (goal -> plan -> dispatch ->
validation -> synthesis -> export -> budget ledger) can be verified on a fresh
machine without an API key. It is not a real AI provider and must not be used
for production work.
"""

from __future__ import annotations

import json

from ant_nest.plugins import PluginAPI
from ant_nest.providers.base import (
    ChatProvider,
    FinishReason,
    LLMRequest,
    LLMResponse,
)
from ant_nest.schemas import PluginCapability, PluginManifest, TokenUsage

PROVIDER_NAME = "offline_demo"

manifest = PluginManifest(
    id="offline_demo",
    name="Offline Demo Provider",
    version="1.0.0",
    description="固定假响应的离线演示 Provider，仅用于安装冒烟测试",
    capabilities=[PluginCapability.PROVIDER],
)


class OfflineDemoProvider(ChatProvider):
    name = PROVIDER_NAME

    async def complete(self, request: LLMRequest) -> LLMResponse:
        system = request.messages[0].content or ""
        if "规划者" in system:
            content = json.dumps(
                {
                    "summary": "离线演示计划：一个任务",
                    "tasks": [
                        {
                            "key": "T1",
                            "title": "离线演示任务",
                            "description": "生成离线演示结果，验证完整流程",
                            "acceptance_criteria": ["返回离线演示结果"],
                            "complexity": 1,
                        }
                    ],
                },
                ensure_ascii=False,
            )
        elif "验收者" in system:
            content = json.dumps(
                {
                    "approved": True,
                    "score": 90,
                    "issues": [],
                    "feedback": "离线演示验收通过",
                },
                ensure_ascii=False,
            )
        elif "最终综合者" in system:
            content = (
                "# 离线演示交付物\n\n"
                "> 本内容由 offline_demo Provider 固定生成，仅用于验证安装与完整流程，"
                "不代表真实模型能力。\n\n"
                "完整流程已跑通：蚁后规划、工蚁执行、合同校验、蚁后验收、最终综合与 Markdown 导出。"
            )
        else:
            content = json.dumps(
                {
                    "summary": "离线演示任务完成",
                    "content": (
                        "这是由 offline_demo Provider 生成的离线演示结果，"
                        "用于验证安装、调度、预算、校验与导出流程，不代表真实模型能力。"
                    ),
                    "memory_notes": ["离线演示已跑通完整流程"],
                },
                ensure_ascii=False,
            )
        return LLMResponse(
            provider=self.name,
            model=request.model,
            content=content,
            finish_reason=FinishReason.STOP,
            usage=TokenUsage(input_tokens=12, output_tokens=8),
            request_id="offline-demo",
        )


def factory(settings: object) -> OfflineDemoProvider:
    return OfflineDemoProvider()


def register(api: PluginAPI) -> None:
    api.register_provider(PROVIDER_NAME, factory)
