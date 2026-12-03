"""
M5 Blue Agent — 修复与防御器

Blue Agent 接收 Red Agent 的 Verdict，按优先级排序并执行三类修复：
1. In-place Fix：数字/日期与 source 不一致 → 直接替换
2. Supplementary Search：unsourced claims → 触发新搜索
3. Removal：高置信幻觉 → 删除段落

修复后执行 self_verify，确保不引入新矛盾。
"""
from __future__ import annotations

import copy
import inspect
import json
import re
from typing import Any

from src.adversarial.verdict import (
    Dimension,
    FixOperation,
    FixType,
    Issue,
    RedVerdict,
    Severity,
    VerdictEngine,
)
from src.orchestrator.schemas import ResearchReport
from src.utils.citations import add_tool_sources, apply_citation_safe_changes, filter_body_citations, format_evidence
from src.utils.tracing import trace_agent


__all__ = ["BlueAgent"]


# ============================================================================
# Prompt 模板
# ============================================================================

SYSTEM_BLUE_AGENT = (
    "你是一位严谨的研究报告修订员（Blue Agent）。你的任务是根据审查意见修复研究报告，"
    "确保所有修改都有据可依，不引入新错误。输出必须是 JSON 格式。"
)

PROMPT_SELF_VERIFY = """请验证以下修复后的研究报告是否存在新引入的矛盾或错误。

请按以下 JSON 格式输出：
{
  "has_new_issue": bool,
  "new_issues": [
    {
      "severity": "critical|major|minor",
      "description": "string",
      "location": "string"
    }
  ]
}

--- 原始报告 ---
{original}

--- 修复后报告 ---
{revised}

--- 已执行的修复 ---
{fixes}
"""

PROMPT_IN_PLACE_FIX = """请根据以下审查意见，对研究报告进行【原地修正】。

要求：
1. 仅修改与 source 不一致的具体数字、日期、名字等事实性内容。
2. 保持原文结构和叙述风格不变。
3. 所有修改必须基于提供的 sources，不能引入新信息。

--- 审查意见 ---
{issue_desc}

--- 原始报告 ---
{content}

--- 来源 ---
{sources}
"""

PROMPT_SUPPLEMENTARY_SEARCH = """请根据以下审查意见，对研究报告进行【补充搜索后修正】。

要求：
1. 对无 source 支撑的 claim，使用搜索结果补充证据。
2. 如果搜索结果无法证实，则删除该 claim 或标注为"未经证实"。

--- 审查意见 ---
{issue_desc}

--- 原始报告 ---
{content}

--- 搜索结果 ---
{search_results}
"""

PROMPT_REMOVAL = """请根据以下审查意见，对研究报告进行【移除修正】。

要求：
1. 删除高置信度幻觉段落或无法验证的 claim。
2. 删除后确保上下文连贯，必要时添加过渡句。

--- 审查意见 ---
{issue_desc}

--- 原始报告 ---
{content}
"""

PATCH_INSTRUCTIONS = """只输出需要替换的片段，JSON 格式如下：
{"changes": [{"before": "原文片段", "after": "修订后的片段"}]}
before 必须逐字复制可见的原文，包含足够的上下文，以便在完整报告中唯一定位。
after 可以为空字符串，表示删除对应片段。若问题不在可见范围内或无从定位，返回 {"changes": []}。
修订有引用的陈述时，before 应包含原陈述及其引用标记。只有证据直接支撑修订后的事实，才在 after 的陈述后写
【S1｜原文片段】，用目录中的真实编号和逐字复制的原文（至少 8 个字符）。无证据的说法应删除或标注无法证实。
保留未修改陈述及其引用，不要添加裸链接、数字引用或来源清单。
"""


# ============================================================================
# Blue Agent 实现
# ============================================================================

class BlueAgent:
    """Blue Agent — 修复与防御器。

    Attributes:
        policy: VLLMPolicy 实例。
        tools: 可用工具列表，至少包含搜索工具用于 supplementary_search。
        max_tokens: 单次修复调用的最大输出 token。
    """

    def __init__(
        self,
        policy,
        tools: list[Any] | None = None,
        max_tokens: int = 4096,
        short_memory_manager=None,
    ):
        self.policy = policy
        self.tools = tools or []
        self.max_tokens = max_tokens
        self.short_memory_manager = short_memory_manager
        # ?????????
        self._search_tool = self._find_search_tool()

    def _find_search_tool(self) -> Any | None:
        """从 tools 列表中查找搜索工具。"""
        for t in self.tools:
            name = getattr(t, "name", "")
            if "search" in name.lower():
                return t
        return None

    @trace_agent(name="blue_agent.defend", tags=["m5", "blue", "adversarial"])
    async def defend(
        self, report: ResearchReport, verdict: RedVerdict
    ) -> tuple[ResearchReport, list[FixOperation]]:
        """根据 Red Verdict 修复研究报告。

        执行流程：
        1. 按优先级对 issues 排序。
        2. 逐个执行修复（in_place / search / removal）。
        3. 每轮修复后执行 self_verify，检测是否引入新问题。
        4. 返回修复后的报告和所有 FixOperation 记录。

        Args:
            report: 原始研究报告（不会被修改，内部深拷贝）。
            verdict: Red Agent 的审查结果。

        Returns:
            (fixed_report, fix_operations)
        """
        current = copy.deepcopy(report)
        operations: list[FixOperation] = []

        if not verdict.issues:
            return current, operations

        # 按优先级降序排序
        sorted_issues = sorted(
            verdict.issues,
            key=lambda issue: VerdictEngine.compute_priority(issue),
            reverse=True,
        )

        original_content = report.content

        for issue in sorted_issues:
            op = await self._fix_single_issue(current, issue)
            operations.append(op)

            # self_verify：检查修复是否引入新矛盾
            verify_pass, verify_issues = await self._self_verify(
                original_content, current.content, operations
            )
            if not verify_pass:
                # 引入新问题：记录但继续（优先处理高优先级 issue，避免死锁）
                for vi in verify_issues:
                    operations.append(
                        FixOperation(
                            issue=vi,
                            action="self_verify_detected_new_issue",
                            success=False,
                            detail=vi.description,
                        )
                    )

        return current, operations

    async def _fix_single_issue(
        self, report: ResearchReport, issue: Issue
    ) -> FixOperation:
        """对单个 Issue 执行修复。"""
        old_max = getattr(self.policy, "max_tokens", None)
        if old_max is not None:
            self.policy.max_tokens = self.max_tokens

        try:
            if issue.fix_type == FixType.IN_PLACE:
                result = await self._do_in_place_fix(report, issue)
            elif issue.fix_type == FixType.SUPPLEMENTARY:
                result = await self._do_supplementary_search(report, issue)
            elif issue.fix_type == FixType.REMOVAL:
                result = await self._do_removal(report, issue)
            else:
                result = FixOperation(
                    issue=issue,
                    action="unknown_fix_type",
                    success=False,
                    detail=f"未知的 fix_type: {issue.fix_type}",
                )
        finally:
            if old_max is not None:
                self.policy.max_tokens = old_max

        return result

    async def _do_in_place_fix(
        self, report: ResearchReport, issue: Issue
    ) -> FixOperation:
        """执行原地修正。"""
        evidence = format_evidence(report.sources, content=report.content[:4000])
        prompt = PROMPT_IN_PLACE_FIX.replace("{sources}", evidence or "（无可用证据片段）")
        return self._apply_fix(report, issue, "in_place_fix", prompt)

    async def _do_supplementary_search(
        self, report: ResearchReport, issue: Issue
    ) -> FixOperation:
        """执行补充搜索后修正。"""
        sources = [source.copy() for source in report.sources]
        search_results = "（无可用搜索工具）"
        if self._search_tool is not None:
            try:
                result = self._search_tool.execute(issue.description)
                if inspect.isawaitable(result):
                    result = await result
                urls = add_tool_sources(sources, result)
                search_results = (
                    format_evidence(sources, preferred_urls=urls, max_items=8) if urls else ""
                ) or "（搜索未返回可用证据片段）"
            except Exception as e:
                search_results = f"（搜索失败: {e}）"

        prompt = PROMPT_SUPPLEMENTARY_SEARCH.replace("{search_results}", search_results)
        return self._apply_fix(report, issue, "supplementary_search", prompt, sources=sources)

    async def _do_removal(
        self, report: ResearchReport, issue: Issue
    ) -> FixOperation:
        """执行移除修正。"""
        return self._apply_fix(report, issue, "removal", PROMPT_REMOVAL)

    def _apply_fix(
        self, report: ResearchReport, issue: Issue, action: str, prompt: str, *, sources: list[dict] | None = None,
    ) -> FixOperation:
        """仅应用可以在报告原文中唯一定位的替换。"""
        content = report.content
        preview = content[:4000]
        prompt = prompt.replace("{issue_desc}", issue.description)
        prompt = prompt.replace("{content}", preview)
        messages = self._build_messages(
            "blue_agent:defend", SYSTEM_BLUE_AGENT, PATCH_INSTRUCTIONS + "\n" + prompt, reset=True
        )
        raw = self.policy(messages).content or ""
        self._record_assistant_turn("blue_agent:defend", raw)
        changes = self._parse_changes(raw)
        replacements: list[tuple[int, int, str]] = []
        for change in changes:
            before, after = change.get("before"), change.get("after")
            if not isinstance(before, str) or not before.strip() or not isinstance(after, str):
                break
            start = preview.find(before)
            if start < 0 or content.find(before, start + 1) >= 0:
                break
            replacements.append((start, start + len(before), after))
        replacements.sort()
        overlaps = any(left[1] > right[0] for left, right in zip(replacements, replacements[1:]))
        if replacements and len(replacements) == len(changes) and not overlaps:
            available_sources = report.sources if sources is None else sources
            revised = filter_body_citations(apply_citation_safe_changes(content, replacements), available_sources)
            if revised.strip() and revised != content:
                report.content = revised
                report.sources = available_sources
                return FixOperation(issue=issue, action=action, success=True, detail=f"changes={changes}")

        return FixOperation(issue=issue, action=f"{action}_failed", success=False, detail=raw[:500])

    @staticmethod
    def _parse_changes(raw: str) -> list[dict]:
        """接受 JSON 对象，以及模型常见的 JSON 代码围栏。"""
        candidates = [raw.strip(), *re.findall(r"```(?:json)?\s*(.*?)\s*```", raw, re.DOTALL)]
        embedded = re.search(r"\{.*\}", raw, re.DOTALL)
        if embedded:
            candidates.append(embedded.group(0))
        for candidate in candidates:
            try:
                data = json.loads(candidate)
            except json.JSONDecodeError:
                continue
            changes = data.get("changes") if isinstance(data, dict) else None
            if isinstance(changes, list) and all(isinstance(change, dict) for change in changes):
                return changes
        return []

    async def _self_verify(
        self, original: str, revised: str, operations: list[FixOperation]
    ) -> tuple[bool, list[Issue]]:
        """修复后自验证，检查是否引入新矛盾。

        Returns:
            (是否通过, 新发现的 issues 列表)
        """
        if not revised or revised == original:
            return True, []

        fixes_text = "\n".join(
            f"- [{op.issue.dimension.value}] {op.action}: {op.detail[:200]}"
            for op in operations[-5:]  # 只取最近5条，避免 prompt 过长
        )
        prompt = PROMPT_SELF_VERIFY
        prompt = prompt.replace("{original}", original[:2000])
        prompt = prompt.replace("{revised}", revised[:2000])
        prompt = prompt.replace("{fixes}", fixes_text)
        messages = self._build_messages("blue_agent:verify", SYSTEM_BLUE_AGENT, prompt, reset=True)
        resp = self.policy(messages)
        raw = resp.content or ""
        self._record_assistant_turn("blue_agent:verify", raw)

        try:
            data = json.loads(raw.strip())
            has_new = bool(data.get("has_new_issue", False))
            new_issues = []
            for item in data.get("new_issues", []):
                new_issues.append(
                    Issue(
                        severity=Severity(item.get("severity", "minor")),
                        dimension=Dimension(item.get("dimension", "logical")),
                        description=item.get("description", ""),
                        location=item.get("location", ""),
                        fix_type=FixType.IN_PLACE,
                    )
                )
            return not has_new, new_issues
        except Exception:
            # self_verify 解析失败视为通过，避免阻塞修复流程
            return True, []

    def _build_messages(
        self,
        channel: str,
        system_prompt: str,
        user_prompt: str,
        reset: bool,
    ) -> list[dict[str, Any]]:
        if self.short_memory_manager is None:
            return [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
        stats = self.short_memory_manager.get_stats().get("channel_turns", {})
        if reset or channel not in stats:
            self.short_memory_manager.reset_channel(channel)
            self.short_memory_manager.add_turn(channel, "system", system_prompt)
        self.short_memory_manager.add_turn(channel, "user", user_prompt)
        return self.short_memory_manager.render_messages(channel)

    def _record_assistant_turn(self, channel: str, content: str) -> None:
        if self.short_memory_manager is not None:
            self.short_memory_manager.add_turn(channel, "assistant", content)


