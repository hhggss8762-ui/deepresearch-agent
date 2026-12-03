#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unified LLM-as-Judge interface.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

logger = logging.getLogger("judge")


class LLMJudge:
    """LLM-as-Judge scorer for single-report and pairwise evaluation."""

    def __init__(self, backend: str = "mimo", short_memory_manager=None) -> None:
        self.backend = backend
        self._policy = None
        self.short_memory_manager = short_memory_manager

    def _get_policy(self):
        if self._policy is None:
            from src.models.model_router import ModelRouter

            self._policy = ModelRouter.create_backend(self.backend)
        return self._policy

    def score_single(
        self,
        report: str,
        query: str,
        ground_truth: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        gt_section = ""
        if ground_truth:
            gt_lines = "\n".join(f"- {k}: {v}" for k, v in ground_truth.items())
            gt_section = f"Expected key facts:\n{gt_lines}\n"

        prompt = f"""You are a rigorous research report judge. Score the report below.
Research query: {query}

{gt_section}--- Report ---
{report[:4000]}

Score these dimensions from 0-10:
1. factual_accuracy
2. logical_consistency
3. citation_quality
4. comprehensiveness
5. overall

Return strict JSON only:
{{
  "factual_accuracy": {{"score": 0, "reason": "..."}},
  "logical_consistency": {{"score": 0, "reason": "..."}},
  "citation_quality": {{"score": 0, "reason": "..."}},
  "comprehensiveness": {{"score": 0, "reason": "..."}},
  "overall": {{"score": 0, "reason": "..."}}
}}"""

        try:
            policy = self._get_policy()
            messages = self._build_messages(
                channel="judge:single",
                system_prompt="You are a research report judge. Output valid JSON only.",
                user_prompt=prompt,
            )
            resp = policy(messages)
            content = resp.get("content", "")
            self._record_assistant_turn("judge:single", content)

            result = self._extract_json(content)
            if result:
                scores = [
                    v["score"]
                    for v in result.values()
                    if isinstance(v, dict) and "score" in v
                ]
                avg = sum(scores) / len(scores) if scores else 0.0
                dimensions = {k: v for k, v in result.items() if k != "overall"}
                overall = result.get("overall", {"score": avg, "reason": ""})
                return {
                    "overall": overall,
                    "dimensions": dimensions,
                    "average": avg,
                    "judge_backend": self.backend,
                }
        except Exception as e:
            logger.warning(f"Judge single scoring failed: {e}")
            return {"error": str(e), "judge_backend": self.backend}

        return {"error": "Failed to parse judge output", "judge_backend": self.backend}

    def compare_two(
        self,
        report_a: str,
        report_b: str,
        query: str,
    ) -> dict[str, Any]:
        prompt = f"""You are a rigorous research report judge. Compare two reports.
Research query: {query}

--- Report A ---
{report_a[:3000]}

--- Report B ---
{report_b[:3000]}

Score A and B from 1-5 on these dimensions:
- comprehensiveness
- accuracy
- structure
- sources

Return strict JSON only:
{{
  "comprehensiveness": {{"A": 0, "B": 0, "reason": "..."}},
  "accuracy": {{"A": 0, "B": 0, "reason": "..."}},
  "structure": {{"A": 0, "B": 0, "reason": "..."}},
  "sources": {{"A": 0, "B": 0, "reason": "..."}}
}}"""

        try:
            policy = self._get_policy()
            messages = self._build_messages(
                channel="judge:compare",
                system_prompt="You are a research report judge. Output valid JSON only.",
                user_prompt=prompt,
            )
            resp = policy(messages)
            content = resp.get("content", "")
            self._record_assistant_turn("judge:compare", content)

            result = self._extract_json(content)
            if result:
                result["judge_backend"] = self.backend
                return result
        except Exception as e:
            logger.warning(f"Judge pairwise scoring failed: {e}")
            return {"error": str(e), "judge_backend": self.backend}

        return {"error": "Failed to parse judge output", "judge_backend": self.backend}

    def _build_messages(
        self,
        channel: str,
        system_prompt: str,
        user_prompt: str,
    ) -> list[dict[str, Any]]:
        if self.short_memory_manager is None:
            return [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
        self.short_memory_manager.reset_channel(channel)
        self.short_memory_manager.add_turn(channel, "system", system_prompt)
        self.short_memory_manager.add_turn(channel, "user", user_prompt)
        return self.short_memory_manager.render_messages(channel)

    def _record_assistant_turn(self, channel: str, content: str) -> None:
        if self.short_memory_manager is not None:
            self.short_memory_manager.add_turn(channel, "assistant", content)

    @staticmethod
    def _extract_json(text: str) -> dict[str, Any] | None:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if m:
            try:
                return json.loads(m.group())
            except json.JSONDecodeError:
                pass

        m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(1))
            except json.JSONDecodeError:
                pass

        cleaned = text.strip()
        cleaned = re.sub(r"^```.*\n?", "", cleaned)
        cleaned = re.sub(r"\n?```$", "", cleaned)
        cleaned = cleaned.replace("'", '"')
        cleaned = re.sub(r",(\s*[}\]])", r"\1", cleaned)
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            return None
