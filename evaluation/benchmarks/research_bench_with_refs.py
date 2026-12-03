#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
evaluation/benchmarks/research_bench_with_refs.py
-----------------------------------------------------------------------------
ResearchBench-style dataset loader with explicit reference materials.
This is designed for KB-first experiments where each question has curated refs.
-----------------------------------------------------------------------------
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class ResearchBenchWithRefs:
    """Load and query benchmark questions with explicit references."""

    def __init__(self, data_path: str | None = None) -> None:
        if data_path is None:
            data_path = str(Path(__file__).with_name("research_bench_with_refs.json"))
        self.data_path = Path(data_path).resolve()
        if not self.data_path.exists():
            raise FileNotFoundError(f"dataset not found: {self.data_path}")
        payload = json.loads(self.data_path.read_text(encoding="utf-8"))
        self.name = str(payload.get("name") or "ResearchBenchWithRefs")
        self.version = str(payload.get("version") or "v1")
        self.questions: list[dict[str, Any]] = list(payload.get("questions") or [])
        self._by_id = {str(q.get("id")): q for q in self.questions}

    def get_questions(self, domain: str | None = None, n: int | None = None) -> list[dict[str, Any]]:
        rows = self.questions
        if domain:
            rows = [x for x in rows if str(x.get("domain")) == domain]
        if n is not None:
            rows = rows[: max(0, int(n))]
        return rows

    def get_question(self, qid: str) -> dict[str, Any]:
        row = self._by_id.get(str(qid))
        if row is None:
            raise KeyError(f"unknown question id: {qid}")
        return row

    def to_kb_documents(self, qid: str) -> list[dict[str, Any]]:
        """Convert references of a question into KB document objects."""
        q = self.get_question(qid)
        out: list[dict[str, Any]] = []
        for i, ref in enumerate(q.get("references") or [], start=1):
            rid = str(ref.get("ref_id") or f"{qid}_r{i}")
            text = str(ref.get("excerpt") or "")
            out.append(
                {
                    "doc_id": rid,
                    "question_id": qid,
                    "domain": q.get("domain"),
                    "title": ref.get("title"),
                    "url": ref.get("url"),
                    "source_type": ref.get("source_type"),
                    "text": text,
                    "metadata": {
                        "expected_topics": q.get("expected_topics") or [],
                        "ground_truth": q.get("ground_truth") or {},
                    },
                }
            )
        return out

    def evaluate_report(
        self,
        report: str,
        question_id: str,
        metrics_weights: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """
        Evaluate a report using the same rule metric pipeline as ResearchBench.
        """
        from evaluation.metrics.rule_based import RuleBasedMetrics

        q = self.get_question(question_id)
        expected_topics = q.get("expected_topics", [])
        ground_truth = q.get("ground_truth", {})

        factual_str = RuleBasedMetrics.fact_accuracy(report, ground_truth)
        factual_sem = RuleBasedMetrics.semantic_fact_accuracy(report, ground_truth, threshold=0.65)
        hallucination = RuleBasedMetrics.hallucination_rate(report)
        citation = RuleBasedMetrics.citation_coverage(report)
        logic = RuleBasedMetrics.logical_consistency(report)
        comprehensive = RuleBasedMetrics.comprehensiveness(report, expected_topics)
        bias_score = max(0.0, 1.0 - hallucination)

        metrics = {
            "factual_accuracy_str": factual_str,
            "factual_accuracy_sem": factual_sem,
            "logical_consistency": logic,
            "citation_coverage": citation,
            "bias": bias_score,
            "comprehensiveness": comprehensive,
        }
        composite = RuleBasedMetrics.composite_score(metrics, metrics_weights)
        return {
            "question_id": question_id,
            "domain": q.get("domain", ""),
            "metrics": metrics,
            "composite_score": composite,
            "hallucination_rate": hallucination,
            "num_references": len(q.get("references") or []),
        }


def main() -> None:
    bench = ResearchBenchWithRefs()
    domains = sorted({str(x.get("domain")) for x in bench.questions})
    print(
        json.dumps(
            {
                "name": bench.name,
                "version": bench.version,
                "count": len(bench.questions),
                "domains": domains,
                "data_path": str(bench.data_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
