#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
evaluation/benchmarks/deepresearch_bench.py
-----------------------------------------------------------------------------
Adapter for DeepResearch Bench dataset.

Default source:
  muset-ai/DeepResearch-Bench-Dataset (Hugging Face)

Notes:
  - Use streaming mode to avoid schema cast failures caused by mixed columns.
  - Normalize each sample to:
      {
        "id": str,
        "query": str,          # prompt
        "reference": str,      # article
      }
-----------------------------------------------------------------------------
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class DeepResearchBench:
    """Load DeepResearch Bench samples with robust fallback paths."""

    def __init__(
        self,
        hf_dataset_id: str = "muset-ai/DeepResearch-Bench-Dataset",
        split: str = "train",
        local_path: str | None = None,
    ) -> None:
        self.hf_dataset_id = hf_dataset_id
        self.split = split
        self.local_path = Path(local_path).resolve() if local_path else None

    @staticmethod
    def _detect_language(text: str) -> str:
        cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
        return "zh" if cjk >= max(1, len(text) // 20) else "en"

    def _load_from_local(self) -> list[dict[str, Any]]:
        if self.local_path is None or not self.local_path.exists():
            return []

        text = self.local_path.read_text(encoding="utf-8")
        if self.local_path.suffix.lower() == ".jsonl":
            rows = [json.loads(x) for x in text.splitlines() if x.strip()]
        else:
            payload = json.loads(text)
            rows = payload if isinstance(payload, list) else payload.get("data", [])
        return [self._normalize_row(x, idx) for idx, x in enumerate(rows)]

    def _load_from_hf_streaming(self, n: int) -> list[dict[str, Any]]:
        from datasets import load_dataset

        rows: list[dict[str, Any]] = []
        ds = load_dataset(self.hf_dataset_id, split=self.split, streaming=True)
        for idx, row in enumerate(ds):
            rows.append(self._normalize_row(row, idx))
            if len(rows) >= n:
                break
        return rows

    @staticmethod
    def _normalize_row(row: dict[str, Any], idx: int) -> dict[str, Any]:
        rid = str(row.get("id", idx))
        query = str(row.get("prompt", "") or row.get("query", "")).strip()
        reference = str(row.get("article", "")).strip()
        language = str(row.get("language", "")).strip().lower()
        if language not in {"zh", "en"}:
            language = DeepResearchBench._detect_language(query)
        return {
            "id": rid,
            "query": query,
            "reference": reference,
            "language": language,
        }

    def get_samples(
        self,
        n: int = 20,
        language: str | None = None,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        language = (language or "").strip().lower() or None
        if self.local_path is not None:
            rows = self._load_from_local()
        else:
            target_n = n if language is None else max(n + offset, n) * 4
            rows = self._load_from_hf_streaming(target_n)

        if language in {"zh", "en"}:
            rows = [row for row in rows if row.get("language") == language]
        if offset:
            rows = rows[offset:]
        return rows[:n]
