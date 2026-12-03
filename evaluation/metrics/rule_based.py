#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
evaluation/metrics/rule_based.py
================================================================================
Rule-based lightweight metrics for Deep Research evaluation.
================================================================================
"""

from __future__ import annotations

import math
import re
from typing import Any


class RuleBasedMetrics:
    """Rule-based metrics collection."""

    @staticmethod
    def _extract_fact_units(ground_truth: dict[str, Any] | None) -> list[str]:
        """Build comparable fact units from both keys and values for schema compatibility."""
        if not ground_truth:
            return []

        units: list[str] = []
        for key, value in ground_truth.items():
            k = str(key).strip()
            if k:
                units.append(k)

            if isinstance(value, str):
                v = value.strip()
                if v:
                    units.append(v)
            elif isinstance(value, (list, tuple)):
                for x in value:
                    if isinstance(x, str) and x.strip():
                        units.append(x.strip())

        dedup: list[str] = []
        seen: set[str] = set()
        for u in units:
            if u not in seen:
                seen.add(u)
                dedup.append(u)
        return dedup

    @staticmethod
    def _tokenize_for_overlap(text: str) -> list[str]:
        """Lightweight tokenizer for mixed zh/en string overlap."""
        tokens: list[str] = []
        lower = text.lower()
        tokens.extend(re.findall(r"[a-z0-9_]{2,}", lower))
        cjk = re.sub(r"[^\u4e00-\u9fff]", "", text)
        if len(cjk) >= 2:
            tokens.extend([cjk[i : i + 2] for i in range(len(cjk) - 1)])
        return tokens

    # -----------------------------------------------------------------------
    # 1. Factual Accuracy (string / lexical matching)
    # -----------------------------------------------------------------------
    @staticmethod
    def fact_accuracy(report: str, ground_truth: dict[str, Any] | None = None) -> float:
        """Compute fact coverage against ground_truth text units."""
        if not ground_truth:
            return 0.0

        units = RuleBasedMetrics._extract_fact_units(ground_truth)
        if not units:
            return 0.0

        report_lower = report.lower()
        report_tokens = set(RuleBasedMetrics._tokenize_for_overlap(report))
        matched = 0

        for fact_unit in units:
            fact_lower = fact_unit.lower()
            if fact_lower and fact_lower in report_lower:
                matched += 1
                continue

            fact_tokens = set(RuleBasedMetrics._tokenize_for_overlap(fact_unit))
            if not fact_tokens:
                continue

            overlap = len(fact_tokens & report_tokens) / max(len(fact_tokens), 1)
            if overlap >= 0.30:
                matched += 1

        return matched / len(units)

    # -----------------------------------------------------------------------
    # 1b. 璇箟浜嬪疄鍑嗙‘鎬?(Semantic Factual Accuracy) 鈥?闈㈣瘯寮哄寲鐗?    # -----------------------------------------------------------------------
    @staticmethod
    def semantic_fact_accuracy(
        report: str,
        ground_truth: dict[str, Any] | None = None,
        threshold: float = 0.65,
    ) -> float:
        """
        鍩轰簬 embedding 璇箟鐩镐技搴︾殑浜嬪疄鍑嗙‘鎬ч獙璇併€?
        鏀硅繘鐐癸紙鐩告瘮瀛楃涓插尮閰嶏級锛?        1. 鎶?ground_truth 鐨?key + description 缂栫爜涓鸿涔夊悜閲?        2. 鎶婃姤鍛婃媶鍒嗘垚鍙ュ瓙 chunk锛屽垎鍒紪鐮?        3. 璁＄畻姣忎釜 ground_truth 鏉＄洰涓庢姤鍛婁腑鏈€鐩镐技 chunk 鐨?cosine similarity
        4. 瓒呰繃闃堝€硷紙榛樿 0.65锛夋墠鍒ゅ畾涓?浜嬪疄琚鐩?

        杩欐牱鑳介伩鍏?GPT-4o 鏄?Google 鍙戝竷鐨?杩欑鍏抽敭璇嶅懡涓絾璇箟閿欒鐨勮鎶ャ€?
        Args:
            report: 鐮旂┒鎶ュ憡鍏ㄦ枃
            ground_truth: 鏈熸湜浜嬪疄瀛楀吀 {key: description}
            threshold: 璇箟鐩镐技搴﹂槇鍊硷紝0-1

        Returns:
            0.0 ~ 1.0 鐨勮鐩栫巼
        """
        if not ground_truth:
            return 0.0

        import numpy as np
        from src.memory.embedder import Embedder

        embedder = Embedder()

        # 鎶婃姤鍛婃媶鎴愬彞瀛?chunk锛堥伩鍏嶉暱鎶ュ憡娣规病鐭簨瀹烇級
        chunks = [s.strip() for s in re.split(r"[銆傦紒锛焅n]", report) if len(s.strip()) > 10]
        if not chunks:
            return 0.0

        # Batch encode chunks when available.
        try:
            chunk_embs = np.array(embedder._load_model().encode(chunks, normalize_embeddings=True))
        except Exception:
            # Fallback: encode one by one.
            chunk_embs = np.array([embedder.encode(c) for c in chunks])

        units = RuleBasedMetrics._extract_fact_units(ground_truth)
        matched = 0
        for fact_text in units:
            fact_emb = np.array(embedder.encode(fact_text))

            # 璁＄畻涓庢墍鏈?chunk 鐨?cosine similarity
            sims = chunk_embs.dot(fact_emb)
            max_sim = float(np.max(sims)) if sims.size > 0 else 0.0

            if max_sim > threshold:
                matched += 1

        return matched / len(units) if units else 0.0

    # -----------------------------------------------------------------------
    # 2. 骞昏鐜?(Hallucination Rate)
    # -----------------------------------------------------------------------
    @staticmethod
    def hallucination_rate(report: str) -> float:
        """
        浼扮畻鎶ュ憡涓彲鑳藉瓨鍦ㄧ殑骞昏鍐呭姣斾緥銆?
        褰撳墠鍚彂寮忕瓥鐣ワ細
        - 妫€娴嬫棤寮曠敤鐨勬暟鍊煎０鏄庯紙鏁板瓧+鍗曚綅锛夈€?        - 妫€娴嬬己涔忔潵婧愮殑缁濆鍖栬〃杩帮紙"缁濆"銆?姣棤鐤戦棶"绛夛級銆?        - 妫€娴嬫ā鍨嬪父瑙佺殑骞昏妯″紡锛?鎹垜鎵€鐭?銆?鐮旂┒琛ㄦ槑"浣嗘棤鍏蜂綋寮曠敤锛夈€?
        Returns:
            0.0 ~ 1.0锛岃秺楂樿〃绀哄够瑙夐闄╄秺澶с€?        """
        if not report:
            return 1.0

        sentences = re.split(r"[銆傦紒锛焅n]", report)
        sentences = [s.strip() for s in sentences if s.strip()]
        if not sentences:
            return 1.0

        hallucination_indicators = [
            r"\d+[\d,]*\.?\d*\s*(%|亿美元|万元|million|billion)",
            r"毫无疑问|绝对|必然|众所周知",
            r"据我所知|研究显示(?!.*(\[|来源|http))",
            r"without evidence|everyone knows|undoubtedly",
        ]

        suspicious_count = 0
        for sentence in sentences:
            # If no explicit citation marker exists, check suspicious patterns.
            if not re.search(r"[\[\(（【].*?[\]\)）】]", sentence):
                for pattern in hallucination_indicators:
                    if re.search(pattern, sentence):
                        suspicious_count += 1
                        break

        return min(1.0, suspicious_count / max(len(sentences), 1))

    # -----------------------------------------------------------------------
    # 3. 寮曠敤瑕嗙洊鐜?(Citation Coverage)
    # -----------------------------------------------------------------------
    @staticmethod
    def citation_coverage(report: str) -> float:
        """
        璁＄畻鎶ュ憡涓寘鍚紩鐢ㄦ潵婧愮殑娈佃惤姣斾緥銆?
        寮曠敤鏍囪褰㈠紡锛?        - [N] 鎴?[鏉ユ簮: ...]
        - 銆愭潵婧? ...銆?        - (鏉ユ簮: ...)
        """
        if not report:
            return 0.0

        paragraphs = [p.strip() for p in report.split("\n") if p.strip()]
        if not paragraphs:
            return 0.0

        citation_patterns = [
            r"\[\d+\]",
            r"\[鏉ユ簮[锛?]",
            r"銆愭潵婧怺锛?]",
            r"\(鏉ユ簮[锛?]",
            r"https?://",
            r"arxiv\.org",
        ]

        cited_paragraphs = 0
        for para in paragraphs:
            for pattern in citation_patterns:
                if re.search(pattern, para):
                    cited_paragraphs += 1
                    break

        return cited_paragraphs / len(paragraphs)

    # -----------------------------------------------------------------------
    # 4. 閫昏緫涓€鑷存€?(Logical Consistency)
    # -----------------------------------------------------------------------
    @staticmethod
    def logical_consistency(report: str) -> float:
        """
        浼扮畻鎶ュ憡鐨勯€昏緫涓€鑷存€у垎鏁般€?
        褰撳墠鍚彂寮忕瓥鐣ワ細
        - 妫€娴嬫槑鏄剧殑鑷浉鐭涚浘鍏抽敭璇嶅锛?鏄? vs "涓嶆槸" 鍦ㄥ悓涓€涓婁笅鏂囷級銆?        - 妫€娴嬮€昏緫杩炴帴璇嶄娇鐢ㄦ槸鍚﹀悎鐞嗭紙"鍥犳"銆?鐒惰€?鍓嶆槸鍚︽湁鍓嶆彁锛夈€?        """
        if not report:
            return 0.0

        # Simple contradiction keyword pairs.
        contradiction_pairs = [
            ("是", "不是"),
            ("可以", "不可以"),
            ("会", "不会"),
            ("支持", "反对"),
            ("增加", "减少"),
            ("improve", "worsen"),
            ("increase", "decrease"),
            ("positive", "negative"),
        ]

        sentences = re.split(r"[銆傦紒锛焅n]", report)
        sentences = [s.strip() for s in sentences if s.strip()]
        if not sentences:
            return 0.0

        contradiction_count = 0
        for sentence in sentences:
            for a, b in contradiction_pairs:
                if a in sentence and b in sentence:
                    # 鏇翠弗鏍肩殑妫€鏌ワ細纭繚瀹冧滑涔嬮棿娌℃湁鍚﹀畾璇嶅垎闅?                    contradiction_count += 1
                    break

        # Reward minimal discourse connectives.
        connectives = ["因此", "所以", "然而", "但是", "首先", "其次", "综上所述", "therefore", "however"]
        connective_count = sum(1 for c in connectives if c in report)
        connective_bonus = min(0.1, connective_count * 0.01)

        base_score = 1.0 - (contradiction_count / max(len(sentences), 1))
        return min(1.0, max(0.0, base_score + connective_bonus))

    # -----------------------------------------------------------------------
    # 5. 瀹屽鎬?(Comprehensiveness)
    # -----------------------------------------------------------------------
    @staticmethod
    def comprehensiveness(report: str, expected_topics: list[str] | None = None) -> float:
        """
        璁＄畻鎶ュ憡瀵规湡鏈涗富棰樼殑瑕嗙洊绋嬪害銆?        """
        if not expected_topics:
            return 0.0

        report_lower = report.lower()
        covered = 0
        for topic in expected_topics:
            if topic.lower() in report_lower:
                covered += 1

        return covered / len(expected_topics) if expected_topics else 0.0

    # -----------------------------------------------------------------------
    # 6. 缁煎悎寰楀垎 (Composite Score)
    # -----------------------------------------------------------------------
    @staticmethod
    def composite_score(
        metrics: dict[str, float],
        weights: dict[str, float] | None = None,
    ) -> float:
        """
        鍩轰簬澶氱淮搴︽寚鏍囧拰鏉冮噸璁＄畻鍔犳潈缁煎悎寰楀垎銆?
        榛樿鏉冮噸涓?Red Agent 鐨勪簲缁村害瀵归綈锛?        - factual_accuracy: 0.25
        - logical_consistency: 0.20
        - citation_coverage: 0.20
        - bias (1 - hallucination_rate 浣滀负浠ｇ悊): 0.20
        - comprehensiveness: 0.15
        """
        default_weights = {
            "factual_accuracy": 0.25,
            "logical_consistency": 0.20,
            "citation_coverage": 0.20,
            "bias": 0.20,
            "comprehensiveness": 0.15,
        }

        w = weights if weights is not None else default_weights
        total_score = 0.0
        total_weight = 0.0

        for key, weight in w.items():
            value = metrics.get(key, 0.0)
            total_score += value * weight
            total_weight += weight

        return total_score / total_weight if total_weight > 0 else 0.0

    # -----------------------------------------------------------------------
    # 7. 鏁堢巼鎸囨爣 (Efficiency)
    # -----------------------------------------------------------------------
    @staticmethod
    def efficiency_score(
        num_turns: int,
        target_turns: float = 8.0,
        slope: float = 0.5,
        max_bonus: float = 0.5,
    ) -> float:
        """
        鍩轰簬 sigmoid 鐨勬晥鐜囧鍔卞垎鏁般€?
        鍏紡锛歮ax_bonus * sigmoid(slope * (target_turns - num_turns))
        """
        sigmoid = 1.0 / (1.0 + math.exp(-slope * (target_turns - num_turns)))
        return max_bonus * sigmoid

