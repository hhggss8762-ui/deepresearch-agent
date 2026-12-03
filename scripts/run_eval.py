#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/run_eval.py
================================================================================
标准评测集入口脚本（合并了原 run_evaluation.py）。

支持:
  --benchmark research_bench : 自建深度研究评测集（规则指标）
  --benchmark hotpotqa      : 公共多跳 QA 评测集（EM/F1）

Usage:
    python scripts/run_eval.py --benchmark research_bench --num_questions 20
    python scripts/run_eval.py --benchmark hotpotqa --num_questions 100
================================================================================
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.runner import initialize_modules, load_config, run_research, setup_logging
from evaluation.benchmarks.research_bench import ResearchBench
from evaluation.benchmarks.research_bench_with_refs import ResearchBenchWithRefs
from evaluation.benchmarks.hotpotqa import HotpotQABenchmark
from evaluation.benchmarks.deepresearch_bench import DeepResearchBench
from evaluation.report import EvaluationReport


def _build_ref_augmented_query(query: str, references: list[dict[str, Any]] | None) -> str:
    """
    Inject benchmark-provided references into the query prompt so KB-first evidence
    can be consumed directly by the report generator.
    """
    refs = references or []
    if not refs:
        return query
    lines = [query, "", "参考资料（优先使用并在正文中引用 [R1]/[R2]...）:"]
    for idx, r in enumerate(refs, start=1):
        rid = f"R{idx}"
        title = str(r.get("title") or "")
        url = str(r.get("url") or "")
        excerpt = str(r.get("excerpt") or "")
        lines.append(f"[{rid}] {title}")
        if url:
            lines.append(f"URL: {url}")
        if excerpt:
            lines.append(f"摘要: {excerpt}")
    lines.extend(
        [
            "",
            "输出要求:",
            "1) 给出结构化分析结论；2) 对关键判断添加 [R#] 引用；3) 若证据不足，明确写出不确定项。",
        ]
    )
    return "\n".join(lines)


def _extract_runtime_signals(report_text: str) -> dict[str, Any]:
    """
    Extract lightweight runtime diagnostics from final markdown report text.
    Backward-compatible: returns defaults when fields are missing.
    """
    text = report_text or ""
    signal: dict[str, Any] = {
        "source_total": 0,
        "web_source_count": 0,
        "kb_source_count": 0,
        "system_source_count": 0,
        "dispatch_error_by_stage": {},
        "dispatch_error_by_type": {},
    }
    if not text:
        return signal

    # Count markdown references from "参考来源" section lines like:
    # 1. [title](url) — snippet
    src_lines = re.findall(r"^\s*\d+\.\s*\[(.*?)\]\((.*?)\)\s*[-—].*$", text, flags=re.M)
    signal["source_total"] = len(src_lines)
    for title, url in src_lines:
        t = (title or "").lower()
        u = (url or "").lower()
        if "system_dispatch_diagnostics" in t:
            signal["system_source_count"] += 1
            continue
        if u.startswith("http://") or u.startswith("https://"):
            signal["web_source_count"] += 1
        else:
            signal["kb_source_count"] += 1

    # Preferred path: parse structured "## Runtime Diagnostics" json block.
    m_diag = re.search(
        r"##\s*Runtime Diagnostics\s*```json\s*(\{.*?\})\s*```",
        text,
        flags=re.S | re.I,
    )
    if m_diag:
        try:
            diag_obj = json.loads(m_diag.group(1))
            dispatch = diag_obj.get("dispatch_diagnostics") or []
            stage_counter: dict[str, int] = {}
            type_counter: dict[str, int] = {}
            for d in dispatch:
                st = str(d.get("error_stage") or "unknown")
                tp = str(d.get("error_type") or "unknown")
                stage_counter[st] = stage_counter.get(st, 0) + 1
                type_counter[tp] = type_counter.get(tp, 0) + 1
            signal["dispatch_error_by_stage"] = stage_counter
            signal["dispatch_error_by_type"] = type_counter
            return signal
        except Exception:
            pass

    # Fallback: parse diagnostics from legacy source snippet text.
    m_stage = re.search(r"'error_by_stage'\s*:\s*(\{.*?\})", text, flags=re.S)
    m_type = re.search(r"'error_by_type'\s*:\s*(\{.*?\})", text, flags=re.S)
    for key, m in (("dispatch_error_by_stage", m_stage), ("dispatch_error_by_type", m_type)):
        if not m:
            continue
        raw = m.group(1)
        try:
            cleaned = raw.replace("'", '"')
            signal[key] = json.loads(cleaned)
        except Exception:
            signal[key] = {"_raw": raw[:500]}
    return signal


def _extract_span_citation_metrics(report_text: str) -> dict[str, Any]:
    """
    Lightweight span-level grounding proxy from report text.
    - claim_sentence_count: number of candidate claim sentences
    - supported_sentence_count: sentences with inline citation markers
    - weak_claim_ratio: 1 - supported/claims
    - support_span_density: citation markers per 1k chars
    """
    text = report_text or ""
    if not text.strip():
        return {
            "claim_sentence_count": 0,
            "supported_sentence_count": 0,
            "weak_claim_ratio": 1.0,
            "support_span_density": 0.0,
            "span_level_support_score": 0.0,
        }
    # Split sentences (Chinese + English punctuation)
    sents = [s.strip() for s in re.split(r"[。！？!?;\n]+", text) if s.strip()]
    claim_sents = [s for s in sents if len(s) >= 20]
    supported = 0
    citation_marker_cnt = 0
    for s in claim_sents:
        markers = re.findall(r"\[(?:R\d+|\d+)\]|\(source[:：]?[^\)]{1,30}\)", s, flags=re.I)
        if markers:
            supported += 1
            citation_marker_cnt += len(markers)
    claim_cnt = len(claim_sents)
    weak_ratio = 1.0 - (supported / claim_cnt) if claim_cnt > 0 else 1.0
    density = citation_marker_cnt / max(1.0, len(text) / 1000.0)
    # normalized proxy score
    score = max(0.0, min(1.0, (supported / claim_cnt if claim_cnt else 0.0) * 0.8 + min(density / 6.0, 1.0) * 0.2))
    return {
        "claim_sentence_count": claim_cnt,
        "supported_sentence_count": supported,
        "weak_claim_ratio": weak_ratio,
        "support_span_density": density,
        "span_level_support_score": score,
    }


def _build_claim_citation_map_from_report(report_text: str) -> dict[str, Any]:
    """
    Build a lightweight claim_citation_map with span-level support from report text.
    Schema is compatible with downstream analyzers and can be replaced by real claim map artifacts.
    """
    text = report_text or ""
    sents = [s.strip() for s in re.split(r"[。！？!?;\n]+", text) if s.strip()]
    claims: list[dict[str, Any]] = []
    span_support: list[dict[str, Any]] = []
    for idx, s in enumerate(sents, start=1):
        if len(s) < 20:
            continue
        markers = re.findall(r"\[(?:R\d+|\d+)\]|\(source[:：]?[^\)]{1,30}\)", s, flags=re.I)
        support_score = 1.0 if markers else 0.0
        claim_id = f"claim_{idx}"
        claims.append(
            {
                "claim_id": claim_id,
                "claim_text": s,
                "support_score": support_score,
                "citations": markers,
            }
        )
        span_support.append(
            {
                "claim_id": claim_id,
                "support_span_text": s[:220],
                "support_score": support_score,
                "citation_markers": markers,
            }
        )
    weak_ratio = 1.0
    if claims:
        weak_ratio = 1.0 - (sum(1 for c in claims if (c.get("support_score", 0.0) or 0.0) >= 0.5) / len(claims))
    return {
        "claims": claims,
        "span_support": span_support,
        "summary": {
            "num_claims": len(claims),
            "num_supported_claims": sum(1 for c in claims if (c.get("support_score", 0.0) or 0.0) >= 0.5),
            "weak_claim_ratio": weak_ratio,
        },
        "note": "auto_built_from_report_text_for_eval_path",
    }


def _find_latest_eval_report(output_dir: Path, evaluation_name: str) -> Path | None:
    pattern = f"{evaluation_name}_*.json"
    files = sorted(output_dir.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    return files[0] if files else None


def _summary_delta_vs_previous(output_dir: Path, evaluation_name: str, current_summary: dict[str, Any]) -> dict[str, Any] | None:
    prev_path = _find_latest_eval_report(output_dir, evaluation_name)
    if prev_path is None:
        return None
    try:
        prev = json.loads(prev_path.read_text(encoding="utf-8"))
        prev_summary = prev.get("summary") or {}
    except Exception:
        return None

    delta_keys = [
        "average_composite",
        "kb_hit_before_web_rate",
        "web_trigger_rate",
        "web_usefulness_rate",
        "fallback_rate",
        "retry_rate",
        "convergence_rate",
        "avg_weak_claim_ratio",
        "avg_span_level_support_score",
    ]
    delta: dict[str, Any] = {"previous_report": str(prev_path)}
    for k in delta_keys:
        cur = current_summary.get(k)
        prv = prev_summary.get(k)
        if isinstance(cur, (int, float)) and isinstance(prv, (int, float)):
            delta[k] = {"current": cur, "previous": prv, "delta": cur - prv}
    return delta


def _safe_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _build_unified_candidates_from_report_text(report_text: str) -> list[dict[str, Any]]:
    """
    Lightweight fallback: reconstruct evidence candidates from markdown references.
    """
    text = report_text or ""
    src_lines = re.findall(r"^\s*\d+\.\s*\[(.*?)\]\((.*?)\)\s*[-—]\s*(.*)$", text, flags=re.M)
    candidates: list[dict[str, Any]] = []
    for idx, (title, url, snippet) in enumerate(src_lines, start=1):
        source_origin = "web" if str(url).startswith(("http://", "https://")) else "kb"
        candidates.append(
            {
                "candidate_id": f"cand_{idx}",
                "rank": idx,
                "score": None,
                "content": snippet,
                "source_origin": source_origin,
                "title": title,
                "url": url,
                "metadata": {},
                "provenance": {"from": "report_references"},
            }
        )
    return candidates


def _write_question_artifacts(
    artifact_root: Path,
    benchmark: str,
    question: dict[str, Any],
    report_text: str,
    eval_result: dict[str, Any],
) -> dict[str, str]:
    qid = str(question.get("id") or question.get("question_id") or "unknown")
    qdir = artifact_root / benchmark / qid
    qdir.mkdir(parents=True, exist_ok=True)

    runtime_signals = eval_result.get("runtime_signals") or {}
    unified_candidates = _build_unified_candidates_from_report_text(report_text)
    web_candidates = [c for c in unified_candidates if c.get("source_origin") == "web"]
    kb_candidates = [c for c in unified_candidates if c.get("source_origin") == "kb"]
    kb_first_hit = len(kb_candidates) > 0
    web_triggered = len(web_candidates) > 0
    need_web_expand = (not kb_first_hit) or bool(runtime_signals.get("dispatch_error_by_stage", {}).get("search", 0))
    web_useful = web_triggered and float(eval_result.get("composite_score", 0.0) or 0.0) >= 0.5

    question_obj = {
        "question_id": qid,
        "query": question.get("query"),
        "domain": question.get("domain"),
        "benchmark": benchmark,
        "references": question.get("references", []),
    }
    route_decision = {
        "route": "KB_THEN_WEB",
        "reason": "fallback_default_in_eval_path",
        "query_type": "research",
        "kb_first_hit": kb_first_hit,
        "need_web_expand": need_web_expand,
    }
    sufficiency_judgment = {
        "is_sufficient": kb_first_hit and (not need_web_expand),
        "need_web_search": need_web_expand or web_triggered,
        "reason": "heuristic_from_runtime_signals",
        "runtime_signals": runtime_signals,
        "kb_first_hit": kb_first_hit,
        "web_triggered": web_triggered,
        "web_useful": web_useful,
    }
    dispatch_diagnostics = {
        "error_by_stage": runtime_signals.get("dispatch_error_by_stage", {}),
        "error_by_type": runtime_signals.get("dispatch_error_by_type", {}),
    }

    files = {
        "question": qdir / "question.json",
        "route_decision": qdir / "route_decision.json",
        "sufficiency_judgment": qdir / "sufficiency_judgment.json",
        "kb_first_decision": qdir / "kb_first_decision.json",
        "search_results": qdir / "search_results.json",
        "source_documents": qdir / "source_documents.json",
        "unified_evidence_candidates": qdir / "unified_evidence_candidates.json",
        "claim_citation_map": qdir / "claim_citation_map.json",
        "dispatch_diagnostics": qdir / "dispatch_diagnostics.json",
        "final_report": qdir / "final_report.md",
        "eval_result": qdir / "eval_result.json",
    }
    _safe_write_json(files["question"], question_obj)
    _safe_write_json(files["route_decision"], route_decision)
    _safe_write_json(files["sufficiency_judgment"], sufficiency_judgment)
    _safe_write_json(files["search_results"], {"results": web_candidates})
    _safe_write_json(files["source_documents"], {"documents": unified_candidates})
    _safe_write_json(files["unified_evidence_candidates"], {"candidates": unified_candidates})
    _safe_write_json(files["claim_citation_map"], _build_claim_citation_map_from_report(report_text))
    _safe_write_json(files["dispatch_diagnostics"], dispatch_diagnostics)
    _safe_write_json(
        files["kb_first_decision"],
        {
            "kb_first_hit": kb_first_hit,
            "need_web_expand": need_web_expand,
            "web_triggered": web_triggered,
            "web_useful": web_useful,
            "kb_candidate_count": len(kb_candidates),
            "web_candidate_count": len(web_candidates),
        },
    )
    files["final_report"].write_text(report_text or "", encoding="utf-8")
    _safe_write_json(files["eval_result"], eval_result)
    return {k: str(v) for k, v in files.items()}


def _compute_process_metrics(details: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(details) or 1
    kb_hit_before_web = 0
    web_trigger = 0
    web_useful = 0
    fallback_cnt = 0
    retry_cnt = 0
    replan_cnt = 0
    red_blue_rounds_sum = 0.0
    kb_total = 0
    web_total = 0
    weak_claim_ratio_sum = 0.0
    span_support_score_sum = 0.0
    span_metric_count = 0
    for d in details:
        rs = d.get("runtime_signals") or {}
        ap = d.get("artifact_paths") or {}
        kb = int(rs.get("kb_source_count", 0) or 0)
        web = int(rs.get("web_source_count", 0) or 0)
        kb_first_file = ap.get("route_decision")
        if kb_first_file:
            try:
                rj = json.loads(Path(kb_first_file).read_text(encoding="utf-8"))
                if "kb_first_hit" in rj:
                    kb = max(kb, 1 if rj.get("kb_first_hit") else 0)
            except Exception:
                pass
        kb_total += kb
        web_total += web
        if kb > 0 and web == 0:
            kb_hit_before_web += 1
        if web > 0:
            web_trigger += 1
            # weak proxy: web contributes and score is above 0.5
            if float(d.get("composite_score", 0.0) or 0.0) >= 0.5:
                web_useful += 1
        err_stage = rs.get("dispatch_error_by_stage") or {}
        err_type = rs.get("dispatch_error_by_type") or {}
        fallback_cnt += int(sum(err_stage.values()) > 0)
        retry_cnt += int(err_type.get("network_timeout", 0) or 0)
        # weak proxy from report meta if available
        replan_cnt += int(d.get("num_replan", 0) or 0)
        red_blue_rounds_sum += float(d.get("adversarial_rounds", 0) or 0.0)
        sm = d.get("span_metrics") or {}
        if sm:
            weak_claim_ratio_sum += float(sm.get("weak_claim_ratio", 1.0) or 1.0)
            span_support_score_sum += float(sm.get("span_level_support_score", 0.0) or 0.0)
            span_metric_count += 1
    ratio = (kb_total / web_total) if web_total > 0 else None
    return {
        "kb_hit_before_web_rate": kb_hit_before_web / n,
        "web_trigger_rate": web_trigger / n,
        "web_usefulness_rate": (web_useful / web_trigger) if web_trigger > 0 else 0.0,
        "fallback_rate": fallback_cnt / n,
        "retry_rate": retry_cnt / n,
        "replan_rate": replan_cnt / n,
        "avg_red_blue_rounds": red_blue_rounds_sum / n,
        "convergence_rate": 1.0 - (fallback_cnt / n),
        "kb_web_evidence_ratio": ratio,
        "avg_weak_claim_ratio": (weak_claim_ratio_sum / span_metric_count) if span_metric_count else None,
        "avg_span_level_support_score": (span_support_score_sum / span_metric_count) if span_metric_count else None,
    }


def evaluate_research_bench(
    num_questions: int,
    domain: str | None,
    config: dict,
    artifact_root: Path | None = None,
) -> EvaluationReport:
    """在 ResearchBench 上运行评测。"""
    logger = logging.getLogger("run_eval")
    bench = ResearchBench()
    questions = bench.get_questions(domain=domain, n=num_questions)
    logger.info(f"ResearchBench 加载 {len(questions)} 道题目")

    modules = initialize_modules(config)
    report = EvaluationReport(name="ResearchBench_Evaluation", num_questions=len(questions))

    for idx, q in enumerate(questions, 1):
        qid = q["id"]
        query = q["query"]
        logger.info(f"[{idx}/{len(questions)}] 评测题目: {qid}")

        start = time.time()
        try:
            report_text = asyncio.run(run_research(query, config, modules))
            elapsed = time.time() - start

            eval_result = bench.evaluate_report(report_text, qid)
            eval_result["elapsed_seconds"] = elapsed
            eval_result["runtime_signals"] = _extract_runtime_signals(report_text)
            eval_result["span_metrics"] = _extract_span_citation_metrics(report_text)
            if artifact_root is not None:
                eval_result["artifact_paths"] = _write_question_artifacts(
                    artifact_root=artifact_root,
                    benchmark="research_bench",
                    question=q,
                    report_text=report_text,
                    eval_result=eval_result,
                )
            report.add_detail(eval_result)
            logger.info(f"  → composite={eval_result['composite_score']:.3f}, time={elapsed:.1f}s")
        except Exception as e:
            logger.warning(f"  → FAILED: {e}")
            report.add_detail({
                "question_id": qid,
                "error": str(e),
                "composite_score": 0.0,
            })

    # 汇总
    valid_scores = [d["composite_score"] for d in report.details if "composite_score" in d]
    report.set_summary({
        "average_composite": sum(valid_scores) / len(valid_scores) if valid_scores else 0.0,
        "num_success": len([d for d in report.details if "error" not in d]),
        "num_failed": len([d for d in report.details if "error" in d]),
        **_compute_process_metrics(report.details),
    })

    return report


def evaluate_research_bench_with_refs(
    num_questions: int,
    domain: str | None,
    config: dict,
    artifact_root: Path | None = None,
) -> EvaluationReport:
    """Run evaluation on reference-backed benchmark."""
    logger = logging.getLogger("run_eval")
    bench = ResearchBenchWithRefs()
    questions = bench.get_questions(domain=domain, n=num_questions)
    logger.info(f"ResearchBenchWithRefs loaded {len(questions)} questions")

    modules = initialize_modules(config)
    report = EvaluationReport(name="ResearchBenchWithRefs_Evaluation", num_questions=len(questions))

    for idx, q in enumerate(questions, 1):
        qid = q["id"]
        query = _build_ref_augmented_query(str(q["query"]), q.get("references") or [])
        logger.info(f"[{idx}/{len(questions)}] evaluate question: {qid}")
        start = time.time()
        try:
            report_text = asyncio.run(run_research(query, config, modules))
            elapsed = time.time() - start
            eval_result = bench.evaluate_report(report_text, qid)
            eval_result["elapsed_seconds"] = elapsed
            eval_result["runtime_signals"] = _extract_runtime_signals(report_text)
            eval_result["span_metrics"] = _extract_span_citation_metrics(report_text)
            if artifact_root is not None:
                eval_result["artifact_paths"] = _write_question_artifacts(
                    artifact_root=artifact_root,
                    benchmark="research_bench_with_refs",
                    question=q,
                    report_text=report_text,
                    eval_result=eval_result,
                )
            report.add_detail(eval_result)
            logger.info(f"  -> composite={eval_result['composite_score']:.3f}, time={elapsed:.1f}s")
        except Exception as e:
            logger.warning(f"  -> FAILED: {e}")
            report.add_detail({"question_id": qid, "error": str(e), "composite_score": 0.0})

    valid_scores = [d["composite_score"] for d in report.details if "composite_score" in d]
    report.set_summary(
        {
            "average_composite": sum(valid_scores) / len(valid_scores) if valid_scores else 0.0,
            "num_success": len([d for d in report.details if "error" not in d]),
            "num_failed": len([d for d in report.details if "error" in d]),
            "benchmark_version": getattr(bench, "version", "unknown"),
            **_compute_process_metrics(report.details),
        }
    )
    return report


def evaluate_hotpotqa(
    num_questions: int,
    config: dict,
    use_mock: bool = False,
    artifact_root: Path | None = None,
) -> EvaluationReport:
    """在 HotpotQA 上运行评测（深度研究变体：评估完整报告质量）。"""
    logger = logging.getLogger("run_eval")
    bench = HotpotQABenchmark(use_mock=use_mock)
    questions = bench.get_samples(n=num_questions, shuffle=True)
    logger.info(f"HotpotQA 加载 {len(questions)} 道题目")

    modules = initialize_modules(config)
    report = EvaluationReport(name="HotpotQA_DeepResearch_Evaluation", num_questions=len(questions))

    predictions = []
    for idx, q in enumerate(questions, 1):
        query = q["query"]
        gold = q["expected_answer"]
        logger.info(f"[{idx}/{len(questions)}] 评测: {query[:60]}...")

        try:
            report_text = asyncio.run(run_research(query, config, modules))
            pred_answer = report_text.strip().split("\n")[0] if report_text.strip() else ""
        except Exception as e:
            logger.warning(f"  → FAILED: {e}")
            logger.exception("  full traceback for hotpotqa failure")
            pred_answer = ""
            report_text = ""

        predictions.append({
            "query_id": idx,
            "prediction": pred_answer,
            "gold": gold,
            "report": report_text,
        })

        depth = bench.evaluate_report(report_text, gold) if report_text else {}
        report.add_detail({
            "query_id": idx,
            "query": query,
            "prediction": pred_answer,
            "gold": gold,
            "depth_metrics": depth,
            "runtime_signals": _extract_runtime_signals(report_text),
            "span_metrics": _extract_span_citation_metrics(report_text),
        })

    metrics = bench.evaluate(predictions, metrics=["em", "f1", "pass@1"])
    report.set_summary(metrics)

    return report


def evaluate_deepresearch_bench(
    num_questions: int,
    config: dict,
    artifact_root: Path | None = None,
    hf_dataset_id: str = "muset-ai/DeepResearch-Bench-Dataset",
    hf_split: str = "train",
    local_dataset_path: str | None = None,
) -> EvaluationReport:
    """
    Evaluate on DeepResearch Bench dataset.
    Scoring uses reference-article coverage proxies:
      - gold_entity_coverage
      - semantic_gold_coverage
    """
    logger = logging.getLogger("run_eval")
    bench = DeepResearchBench(
        hf_dataset_id=hf_dataset_id,
        split=hf_split,
        local_path=local_dataset_path,
    )
    questions = bench.get_samples(n=num_questions)
    logger.info(f"DeepResearchBench loaded {len(questions)} samples")

    modules = initialize_modules(config)
    report = EvaluationReport(name="DeepResearchBench_Evaluation", num_questions=len(questions))

    # Reuse existing report-level coverage metrics from HotpotQA adapter.
    cov_bench = HotpotQABenchmark(use_mock=True)
    for idx, q in enumerate(questions, 1):
        qid = q["id"]
        query = q["query"]
        reference = q["reference"]
        logger.info(f"[{idx}/{len(questions)}] evaluate sample: {qid}")
        start = time.time()
        try:
            report_text = asyncio.run(run_research(query, config, modules))
            elapsed = time.time() - start
            # Reference articles can be very long; truncate for stable embedding-based metrics.
            reference_for_eval = reference[:12000]
            metrics = cov_bench.evaluate_report(report_text, reference_for_eval)
            detail = {
                "question_id": qid,
                "elapsed_seconds": elapsed,
                "reference_length": len(reference),
                "reference_eval_length": len(reference_for_eval),
                "report_length": len(report_text or ""),
                "metrics": metrics,
                "composite_score": (
                    0.5 * float(metrics.get("gold_entity_coverage", 0.0))
                    + 0.5 * float(metrics.get("semantic_gold_coverage", 0.0))
                ),
                "runtime_signals": _extract_runtime_signals(report_text),
                "span_metrics": _extract_span_citation_metrics(report_text),
            }
            if artifact_root is not None:
                wrapped_question = {
                    "id": qid,
                    "query": query,
                    "domain": "deepresearch_bench",
                    "references": [
                        {
                            "ref_id": f"{qid}_ref",
                            "title": "DeepResearchBench reference article",
                            "url": "",
                            "excerpt": reference[:3000],
                        }
                    ],
                }
                detail["artifact_paths"] = _write_question_artifacts(
                    artifact_root=artifact_root,
                    benchmark="deepresearch_bench",
                    question=wrapped_question,
                    report_text=report_text,
                    eval_result=detail,
                )
            report.add_detail(detail)
            logger.info(f"  -> composite={detail['composite_score']:.3f}, time={elapsed:.1f}s")
        except Exception as e:
            logger.warning(f"  -> FAILED: {e}")
            report.add_detail({"question_id": qid, "error": str(e), "composite_score": 0.0})

    valid_scores = [d["composite_score"] for d in report.details if "composite_score" in d]
    report.set_summary(
        {
            "average_composite": sum(valid_scores) / len(valid_scores) if valid_scores else 0.0,
            "num_success": len([d for d in report.details if "error" not in d]),
            "num_failed": len([d for d in report.details if "error" in d]),
            **_compute_process_metrics(report.details),
        }
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="DeepResearch Agent 标准评测脚本")
    parser.add_argument("--benchmark", type=str, choices=["research_bench", "research_bench_with_refs", "hotpotqa", "deepresearch_bench"],
                        required=True, help="评测基准")
    parser.add_argument("--num_questions", type=int, default=20, help="评测题目数量")
    parser.add_argument("--domain", type=str, default=None, help="领域过滤（仅 ResearchBench）")
    parser.add_argument("--use_mock", action="store_true", help="使用内置 mock 数据（仅 HotpotQA，用于流程验证）")
    parser.add_argument("--config", type=str, default=None, help="配置文件路径")
    parser.add_argument("--output_dir", type=str, default="outputs/evaluation", help="输出目录")
    parser.add_argument("--artifact_dir", type=str, default=None, help="每题结构化 artifacts 输出目录")
    parser.add_argument("--hf_dataset_id", type=str, default="muset-ai/DeepResearch-Bench-Dataset", help="DeepResearchBench HF dataset id")
    parser.add_argument("--hf_split", type=str, default="train", help="DeepResearchBench HF split")
    parser.add_argument("--dataset_path", type=str, default=None, help="DeepResearchBench local json/jsonl path")
    parser.add_argument("--log_level", type=str, default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args()

    setup_logging(args.log_level)
    logger = logging.getLogger("main")

    config = load_config(args.config)
    logger.info(f"配置加载完成: {args.config or 'configs/default.yaml'}")
    artifact_root = Path(args.artifact_dir).expanduser().resolve() if args.artifact_dir else (
        Path(args.output_dir).expanduser().resolve() / "question_artifacts" / datetime.now().strftime("%Y%m%d_%H%M%S")
    )

    if args.benchmark == "research_bench":
        report = evaluate_research_bench(args.num_questions, args.domain, config, artifact_root=artifact_root)
    elif args.benchmark == "research_bench_with_refs":
        report = evaluate_research_bench_with_refs(args.num_questions, args.domain, config, artifact_root=artifact_root)
    elif args.benchmark == "hotpotqa":
        report = evaluate_hotpotqa(args.num_questions, config, use_mock=args.use_mock, artifact_root=artifact_root)
    elif args.benchmark == "deepresearch_bench":
        report = evaluate_deepresearch_bench(
            args.num_questions,
            config,
            artifact_root=artifact_root,
            hf_dataset_id=args.hf_dataset_id,
            hf_split=args.hf_split,
            local_dataset_path=args.dataset_path,
        )
    else:
        raise ValueError(f"未知基准: {args.benchmark}")

    output_dir = Path(args.output_dir).expanduser().resolve()
    delta = _summary_delta_vs_previous(output_dir, report.name, report.summary)
    if delta is not None:
        report.summary["delta_vs_previous"] = delta

    filepath = report.save(args.output_dir)
    logger.info(f"评测报告已保存: {filepath}")
    logger.info(f"题目级 artifacts 根目录: {artifact_root}")

    print("\n" + "=" * 60)
    print("评测摘要")
    print("=" * 60)
    print(json.dumps(report.summary, ensure_ascii=False, indent=2))
    print("=" * 60)


if __name__ == "__main__":
    main()
