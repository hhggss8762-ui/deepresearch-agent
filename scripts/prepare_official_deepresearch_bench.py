#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Prepare official DeepResearch Bench inputs for this project.

This script does two things:
1. Export official-style `query.jsonl` from the HF dataset or a local dataset file.
2. Optionally run this agent on those prompts and emit official-style
   `raw_data/<model_name>.jsonl` records:

   {"id": "...", "prompt": "...", "article": "..."}

The output directory layout intentionally mirrors the official repository's
expected structure so the data can be copied or synced directly later:

<benchmark_root>/
  data/
    prompt_data/query.jsonl
    test_data/raw_data/<model_name>.jsonl
    test_data/report_backups/<model_name>/<id>.md
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import re
import sys
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from unittest.mock import patch

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.api_usage import ApiUsage, RequestBudgetExceeded, exclusive_run
from evaluation.benchmarks.deepresearch_bench import DeepResearchBench
from src.core.runner import initialize_modules, load_config, run_research, setup_logging
from src.utils.env_config import get_env


def _load_samples_from_artifact_root(artifact_root: Path, n: int) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    for question_file in sorted(artifact_root.rglob("question.json")):
        report_file = question_file.with_name("final_report.md")
        if not report_file.exists():
            continue
        payload = json.loads(question_file.read_text(encoding="utf-8"))
        samples.append(
            {
                "id": str(payload.get("question_id") or payload.get("id") or len(samples)),
                "query": str(payload.get("query") or payload.get("prompt") or "").strip(),
                "reference": "",
                "report": report_file.read_text(encoding="utf-8"),
            }
        )
        if len(samples) >= n:
            break
    return samples


def _detect_language(text: str) -> str:
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    return "zh" if cjk >= max(1, len(text) // 20) else "en"


def _json_dumps(row: dict[str, Any]) -> str:
    return json.dumps(row, ensure_ascii=False)


def _official_dirs(benchmark_root: Path) -> dict[str, Path]:
    prompt_dir = benchmark_root / "data" / "prompt_data"
    raw_dir = benchmark_root / "data" / "test_data" / "raw_data"
    backup_dir = benchmark_root / "data" / "test_data" / "report_backups"
    meta_dir = benchmark_root / "data" / "test_data" / "manifests"
    for path in (prompt_dir, raw_dir, backup_dir, meta_dir):
        path.mkdir(parents=True, exist_ok=True)
    return {
        "prompt_dir": prompt_dir,
        "raw_dir": raw_dir,
        "backup_dir": backup_dir,
        "meta_dir": meta_dir,
    }


def _atomic_write(path: Path, text: str) -> None:
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(text, encoding="utf-8")
    pending.replace(path)


def _query_rows(samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    ids = set()
    for sample in samples:
        qid = str(sample["id"])
        if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", qid) or qid.endswith(".") or qid in ids:
            raise ValueError(f"Invalid or duplicate question ID: {qid!r}")
        ids.add(qid)
        query = sample["query"]
        if not query.strip():
            raise ValueError(f"Question {qid} has an empty prompt")
        rows.append({"id": qid, "prompt": query, "language": sample.get("language") or _detect_language(query)})
    return rows


def export_queries(
    samples: list[dict[str, Any]], query_path: Path, overwrite: bool, *, resume: bool = False
) -> None:
    rows = _query_rows(samples)
    if resume and query_path.exists():
        previous = [json.loads(line) for line in query_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if previous != rows:
            raise ValueError("Resume requires the same question IDs, prompts, languages and order. Use a new benchmark root.")
        return
    if query_path.exists() and not overwrite:
        raise FileExistsError(
            f"{query_path} already exists. Pass --overwrite-queries to replace it."
        )
    _atomic_write(query_path, "".join(_json_dumps(row) + "\n" for row in rows))


def _legacy_status(article: str) -> str:
    if not article.strip() or any(marker in article for marker in (
        "Research failed due to persistent errors or global timeout.",
        "Report generation failed unexpectedly.",
    )):
        return "failed"
    if "> 研究已达到全局超时" in article or re.search(r"(?m)^Synthesis (?:timed out|error:|failed\.)", article):
        return "partial"
    return "completed"


def _load_completed(raw_data_path: Path, prompts: dict[str, str]) -> dict[str, dict]:
    if not raw_data_path.exists():
        return {}
    completed = {}
    text = raw_data_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if number == len(lines) and not text.endswith("\n"):
                break
            raise ValueError(f"Invalid report JSONL at line {number}") from None
        qid = str(row["id"])
        if qid not in prompts or row.get("prompt") != prompts[qid] or qid in completed:
            raise ValueError(f"Report {qid} does not match the frozen question set, or its ID is duplicated.")
        article = row.get("article")
        if isinstance(article, str) and _legacy_status(article) == "completed":
            completed[qid] = {"id": qid, "prompt": prompts[qid], "article": article}
    return completed


def _run_identity(config_path: str | None) -> dict:
    path = Path(config_path or PROJECT_ROOT / "configs/default.yaml").resolve()
    config = load_config(str(path))
    model = config.get("model", {})
    names = set(model.get("backend_mapping", {}).values()) | {model.get("backend", "vllm")}
    providers = {}
    for name in sorted(names):
        prefix = name.upper()
        endpoint = urlsplit(get_env(f"{prefix}_BASE_URL", ""))
        providers[name] = {"host": endpoint.hostname, "path": endpoint.path, "model": get_env(f"{prefix}_MODEL")}
    return {"config_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "providers": providers}


@contextmanager
def _meter_generation(usage: ApiUsage):
    from openai.resources.chat.completions import Completions
    from src.tools.browser import BrowserTool
    from src.tools.web_search import WebSearchTool

    create = Completions.create
    search = WebSearchTool._bocha_execute
    read = BrowserTool._fetch_with_jina

    def complete(resource, *args, **kwargs):
        provider = "generation_llm"
        number = usage.reserve(provider, "chat")
        try:
            client = resource._client.with_options(max_retries=0)
            kwargs.setdefault("timeout", 165 if kwargs.get("max_tokens", 0) > 8000 else 100)
            result = create(client.chat.completions, *args, **kwargs)
        except Exception as exc:
            usage.record(provider, number, status=getattr(exc, "status_code", None), error_type=type(exc).__name__)
            raise
        tokens = result.usage.model_dump(exclude_none=True) if result.usage else None
        usage.record(provider, number, status=200, model=result.model, usage=tokens)
        return result

    async def metered_search(tool, query, top_n):
        number = usage.reserve("bocha", "search")
        result = await search(tool, query, top_n)
        usage.record("bocha", number, success="error" not in result)
        return result

    async def metered_read(tool, url):
        number = usage.reserve("generation_reader", "read")
        try:
            result = await read(tool, url)
        except Exception as exc:
            usage.record("generation_reader", number, error_type=type(exc).__name__)
            raise
        usage.record("generation_reader", number, success=bool(result))
        return result

    with (
        patch.object(Completions, "create", complete),
        patch.object(WebSearchTool, "_bocha_execute", metered_search),
        patch.object(BrowserTool, "_fetch_with_jina", metered_read),
    ):
        yield


def generate_articles(
    samples: list[dict[str, Any]],
    raw_data_path: Path,
    backup_model_dir: Path,
    manifest_path: Path,
    config_path: str | None,
    session_id: str,
    resume: bool,
    log_level: str,
    max_new_questions: int | None = None,
    usage: ApiUsage | None = None,
) -> dict[str, Any]:
    logger = logging.getLogger("prepare_official_drb")
    config: dict[str, Any] | None = None

    backup_model_dir.mkdir(parents=True, exist_ok=True)
    prompts = {row["id"]: row["prompt"] for row in _query_rows(samples)}
    identity = _run_identity(config_path)
    previous = json.loads(manifest_path.read_text(encoding="utf-8")) if resume and manifest_path.exists() else {}
    if previous.get("identity", identity) != identity or previous.get("session_id", session_id) != session_id:
        raise ValueError("Resume requires the same generation configuration, provider and session ID.")
    completed = _load_completed(raw_data_path, prompts) if resume else {}
    previous_items = previous.get("items", {})
    items = {
        qid: {
            **previous_items.get(qid, {}),
            "status": "completed" if qid in completed else previous_items.get(qid, {}).get("status", "pending"),
        }
        for qid in prompts
    }
    for qid in prompts.keys() - completed.keys():
        if items[qid]["status"] in {"running", "completed"}:
            items[qid]["status"] = "pending"
    manifest = {
        "timestamp": datetime.now().isoformat(),
        "config_path": config_path or "configs/default.yaml",
        "identity": identity,
        "session_id": session_id,
        "log_level": log_level,
        "num_requested": len(samples),
        "generated": 0,
        "skipped": len(completed),
        "failed": 0,
        "partial": 0,
        "failures": [],
        "items": items,
    }

    def checkpoint() -> None:
        manifest["state_counts"] = {
            state: sum(item["status"] == state for item in items.values())
            for state in ("pending", "running", "completed", "partial", "failed")
        }
        _atomic_write(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2))

    def save_completed() -> None:
        _atomic_write(raw_data_path, "".join(_json_dumps(completed[qid]) + "\n" for qid in prompts if qid in completed))

    save_completed()
    checkpoint()
    attempted = 0
    for idx, sample in enumerate(samples, 1):
        qid = str(sample["id"])
        if qid in completed:
            continue
        if max_new_questions is not None and attempted >= max_new_questions:
            break
        attempted += 1
        items[qid] = {"status": "running", "attempts": items[qid].get("attempts", 0) + 1}
        checkpoint()
        logger.info("[%s/%s] generate report for sample %s", idx, len(samples), qid)
        try:
            report = sample.get("report")
            captured = []
            if not report:
                if usage is not None:
                    usage.item = qid
                config = config if config is not None else load_config(config_path)
                modules = initialize_modules(config, session_id=f"{session_id}:{qid}")
                report = asyncio.run(
                    run_research(prompts[qid], config, modules, on_report=captured.append)
                )
            if usage is not None and usage.blocked:
                manifest["paused_by"] = usage.blocked
                raise RequestBudgetExceeded(usage.blocked)
            state = _legacy_status(report)
            if captured:
                result = captured[0]
                if result.status != "completed":
                    state = result.status
                items[qid].update(
                    searches=result.num_searches,
                    adversarial_rounds=result.adversarial_rounds,
                    replans=result.num_replan,
                    source_count=sum(bool(source.get("url")) for source in result.sources),
                    body_chars=len(result.content or ""),
                )
            suffix = ".md" if state == "completed" else f".{state}.md"
            _atomic_write(backup_model_dir / f"{qid}{suffix}", report)
            if state == "completed":
                completed[qid] = {"id": qid, "prompt": prompts[qid], "article": report}
                save_completed()
                manifest["generated"] += 1
            else:
                manifest[state] += 1
            items[qid]["status"] = state
        except Exception as exc:
            logger.error("Sample %s failed (%s)", qid, type(exc).__name__)
            items[qid].update(status="failed", error_type=type(exc).__name__)
            manifest["failed"] += 1
            manifest["failures"].append({"id": qid, "error_type": type(exc).__name__})
            if usage is not None and usage.blocked:
                manifest["paused_by"] = usage.blocked
        checkpoint()
        if manifest.get("paused_by"):
            break
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare official DeepResearch Bench pipeline inputs")
    parser.add_argument("--benchmark_root", type=Path, default=Path("external/official_deepresearch_bench_workspace"))
    parser.add_argument("--num_questions", type=int, default=5)
    parser.add_argument("--hf_dataset_id", type=str, default="muset-ai/DeepResearch-Bench-Dataset")
    parser.add_argument("--hf_split", type=str, default="train")
    parser.add_argument("--dataset_path", type=str, default=None)
    parser.add_argument("--artifact_root", type=str, default=None)
    parser.add_argument("--language", type=str, choices=["zh", "en", "all"], default="all")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--model_name", type=str, default="deepresearch_agent")
    parser.add_argument("--session_id", type=str, default="official_deepresearch_bench")
    parser.add_argument("--queries_only", action="store_true")
    parser.add_argument("--overwrite-queries", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-new-questions", type=int, default=None)
    parser.add_argument("--max-generation-requests", type=int, default=None)
    parser.add_argument("--max-bocha-requests", type=int, default=None)
    parser.add_argument("--max-generation-reader-requests", type=int, default=None)
    parser.add_argument("--log_level", type=str, default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args()
    limits = {
        name: value for name, value in {
            "generation_llm": args.max_generation_requests,
            "bocha": args.max_bocha_requests,
            "generation_reader": args.max_generation_reader_requests,
        }.items() if value is not None
    }
    if any(value < 1 for value in limits.values()) or (args.max_new_questions is not None and args.max_new_questions < 1):
        parser.error("Request and question limits must be positive")
    if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", args.model_name) or args.model_name.endswith("."):
        parser.error("--model_name must be a safe file name")

    load_dotenv(PROJECT_ROOT / ".env")
    load_dotenv(PROJECT_ROOT / ".env.local", override=True)
    setup_logging(args.log_level)
    logger = logging.getLogger("prepare_official_drb")

    benchmark_root = Path(args.benchmark_root).expanduser().resolve()
    dirs = _official_dirs(benchmark_root)

    if args.artifact_root:
        samples = _load_samples_from_artifact_root(
            Path(args.artifact_root).expanduser().resolve(),
            args.num_questions,
        )
        if args.language in {"zh", "en"}:
            samples = [s for s in samples if _detect_language(s.get("query", "")) == args.language]
        if args.offset:
            samples = samples[args.offset:]
        samples = samples[: args.num_questions]
    else:
        bench = DeepResearchBench(
            hf_dataset_id=args.hf_dataset_id,
            split=args.hf_split,
            local_path=args.dataset_path,
        )
        language = None if args.language == "all" else args.language
        samples = bench.get_samples(args.num_questions, language=language, offset=args.offset)
    if not samples:
        raise RuntimeError("No DeepResearch Bench samples were loaded.")

    with exclusive_run(dirs["meta_dir"] / ".generation.lock"):
        _run_prepared(args, dirs, samples, limits, logger)


def _run_prepared(args, dirs, samples, limits, logger) -> None:
    query_path = dirs["prompt_dir"] / "query.jsonl"
    export_queries(samples, query_path, overwrite=args.overwrite_queries, resume=args.resume)
    logger.info("official query file prepared: %s", query_path)

    if args.queries_only:
        print(json.dumps(
            {
                "benchmark_root": str(args.benchmark_root.resolve()),
                "query_path": str(query_path),
                "num_queries": len(samples),
                "language": args.language,
                "raw_data_prepared": False,
            },
            ensure_ascii=False,
            indent=2,
        ))
        return

    raw_data_path = dirs["raw_dir"] / f"{args.model_name}.jsonl"
    backup_model_dir = dirs["backup_dir"] / args.model_name
    manifest_path = dirs["meta_dir"] / f"{args.model_name}.json"
    usage = ApiUsage(dirs["meta_dir"] / f"{args.model_name}_generation_usage.jsonl", limits)
    with _meter_generation(usage):
        manifest = generate_articles(
            samples=samples,
            raw_data_path=raw_data_path,
            backup_model_dir=backup_model_dir,
            manifest_path=manifest_path,
            config_path=args.config,
            session_id=args.session_id,
            resume=args.resume,
            log_level=args.log_level,
            max_new_questions=args.max_new_questions,
            usage=usage,
        )
    print(json.dumps(
        {
            "benchmark_root": str(args.benchmark_root.resolve()),
            "query_path": str(query_path),
            "raw_data_path": str(raw_data_path),
            "language": args.language,
            "backup_dir": str(backup_model_dir),
            "manifest_path": str(manifest_path),
            "manifest": manifest,
        },
        ensure_ascii=False,
        indent=2,
    ))


if __name__ == "__main__":
    main()
