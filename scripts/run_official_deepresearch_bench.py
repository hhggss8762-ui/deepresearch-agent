#!/usr/bin/env python3
"""Validate prepared articles and run the selected official DeepResearch Bench stages."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import sys

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation import official_drb


def _stages(mode: str) -> tuple[str, ...]:
    return ("race", "fact") if mode == "all" else (mode,)


def _required_env(mode: str) -> list[str]:
    backend = os.getenv("LLM_BACKEND", "openrouter").lower()
    key_names = {"openai": "OPENAI_API_KEY", "openrouter": "OPENROUTER_API_KEY"}
    if backend not in key_names:
        raise ValueError(f"Unsupported evaluator backend: {backend}")
    required = [key_names[backend]]
    if "fact" in _stages(mode):
        required.append("JINA_API_KEY")
    return [key for key in required if not os.getenv(key)]


def _load_pairs(query_path: Path, raw_path: Path) -> list[tuple[dict, dict]]:
    questions = official_drb.read_rows(query_path)
    articles = official_drb.read_rows(raw_path)
    raw = {str(row["id"]): row for row in articles}
    expected_ids = [str(row["id"]) for row in questions]
    if not questions or len(set(expected_ids)) != len(questions) or len(raw) != len(articles):
        raise ValueError("Empty question set or duplicate question/report IDs.")
    for question, qid in zip(questions, expected_ids):
        if (not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", qid) or qid.endswith(".")
                or question.get("language") not in {"zh", "en"} or not str(question.get("prompt", "")).strip()):
            raise ValueError(f"Invalid question row: {qid}")
    missing = set(expected_ids) - raw.keys()
    unexpected = raw.keys() - set(expected_ids)
    if missing or unexpected:
        raise ValueError(f"Report IDs do not match question set. Missing: {sorted(missing)}, extra: {sorted(unexpected)}")
    pairs = []
    for question, qid in zip(questions, expected_ids):
        row = raw[qid]
        article = row.get("article")
        if row.get("prompt") != question["prompt"] or not isinstance(article, str) or not article.strip():
            raise ValueError(f"Prompt mismatch or empty article for {qid}.")
        if any(marker in article for marker in ("Research failed due to persistent errors or global timeout.",
                                               "Report generation failed unexpectedly.", "> 研究已达到全局超时")):
            raise ValueError(f"{qid} holds a failed or partial report. Regenerate it before scoring.")
        pairs.append(({**question, "id": qid}, row))
    return pairs


def _check_checkout(checkout: Path, pairs: list[tuple[dict, dict]], stages: tuple[str, ...]) -> None:
    paths = []
    if "race" in stages:
        paths += ["deepresearch_bench_race.py", "utils/clean_article.py"]
        for path in ("data/criteria_data/criteria.jsonl", "data/test_data/cleaned_data/reference.jsonl"):
            available = {row["prompt"] for row in official_drb.read_rows(checkout / path)}
            missing = [question["id"] for question, _ in pairs if question["prompt"] not in available]
            if missing:
                raise ValueError(f"{path} cannot match questions: {missing}")
    if "fact" in stages:
        paths += ["utils/extract.py", "utils/deduplicate.py", "utils/validate.py"]
    paths += ["utils/api.py"]
    for relative in paths:
        if not (checkout / relative).is_file():
            raise FileNotFoundError(checkout / relative)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official_repo", type=Path, default=Path("third_party/deep_research_bench_official"))
    parser.add_argument("--benchmark_root", type=Path, default=Path("external/official_deepresearch_bench_workspace"))
    parser.add_argument("--model_name", default="deepresearch_agent")
    parser.add_argument("--mode", choices=("race", "fact", "all"), default="all")
    parser.add_argument("--sync-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-judge-requests", type=int, required=False)
    parser.add_argument("--max-reader-requests", type=int, required=False)
    parser.add_argument("--reader-workers", type=int, default=6)
    parser.add_argument("--reader-retries", type=int, choices=(0, 1), default=0)
    parser.add_argument("--race-model")
    parser.add_argument("--clean-model")
    parser.add_argument("--fact-model")
    parser.add_argument("--strict-judge-model", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", args.model_name) or args.model_name.endswith("."):
        parser.error("--model_name must be a safe file name")
    if args.reader_workers < 1:
        parser.error("--reader-workers must be positive")
    if args.sync_only and args.dry_run:
        parser.error("Select either --sync-only or --dry-run")
    limits = {key: value for key, value in (("judge", args.max_judge_requests), ("jina", args.max_reader_requests))
              if value is not None}
    if any(limit < 1 for limit in limits.values()):
        parser.error("Request limits must be positive")

    root = args.benchmark_root.resolve()
    checkout = args.official_repo.resolve()
    query = root / "data/prompt_data/query.jsonl"
    raw = root / "data/test_data/raw_data" / f"{args.model_name}.jsonl"
    output = root / "scores" / args.model_name
    pairs = _load_pairs(query, raw)
    stages = _stages(args.mode)
    _check_checkout(checkout, pairs, stages)
    plan = {"status": "planned", "target": args.model_name, "stages": list(stages),
            "questions": [question["id"] for question, _ in pairs], "limits": limits,
            "output": str(output)}
    if args.dry_run:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return
    if args.sync_only:
        for src, dst in ((query, checkout / "data/prompt_data/query.jsonl"),
                         (raw, checkout / "data/test_data/raw_data" / raw.name)):
            dst.parent.mkdir(parents=True, exist_ok=True)
            if src != dst:
                shutil.copy2(src, dst)
        plan["status"] = "synced_only"
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return

    load_dotenv(PROJECT_ROOT / ".env")
    load_dotenv(PROJECT_ROOT / ".env.local", override=True)
    for key, model in (("RACE_MODEL", args.race_model), ("CLEAN_MODEL", args.clean_model),
                       ("FACT_MODEL", args.fact_model)):
        if model is not None:
            os.environ[key] = model
    if missing := _required_env(args.mode):
        parser.error("Missing evaluator credentials: " + ", ".join(missing))
    manifest = official_drb.evaluate(
        checkout, args.model_name, pairs, output, stages, limits, args.reader_workers,
        strict_judge_model=args.strict_judge_model, reader_retries=args.reader_retries,
    )
    completed = {stage: sum(item.get(stage) == "completed" for item in manifest["items"].values()) for stage in stages}
    status = "completed" if all(value == len(pairs) for value in completed.values()) else "partial"
    print(json.dumps({**plan, "status": status, "completed": completed, "paused_by": manifest.get("paused_by")},
                     ensure_ascii=False, indent=2))
    if status != "completed":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
