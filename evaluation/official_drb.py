"""Run pinned DeepResearch Bench stages with local checkpoints and API budgets."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from urllib.parse import urlsplit
from unittest.mock import patch

import requests

from evaluation.api_usage import ApiUsage, RequestBudgetExceeded, exclusive_run
from src.utils.citations import source_url


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_text(path: Path, content: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def write_json(path: Path, value) -> None:
    write_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def write_rows(path: Path, rows: list[dict]) -> None:
    write_text(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def _send(client, payload: dict, stage: str, max_tokens: int, usage: ApiUsage) -> dict:
    number = usage.reserve("judge", stage)
    payload = {**payload, "max_completion_tokens": max_tokens, "stream": True,
               "stream_options": {"include_usage": True}}
    status = None
    try:
        with requests.post(
            f"{client.base_url}/chat/completions",
            headers=client._headers(),
            json=payload,
            stream=True,
            timeout=(12, 150),
            allow_redirects=False,
        ) as response:
            status = response.status_code
            if status != 200:
                raise RuntimeError(f"{stage} returned HTTP {status}")
            if "text/event-stream" in response.headers.get("Content-Type", "").lower():
                data = _read_stream(response)
            else:
                data = response.json()
    except Exception as exc:
        usage.record("judge", number, status=status, model=payload["model"], error_type=type(exc).__name__)
        raise
    choice = data["choices"][0]
    usage.record("judge", number, status=status, model=payload["model"],
                 response_model=data.get("model"), finish_reason=choice.get("finish_reason"), usage=data.get("usage"))
    if getattr(usage, "strict_judge_model", False) and data.get("model") != payload["model"]:
        usage.stop("judge_model_mismatch")
        raise RuntimeError("Judge response did not identify the configured model.")
    return data


def _read_stream(response) -> dict:
    parts = []
    model = tokens = finish = None
    for line in response.iter_lines(chunk_size=1024):
        if not line.startswith(b"data:"):
            continue
        event = line[5:].strip()
        if event == b"[DONE]":
            break
        chunk = json.loads(event)
        if chunk.get("error"):
            raise RuntimeError("Judge returned an error in the event stream")
        model = chunk.get("model") or model
        tokens = chunk.get("usage") or tokens
        for choice in chunk.get("choices") or []:
            parts.append((choice.get("delta") or {}).get("content") or "")
            finish = choice.get("finish_reason") or finish
    if not finish:
        raise RuntimeError("Judge event stream ended before the finish reason")
    return {"choices": [{"message": {"content": "".join(parts)}, "finish_reason": finish}],
            "model": model, "usage": tokens}


def _race(
    checkout: Path, target: str, question: dict, article: dict, directory: Path, usage: ApiUsage
) -> dict | None:
    from deepresearch_bench_race import process_language_data
    from utils import api
    from utils.clean_article import ArticleCleaner

    result_path = directory / "race.json"
    if result_path.exists():
        return json.loads(result_path.read_text(encoding="utf-8"))
    raw = directory / "raw"
    cleaned = directory / "cleaned"
    raw.mkdir(exist_ok=True)
    cleaned.mkdir(exist_ok=True)
    write_rows(raw / f"{target}.jsonl", [article])
    query = directory / "query.jsonl"
    write_rows(query, [question])
    cleaner = api.AIClient(model=api.CLEAN_Model)
    judge = api.AIClient(model=api.Model)

    def streamed_post(client, payload):
        is_cleaner = client is cleaner
        return _send(client, payload, "race.clean" if is_cleaner else "race.score",
                     14000 if is_cleaner else 12000, usage)

    with (
        patch.object(api.AIClient, "_post", streamed_post),
        patch.object(ArticleCleaner, "_CHUNK_TOKEN_STEP", 7000),
        patch("deepresearch_bench_race.CRITERIA_FILE", str(checkout / "data/criteria_data/criteria.jsonl")),
        patch("deepresearch_bench_race.REFERENCE_FILE", str(checkout / "data/test_data/cleaned_data/reference.jsonl")),
    ):
        results = process_language_data(question["language"], target, judge, cleaner,
                                        str(raw), str(cleaned), 1, 1, str(query))
    if not results or str(results[0].get("id")) != str(question["id"]) or "error" in results[0]:
        return None
    write_json(result_path, results[0])
    return results[0]


_INLINE_URL = re.compile(r"\]\(\s*(?:<(https?://[^>\r\n]+)>|(https?://(?:[^()\s]|\([^()\r\n]*\))+))")


def _reader_request(url: str, usage: ApiUsage) -> dict:
    number = usage.reserve("jina", "fact.read")
    status = None
    article = None
    error = None
    tokens = None
    stop_reason = None
    try:
        with requests.get(
            f"https://r.jina.ai/{url}",
            headers={"Authorization": os.environ["JINA_API_KEY"], "Accept": "application/json",
                     "X-Timeout": "45000", "X-With-Generated-Alt": "true"},
            timeout=(10, 55),
            allow_redirects=False,
        ) as response:
            status = response.status_code
            if status == 200:
                data = response.json().get("data") or {}
                tokens = data.get("usage")
                if (data.get("content") or "").strip():
                    article = "\n\n".join(data.get(key) or "" for key in ("title", "description", "content"))
                else:
                    error = "empty_reader_content"
            elif status == 401:
                stop_reason = "jina_authentication"
            elif status == 402:
                stop_reason = "jina_quota"
            else:
                error = f"reader_http_{status}"
                if status == 403:
                    try:
                        details = response.json()
                    except ValueError:
                        details = {}
                    if isinstance(details, dict):
                        code = details.get("code")
                        name = details.get("name")
                        message = str(details.get("message") or details.get("detail") or "").lower()
                        if (code == "AUTHZ_INSUFFICIENT_BALANCE" or name == "InsufficientBalanceError"
                                or "insufficient balance" in message):
                            stop_reason = "jina_quota"
    except (requests.RequestException, ValueError) as exc:
        error = type(exc).__name__
    if stop_reason:
        usage.stop(stop_reason)
    usage.record("jina", number, status=status, error_type=stop_reason or error, usage=tokens)
    if stop_reason:
        raise RequestBudgetExceeded(stop_reason)
    return {"content": article, "error": error}


def _read_url(url: str, cache: Path, usage: ApiUsage) -> dict:
    path = cache / (hashlib.sha256(url.encode()).hexdigest() + ".json")
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    transient = {"ReadTimeout", "ConnectTimeout", "ConnectionError", "SSLError",
                 "reader_http_429", "reader_http_500", "reader_http_502", "reader_http_503", "reader_http_504"}
    result = _reader_request(url, usage)
    for _ in range(getattr(usage, "reader_retries", 0)):
        if result["error"] not in transient:
            break
        result = _reader_request(url, usage)
    write_json(path, result)
    return result


def _fact_row(operation, row: dict, language: dict, destination: Path, field: str, expected: type) -> dict:
    if destination.exists():
        result = read_rows(destination)[0]
    else:
        temporary = destination.with_suffix(".tmp")
        temporary.unlink(missing_ok=True)
        operation([row], str(temporary), language)
        result = read_rows(temporary)[0] if temporary.exists() else {}
        if not isinstance(result.get(field), expected):
            raise RuntimeError(f"FACT did not produce a valid {field} result")
        temporary.replace(destination)
    return result


def _fact(question: dict, article: dict, directory: Path, cache: Path, usage: ApiUsage, readers: int) -> dict:
    from utils import api, deduplicate, extract, validate

    result_path = directory / "fact.json"
    if result_path.exists():
        return json.loads(result_path.read_text(encoding="utf-8"))
    language = {str(question["id"]): question["language"]}
    judge = api.AIClient(model=api.FACT_Model)

    def fact_call(stage: str, budget: int):
        def call(prompt):
            payload = {"model": judge.model, "messages": [{"role": "user", "content": prompt}], "reasoning_effort": "low"}
            reply = _send(judge, payload, stage, budget, usage)["choices"][0]
            if reply.get("finish_reason") == "length":
                raise RuntimeError(f"{stage} response exceeded its token limit")
            return reply["message"].get("content") or ""
        return call

    with patch.object(extract, "call_model", fact_call("fact.extract", 16000)):
        row = _fact_row(extract.run, article.copy(), language, directory / "extracted.jsonl", "citations", list)
    with patch.object(deduplicate, "call_model", fact_call("fact.dedupe", 2048)):
        row = _fact_row(deduplicate.run, row, language, directory / "deduplicated.jsonl", "citations_deduped", dict)
    if usage.blocked:
        raise RequestBudgetExceeded(usage.blocked)
    groups = row["citations_deduped"]
    actual_urls = {first or second for first, second in _INLINE_URL.findall(article["article"])}
    urls = sorted(url for url in groups if url in actual_urls and source_url(url))
    with ThreadPoolExecutor(max_workers=readers) as executor:
        sources = dict(zip(urls, executor.map(lambda url: _read_url(url, cache, usage), urls)))
    def validate_group(pair):
        url, group = pair
        facts = group["facts"]
        outcome = sources.get(url)
        if not outcome or outcome["error"]:
            reason = "missing_or_unmatched_url" if not outcome else "reader_failed"
            return [{"url": url, "fact": fact, "result": reason} for fact in facts]
        key = hashlib.sha256(json.dumps([url, facts], ensure_ascii=False).encode()).hexdigest()
        checkpoint = directory / f"validate-{key}.json"
        if checkpoint.exists():
            result = json.loads(checkpoint.read_text(encoding="utf-8"))
        else:
            result = validate.validate((url, {"facts": facts, "url_content": outcome["content"],
                                               "article_id": article["id"]}), language)
        if result["error"]:
            raise RuntimeError("FACT judge could not validate a citation group")
        indexed = {item["idx"]: item for item in result["validate_res"]}
        if set(indexed) != set(range(len(facts))) or any(
            item.get("result") not in {"supported", "unsupported", "unknown"} for item in indexed.values()
        ):
            raise ValueError("FACT judge returned invalid verdicts")
        if not checkpoint.exists():
            write_json(checkpoint, result)
        return [{"url": url, "fact": fact, **indexed[index]} for index, fact in enumerate(facts)]

    with (
        patch.object(validate, "call_model", fact_call("fact.validate", 4096)),
        ThreadPoolExecutor(max_workers=3) as judges,
    ):
        details = [item for rows in judges.map(validate_group, groups.items()) for item in rows]
    counts = Counter(row["result"] for row in details)
    result = {"id": article["id"], "extracted": len(row["citations"]), "deduplicated": len(details),
              "reader_urls": len(sources), "reader_ok": sum(not val["error"] for val in sources.values()),
              "counts": dict(counts)}
    write_json(directory / "fact_details.json", details)
    write_json(result_path, result)
    return result


def summarize(output: Path, manifest: dict) -> dict:
    results = {"race": [], "fact": []}
    for qid, item in manifest["items"].items():
        for stage in results:
            path = output / qid / f"{stage}.json"
            if item.get(stage) == "completed":
                results[stage].append(json.loads(path.read_text(encoding="utf-8")))
    summary = {"requested_questions": len(manifest["requested"])}
    if rows := results["race"]:
        summary["race"] = {"scored_questions": len(rows), "means": {
            dimension: sum(row[dimension] for row in rows) / len(rows)
            for dimension in ("overall_score", "comprehensiveness", "insight", "instruction_following", "readability")
        }}
    if rows := results["fact"]:
        counts = Counter()
        for row in rows:
            counts.update(row["counts"])
        judgeable = counts["supported"] + counts["unsupported"]
        deduplicated = sum(row["deduplicated"] for row in rows)
        eligible = sum(bool(row["extracted"]) for row in rows)
        summary["fact"] = {
            "scored_questions": len(rows), "official_eligible_questions": eligible,
            "extracted": sum(row["extracted"] for row in rows), "deduplicated": deduplicated,
            "verdict_counts": dict(counts), "judgeable": judgeable,
            "judgeable_fraction": judgeable / deduplicated if deduplicated else None,
            "citation_accuracy": counts["supported"] / judgeable if judgeable else None,
            "effective_citations_per_task": counts["supported"] / eligible if eligible else None,
            "effective_citations_per_all_scored_tasks": counts["supported"] / len(rows),
        }
    write_json(output / "summary.json", summary)
    return summary


def evaluate(
    checkout: Path, target: str, pairs: list[tuple[dict, dict]], output: Path, stages: tuple[str, ...],
    limits: dict[str, int], reader_workers: int, *, strict_judge_model=False, reader_retries=0,
) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(checkout))
    try:
        with exclusive_run(output / ".evaluation.lock"):
            manifest = _evaluate(
                checkout, target, pairs, output, stages, limits, reader_workers,
                strict_judge_model=strict_judge_model, reader_retries=reader_retries,
            )
            summarize(output, manifest)
            return manifest
    finally:
        sys.path.remove(str(checkout))


def _evaluate(checkout, target, pairs, output, stages, limits, reader_workers, *,
              strict_judge_model=False, reader_retries=0) -> dict:
    from utils import api

    usage = ApiUsage(output / "usage.jsonl", limits)
    usage.strict_judge_model = strict_judge_model
    usage.reader_retries = reader_retries
    cache = output / "reader_cache"
    if "fact" in stages:
        cache.mkdir(exist_ok=True)
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {"target": target, "requested": [str(question["id"]) for question, _ in pairs], "items": {}}
    if manifest["target"] != target or manifest["requested"] != [str(question["id"]) for question, _ in pairs]:
        raise ValueError("Use a new output directory for a different evaluation target or question set.")
    judges = {"race": api.Model, "cleaner": api.CLEAN_Model, "fact": api.FACT_Model,
              "host": urlsplit(api._BASE_URL).hostname}
    if manifest.get("judges", judges) != judges:
        raise ValueError("Use a new evaluation output directory after changing judges or their provider.")
    policy = {"strict_judge_model": strict_judge_model, "reader_retries": reader_retries}
    legacy_policy = {"strict_judge_model": False, "reader_retries": 0}
    if "judges" in manifest and manifest.get("policy", legacy_policy) != policy:
        raise ValueError("Use a new evaluation output directory after changing the scoring policy.")
    manifest["judges"] = judges
    manifest["policy"] = policy
    manifest.pop("paused_by", None)
    for question, raw in pairs:
        qid = str(question["id"])
        item = manifest["items"].setdefault(qid, {})
        directory = output / qid
        directory.mkdir(exist_ok=True)
        article = {**raw, "id": qid, "article": raw["article"].rsplit("\n---\n\n## 运行信息\n", 1)[0].rstrip()}
        identity = hashlib.sha256(json.dumps([question, article], ensure_ascii=False).encode()).hexdigest()
        if item.get("fingerprint", identity) != identity:
            raise ValueError(f"Question or report {qid} changed. Use a new evaluation output directory.")
        item["fingerprint"] = identity
        write_json(manifest_path, manifest)
        usage.item = qid
        def run_stage(stage):
            try:
                result = (_race(checkout, target, question, article, directory, usage) if stage == "race"
                          else _fact(question, article, directory, cache, usage, reader_workers))
                return "completed" if result is not None else "failed"
            except Exception as exc:
                print(f"{qid}/{stage}: {type(exc).__name__}", flush=True)
                return "failed"

        with ThreadPoolExecutor(max_workers=len(stages)) as executor:
            futures = {executor.submit(run_stage, stage): stage for stage in stages}
            for future in as_completed(futures):
                stage = futures[future]
                item[stage] = future.result()
                if usage.blocked:
                    manifest["paused_by"] = usage.blocked
                write_json(manifest_path, manifest)
                print(f"{qid}/{stage}: {item[stage]}", flush=True)
        if usage.blocked:
            return manifest
    return manifest
