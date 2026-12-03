#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Minimal regression harness:
1) env sanity check
2) run small eval
3) run failure analysis
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _run(cmd: list[str], cwd: Path) -> tuple[int, str]:
    p = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=False)
    def _decode(buf: bytes) -> str:
        if not buf:
            return ""
        try:
            return buf.decode("utf-8")
        except UnicodeDecodeError:
            return buf.decode("gb18030", errors="replace")
    out = _decode(p.stdout) + ("\n" + _decode(p.stderr) if p.stderr else "")
    return p.returncode, out


def _latest_eval_json(output_dir: Path) -> Path | None:
    files = sorted(output_dir.glob("ResearchBenchWithRefs_Evaluation_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    return files[0] if files else None


def _latest_eval_json_newer_than(output_dir: Path, ts: float) -> Path | None:
    files = sorted(output_dir.glob("ResearchBenchWithRefs_Evaluation_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    for p in files:
        if p.stat().st_mtime >= ts:
            return p
    return None


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _compute_alerts(
    current_summary: dict[str, Any],
    prev_summary: dict[str, Any] | None,
    best_summary: dict[str, Any] | None,
    thresholds: dict[str, float],
) -> list[dict[str, Any]]:
    alerts: list[dict[str, Any]] = []
    cur_comp = float(current_summary.get("average_composite", 0.0) or 0.0)
    cur_weak = current_summary.get("avg_weak_claim_ratio")
    cur_fallback = float(current_summary.get("fallback_rate", 0.0) or 0.0)
    cur_web_useful = float(current_summary.get("web_usefulness_rate", 0.0) or 0.0)

    if prev_summary is not None:
        prev_comp = float(prev_summary.get("average_composite", 0.0) or 0.0)
        if cur_comp < (prev_comp - thresholds["composite_drop"]):
            alerts.append(
                {
                    "severity": "high",
                    "type": "composite_drop_vs_last",
                    "current": cur_comp,
                    "previous": prev_comp,
                    "delta": cur_comp - prev_comp,
                }
            )
        prev_weak = prev_summary.get("avg_weak_claim_ratio")
        if isinstance(cur_weak, (int, float)) and isinstance(prev_weak, (int, float)):
            if float(cur_weak) > float(prev_weak) + thresholds["weak_claim_increase"]:
                alerts.append(
                    {
                        "severity": "medium",
                        "type": "weak_claim_ratio_increase_vs_last",
                        "current": float(cur_weak),
                        "previous": float(prev_weak),
                        "delta": float(cur_weak) - float(prev_weak),
                    }
                )

    if best_summary is not None:
        best_comp = float(best_summary.get("average_composite", 0.0) or 0.0)
        if cur_comp < (best_comp - thresholds["composite_gap_to_best"]):
            alerts.append(
                {
                    "severity": "medium",
                    "type": "composite_gap_to_best",
                    "current": cur_comp,
                    "best": best_comp,
                    "gap": best_comp - cur_comp,
                }
            )

    if cur_fallback > thresholds["max_fallback_rate"]:
        alerts.append(
            {
                "severity": "medium",
                "type": "fallback_rate_high",
                "current": cur_fallback,
                "threshold": thresholds["max_fallback_rate"],
            }
        )
    if cur_web_useful < thresholds["min_web_usefulness_rate"]:
        alerts.append(
            {
                "severity": "low",
                "type": "web_usefulness_low",
                "current": cur_web_useful,
                "threshold": thresholds["min_web_usefulness_rate"],
            }
        )
    return alerts


def _select_baselines(history_rows: list[dict[str, Any]]) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    if not history_rows:
        return None, None
    prev = history_rows[-1].get("summary")
    best_row = max(
        history_rows,
        key=lambda x: float(((x.get("summary") or {}).get("average_composite", 0.0) or 0.0)),
    )
    best = best_row.get("summary")
    return prev, best


def main() -> None:
    parser = argparse.ArgumentParser(description="Run minimal DeepResearch regression harness")
    parser.add_argument("--config", default="configs/eval_medium.yaml")
    parser.add_argument("--output_dir", default="outputs/evaluation")
    parser.add_argument("--num_questions", type=int, default=3)
    parser.add_argument("--domain", default="金融")
    parser.add_argument("--python_bin", default=sys.executable)
    parser.add_argument("--history_file", default="outputs/evaluation/regression_history.jsonl")
    parser.add_argument("--composite_drop", type=float, default=0.03)
    parser.add_argument("--weak_claim_increase", type=float, default=0.05)
    parser.add_argument("--composite_gap_to_best", type=float, default=0.05)
    parser.add_argument("--max_fallback_rate", type=float, default=0.40)
    parser.add_argument("--min_web_usefulness_rate", type=float, default=0.30)
    parser.add_argument("--strict", action="store_true", help="Exit non-zero when high-severity alerts exist")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    out_dir = (root / args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    env_summary: dict[str, Any] = {
        "OPENAI_API_KEY_set": bool(os.getenv("OPENAI_API_KEY")),
        "OPENAI_BASE_URL_set": bool(os.getenv("OPENAI_BASE_URL") or os.getenv("OPENAI_API_BASE")),
        "BOCHA_API_KEY_set": bool(os.getenv("BOCHA_API_KEY")),
        "BOCHA_SEARCH_URL_set": bool(os.getenv("BOCHA_SEARCH_URL") or os.getenv("BOCHA_API_ENDPOINT")),
        "http_proxy_set": bool(os.getenv("http_proxy") or os.getenv("HTTP_PROXY")),
        "https_proxy_set": bool(os.getenv("https_proxy") or os.getenv("HTTPS_PROXY")),
    }

    eval_cmd = [
        args.python_bin,
        "scripts/run_eval.py",
        "--benchmark",
        "research_bench_with_refs",
        "--num_questions",
        str(args.num_questions),
        "--domain",
        args.domain,
        "--config",
        args.config,
        "--output_dir",
        str(out_dir),
        "--log_level",
        "WARNING",
    ]
    t0 = datetime.now(timezone.utc).timestamp()
    code_eval, out_eval = _run(eval_cmd, root)
    latest = _latest_eval_json_newer_than(out_dir, t0)

    fail_cmd = None
    code_fail = -1
    out_fail = ""
    if latest is not None:
        fail_cmd = [
            args.python_bin,
            "scripts/analyze_failures.py",
            "--eval_report",
            str(latest),
            "--output_dir",
            str(out_dir / "failure_slice_latest"),
        ]
        code_fail, out_fail = _run(fail_cmd, root)

    eval_summary = {}
    if code_eval == 0 and latest is not None and latest.exists():
        try:
            eval_summary = (_load_json(latest).get("summary") or {})
        except Exception:
            eval_summary = {}

    history_path = (root / args.history_file).resolve()
    history_rows: list[dict[str, Any]] = []
    if history_path.exists():
        for line in history_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                history_rows.append(json.loads(line))
            except Exception:
                pass
    prev_summary, best_summary = _select_baselines(history_rows)
    thresholds = {
        "composite_drop": args.composite_drop,
        "weak_claim_increase": args.weak_claim_increase,
        "composite_gap_to_best": args.composite_gap_to_best,
        "max_fallback_rate": args.max_fallback_rate,
        "min_web_usefulness_rate": args.min_web_usefulness_rate,
    }
    alerts = _compute_alerts(eval_summary, prev_summary, best_summary, thresholds) if eval_summary else []
    preflight_errors: list[str] = []
    if not env_summary["OPENAI_API_KEY_set"]:
        preflight_errors.append("OPENAI_API_KEY not set")
    if not env_summary["OPENAI_BASE_URL_set"]:
        preflight_errors.append("OPENAI_BASE_URL/OPENAI_API_BASE not set")

    summary = {
        "ok": (code_eval == 0 and (code_fail in (0, -1))),
        "run_at_utc": datetime.now(timezone.utc).isoformat(),
        "env": env_summary,
        "commands": {
            "eval_cmd": eval_cmd,
            "failure_cmd": fail_cmd,
        },
        "return_codes": {
            "eval": code_eval,
            "failure": code_fail,
        },
        "latest_eval_report": str(latest) if latest else None,
        "used_fresh_eval_report": bool(code_eval == 0 and latest is not None),
        "preflight_errors": preflight_errors,
        "summary": eval_summary,
        "alerts": alerts,
        "strict": args.strict,
        "thresholds": thresholds,
    }

    (out_dir / "regression_harness_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / "regression_harness_eval.log").write_text(out_eval, encoding="utf-8")
    (out_dir / "regression_harness_failure.log").write_text(out_fail, encoding="utf-8")
    if eval_summary:
        _append_jsonl(
            history_path,
            {
                "run_at_utc": summary["run_at_utc"],
                "eval_report": summary["latest_eval_report"],
                "summary": eval_summary,
                "alerts": alerts,
            },
        )
    print(json.dumps(summary, ensure_ascii=False))
    if args.strict:
        if code_eval != 0:
            raise SystemExit(3)
        has_high = any(a.get("severity") == "high" for a in alerts)
        if has_high:
            raise SystemExit(2)


if __name__ == "__main__":
    main()
