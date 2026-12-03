import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import AsyncMock, patch

from evaluation.api_usage import ApiUsage, RequestBudgetExceeded
from evaluation import official_drb
from scripts import prepare_official_deepresearch_bench as prepare
from scripts import run_official_deepresearch_bench as score
from src.orchestrator.schemas import ResearchReport


class GenerationCheckpointTests(TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.query = self.root / "query.jsonl"
        self.raw = self.root / "raw.jsonl"
        self.manifest = self.root / "manifest.json"
        self.samples = [{"id": str(i), "query": str(i), "language": "zh"} for i in (1, 2, 3)]

    def run_batch(self, outcomes, *, resume=False):
        async def fake_run(query, config, modules, *, on_report):
            status = next(outcomes)
            if status == "interrupted":
                raise KeyboardInterrupt
            on_report(ResearchReport(query, "Test report", status=status))
            return "Test report"

        with (
            patch.object(prepare, "_run_identity", return_value={"test": True}),
            patch.object(prepare, "initialize_modules", return_value={}),
            patch.object(prepare, "load_config", return_value={}),
            patch.object(prepare, "run_research", new=AsyncMock(side_effect=fake_run)) as mock,
        ):
            result = prepare.generate_articles(
                self.samples, self.raw, self.root / "reports", self.manifest, None, "test", resume, "INFO"
            )
            return result, [call.args[0] for call in mock.await_args_list]

    def test_resume_skips_only_completed_reports_after_interruption(self):
        with self.assertRaises(KeyboardInterrupt):
            self.run_batch(iter(("completed", "partial", "interrupted")))
        self.assertEqual(json.loads(self.raw.read_text())["id"], "1")
        manifest, invoked = self.run_batch(iter(("completed", "completed")), resume=True)
        self.assertEqual(invoked, ["2", "3"])
        self.assertEqual(manifest["state_counts"]["completed"], 3)

    def test_resume_requires_unchanged_queries(self):
        prepare.export_queries(self.samples, self.query, overwrite=False)
        prepare.export_queries(self.samples, self.query, overwrite=False, resume=True)
        with self.assertRaisesRegex(ValueError, "same question IDs"):
            prepare.export_queries(self.samples[::-1], self.query, overwrite=True, resume=True)

    def test_failed_report_stays_out_of_scorer_input(self):
        manifest, _ = self.run_batch(iter(("completed", "failed", "partial")))
        self.assertEqual(manifest["state_counts"], {
            "pending": 0, "running": 0, "completed": 1, "partial": 1, "failed": 1,
        })
        self.assertEqual(json.loads(self.raw.read_text())["id"], "1")
        self.assertTrue((self.root / "reports/2.failed.md").exists())

    def test_request_caps_include_attempts_from_previous_process(self):
        path = self.root / "usage.jsonl"
        first = ApiUsage(path, {"provider": 1})
        first.reserve("provider", "stage")
        resumed = ApiUsage(path, {"provider": 1})
        with self.assertRaises(RequestBudgetExceeded):
            resumed.reserve("provider", "stage")
        self.assertEqual(resumed.attempts["provider"], 1)

    def test_usage_log_recovers_a_torn_result_line(self):
        path = self.root / "usage.jsonl"
        ApiUsage(path).reserve("provider", "stage")
        with path.open("a", encoding="utf-8") as stream:
            stream.write('{"event":')
        restored = ApiUsage(path, {"provider": 1})
        self.assertEqual(restored.attempts["provider"], 1)
        self.assertEqual(len(path.read_text(encoding="utf-8").splitlines()), 1)


class ScoringCheckpointTests(TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.question = {"id": "21", "prompt": "A question", "language": "zh"}
        self.article = {"id": "21", "prompt": "A question", "article": "A report"}
        self.query = self.root / "query.jsonl"
        self.raw = self.root / "article.jsonl"

    def test_preflight_fails_closed_with_missing_report(self):
        official_drb.write_rows(self.query, [self.question])
        official_drb.write_rows(self.raw, [])
        with self.assertRaisesRegex(ValueError, "Missing: \\['21'\\]"):
            score._load_pairs(self.query, self.raw)

    def test_preflight_requires_exact_prompt(self):
        official_drb.write_rows(self.query, [self.question])
        official_drb.write_rows(self.raw, [{**self.article, "prompt": "other question"}])
        with self.assertRaisesRegex(ValueError, "Prompt mismatch"):
            score._load_pairs(self.query, self.raw)

    def test_race_only_does_not_start_fact(self):
        api = SimpleNamespace(Model="race", CLEAN_Model="clean", FACT_Model="fact", _BASE_URL="https://example.org/")
        with (
            patch.dict(sys.modules, {"utils": SimpleNamespace(api=api)}),
            patch.object(official_drb, "_race", return_value={"id": "21"}) as race,
            patch.object(official_drb, "_fact") as fact,
        ):
            status = official_drb._evaluate(
                self.root, "chosen_target", [(self.question, self.article)], self.root, score._stages("race"), {}, 1
            )
        self.assertEqual(race.call_args.args[1], "chosen_target")
        fact.assert_not_called()
        self.assertEqual(status["items"]["21"]["race"], "completed")
        self.assertNotIn("fact", status["items"]["21"])

    def test_fact_no_citations_is_recorded_with_undefined_accuracy(self):
        directory = self.root / "21"
        directory.mkdir()
        official_drb.write_json(directory / "fact.json", {
            "id": "21", "extracted": 0, "deduplicated": 0, "counts": {},
        })
        summary = official_drb.summarize(self.root, {"requested": ["21"], "items": {"21": {"fact": "completed"}}})
        self.assertIsNone(summary["fact"]["citation_accuracy"])
        self.assertEqual(summary["fact"]["effective_citations_per_all_scored_tasks"], 0)

    def test_unexpected_judge_model_pauses_requests(self):
        model = SimpleNamespace(base_url="https://example.org", _headers=lambda: {})
        usage = ApiUsage(self.root / "usage.jsonl")
        usage.strict_judge_model = True
        payload = {"model": "expected"}
        with patch("evaluation.official_drb.requests.post") as post:
            response = post.return_value.__enter__.return_value
            response.status_code = 200
            response.headers = {"Content-Type": "application/json"}
            response.json.return_value = {"model": "different", "choices": [{"finish_reason": "stop"}]}
            with self.assertRaisesRegex(RuntimeError, "configured model"):
                official_drb._send(model, payload, "race.score", 32, usage)
            with self.assertRaises(RequestBudgetExceeded):
                official_drb._send(model, payload, "race.score", 32, usage)
            self.assertEqual(post.call_count, 1)

    def test_reader_retries_transient_failure_only_once(self):
        usage = ApiUsage(self.root / "usage.jsonl")
        usage.reader_retries = 1
        with patch.object(official_drb, "_reader_request", side_effect=[
            {"content": None, "error": "ReadTimeout"}, {"content": "evidence", "error": None},
            {"content": None, "error": "reader_http_422"},
        ]) as read:
            url = "https://example.org/transient"
            self.assertEqual(official_drb._read_url(url, self.root, usage)["content"], "evidence")
            self.assertEqual(official_drb._read_url(url, self.root, usage)["content"], "evidence")
            self.assertEqual(official_drb._read_url("https://example.org/forbidden", self.root, usage)["error"],
                             "reader_http_422")
            self.assertEqual(read.call_count, 3)

    def test_reader_pauses_without_caching_account_failures(self):
        cases = (
            (401, {}, "jina_authentication"),
            (402, {}, "jina_quota"),
            (403, {"code": "AUTHZ_INSUFFICIENT_BALANCE"}, "jina_quota"),
        )
        for status, body, reason in cases:
            with (
                self.subTest(status=status),
                patch.dict("os.environ", {"JINA_API_KEY": "test"}),
                patch("evaluation.official_drb.requests.get") as get,
            ):
                response = get.return_value.__enter__.return_value
                response.status_code = status
                response.json.return_value = body
                usage = ApiUsage(self.root / "usage.jsonl")

                with self.assertRaisesRegex(RequestBudgetExceeded, reason):
                    official_drb._read_url("https://example.org/report", self.root, usage)

                self.assertEqual(usage.blocked, reason)
                self.assertEqual(list(self.root.glob("*.json")), [])

    def test_reader_keeps_a_page_specific_403_as_a_read_failure(self):
        with (
            patch.dict("os.environ", {"JINA_API_KEY": "test"}),
            patch("evaluation.official_drb.requests.get") as get,
        ):
            response = get.return_value.__enter__.return_value
            response.status_code = 403
            response.json.return_value = {"message": "The target page is forbidden"}
            usage = ApiUsage(self.root / "usage.jsonl")

            result = official_drb._read_url("https://example.org/report", self.root, usage)

        self.assertEqual(result["error"], "reader_http_403")
        self.assertIsNone(usage.blocked)
