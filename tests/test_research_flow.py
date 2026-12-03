"""Offline regression tests for task dependencies, timeouts, and evidence compression."""

import asyncio
import json
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

from src.adversarial.blue_agent import BlueAgent
from src.adversarial.verdict import Dimension, FixType, Issue, RedVerdict, Severity
from src.agents.researcher import ResearcherAgent
from src.agents.summarizer import SummarizerAgent
from src.compressor.compressor import ContextCompressor
from src.core.runner import _format_report
from src.orchestrator.orchestrator import Orchestrator
from src.orchestrator.schemas import AgentResult, AgentStatus, ResearchReport, RunConfig, SubTask, TaskType
from src.planner.dag import DAG


class DirectResearcher(ResearcherAgent):
    def _is_non_searchable(self, task, context):
        return True


class FixedEmbedder:
    def encode(self, text):
        return [1.0, 0.0]

    def encode_batch(self, texts):
        return [self.encode(text) for text in texts]


class ResearchFlowTests(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tracing = patch("src.utils.tracing.is_tracing_enabled", return_value=False)
        tracing.start()
        self.addCleanup(tracing.stop)

    def make_orchestrator(self, tasks, worker, synthesizer, **kwargs):
        dag = DAG()
        for task in tasks:
            dag.add_node(task.task_id)
        for task in tasks:
            for dependency in task.dependencies:
                dag.add_edge(dependency, task.task_id)
        planner = SimpleNamespace(
            _last_raw_json="",
            generate_plan=lambda query, memory: dag,
            get_task_map_from_dag=lambda dag, raw: {task.task_id: task for task in tasks},
        )

        async def get_agent(task_type):
            return synthesizer if task_type == TaskType.ANALYZE else worker

        async def release_agent(agent):
            pass

        pool = SimpleNamespace(get_agent=get_agent, release_agent=release_agent)
        return Orchestrator(planner=planner, agent_pool=pool, **kwargs)

    @staticmethod
    def summarize(messages):
        return {"content": "Final draft\nOverall Confidence: 0.40"}

    async def test_dependency_is_in_downstream_model_messages(self):
        tasks = [
            SubTask("A", TaskType.SEARCH, "Research source A"),
            SubTask("B", TaskType.SEARCH, "Use the result from A", dependencies=["A"]),
        ]
        for fail_upstream in (False, True):
            with self.subTest(fail_upstream=fail_upstream):
                prompts = []

                def research(messages):
                    prompts.append(messages[-1]["content"])
                    if len(prompts) == 1:
                        if fail_upstream:
                            raise RuntimeError("private upstream error")
                        return {"content": "UPSTREAM_RESULT_123"}
                    return {"content": "Downstream findings"}

                worker = DirectResearcher("researcher", research)
                synthesizer = SummarizerAgent("summarizer", self.summarize)
                runner = self.make_orchestrator(tasks, worker, synthesizer)
                await runner.run("Question", RunConfig(enable_adversarial=False))
                self.assertEqual(len(prompts), 2)
                if fail_upstream:
                    self.assertIn("dep:A [failed]", prompts[1])
                    self.assertNotIn("private upstream error", prompts[1])
                else:
                    self.assertIn("dep:A [success]\nUPSTREAM_RESULT_123", prompts[1])

    async def test_timeout_keeps_completed_work_in_same_layer(self):
        tasks = [SubTask(tid, TaskType.SEARCH, tid) for tid in ("fast", "slow")]
        slow_cancelled = asyncio.Event()

        async def research(task, context):
            if task.task_id == "slow":
                try:
                    await asyncio.Event().wait()
                finally:
                    slow_cancelled.set()
            return AgentResult(task.task_id, AgentStatus.SUCCESS, "Completed finding")

        runner = self.make_orchestrator(tasks, SimpleNamespace(run=research), None)
        report = await runner.run("Question", RunConfig(global_timeout_seconds=0.2))
        self.assertTrue(slow_cancelled.is_set())
        self.assertIn("全局超时", report.content)
        self.assertIn("Completed finding", report.content)
        self.assertNotIn("## 子任务 slow", report.content)

    async def test_timeout_during_review_keeps_draft(self):
        async def research(task, context):
            return AgentResult(task.task_id, AgentStatus.SUCCESS, "Completed finding")

        async def review(report):
            await asyncio.Event().wait()

        runner = self.make_orchestrator(
            [SubTask("A", TaskType.SEARCH, "Research A")],
            SimpleNamespace(run=research),
            SummarizerAgent("summarizer", self.summarize),
            adversarial_loop=SimpleNamespace(run=review),
        )
        report = await runner.run("Question", RunConfig(global_timeout_seconds=0.2))
        self.assertIn("全局超时", report.content)
        self.assertIn("Final draft", report.content)

    async def test_synthesis_uses_compressed_evidence_and_keeps_sources(self):
        long_evidence = "Python schedules callbacks on the event loop. " * 120

        async def research(task, context):
            return AgentResult(
                task.task_id, AgentStatus.SUCCESS, long_evidence,
                trajectory=[{"role": "tool", "result": {"results": [
                    {"url": "https://example.org/python", "title": "Python source"},
                ]}}],
            )

        def compress(messages):
            return SimpleNamespace(content="COMPRESSED_EVIDENCE")

        def summarize(messages):
            prompt = messages[-1]["content"]
            self.assertIn("COMPRESSED_EVIDENCE", prompt)
            self.assertNotIn(long_evidence, prompt)
            return self.summarize(messages)

        compressor = ContextCompressor(compress, embedder=FixedEmbedder(), budget=850, output_reserve=50)
        runner = self.make_orchestrator(
            [SubTask(tid, TaskType.SEARCH, tid) for tid in ("A", "B")],
            SimpleNamespace(run=research),
            SummarizerAgent("summarizer", summarize),
            compressor=compressor,
        )
        with self.assertLogs("src.agents.summarizer", level="INFO") as logs:
            report = await runner.run("Question", RunConfig(enable_adversarial=False))
        self.assertTrue(any("Synthesis evidence:" in line for line in logs.output))
        self.assertEqual(report.sources[0]["url"], "https://example.org/python")
        self.assertEqual(report.num_searches, 2)

    async def test_synthesis_api_error_yields_partial_report_without_review(self):
        async def research(task, context):
            return AgentResult(task.task_id, AgentStatus.SUCCESS, "A usable source")

        def fail(messages):
            return {"content": "Error: Request timed out.", "error": "APITimeoutError"}

        runner = self.make_orchestrator(
            [SubTask("A", TaskType.SEARCH, "Research A")],
            SimpleNamespace(run=research),
            SummarizerAgent("summarizer", fail),
        )
        report = await runner.run("Question", RunConfig(enable_adversarial=True))
        self.assertEqual(report.status, "partial")
        self.assertEqual(report.adversarial_rounds, 0)
        self.assertIn("Synthesis failed.", report.content)

    async def test_report_links_require_an_excerpt_from_the_named_source(self):
        unsupported = "这段没有可验证的来源。" * 15
        code = "```python\nurl = 'https://example.org/code'\n```"

        async def research(task, context):
            return AgentResult(
                task.task_id, AgentStatus.SUCCESS, "Partial findings",
                trajectory=[
                    {"role": "tool", "result": {"results": [{
                        "url": "https://example.org/unused", "title": "Other source",
                        "snippet": "这段摘录描述了另一个主题",
                    }]}},
                    {"role": "tool", "name": "browser", "url": "https://example.org/evidence",
                     "result": "已读取的报告正文记录了四个执行层。"},
                ],
            )

        def summarize(messages):
            self.assertIn("S2 |", messages[-1]["content"])
            self.assertIn("Excerpt: 已读取的报告正文记录了四个执行层。", messages[-1]["content"])
            return {"content": (
                "本次共有四层。【S2｜报告正文记录了四个执行层】\n\n"
                "错配的引用。【S1｜报告正文记录了四个执行层】\n\n"
                "无效的编号。【S99｜报告正文记录了四个执行层】\n\n"
                "直接生成的[描述](https://example.org/invented)[1]\n\n"
                f"{unsupported}\n\n{code}"
            )}

        runner = self.make_orchestrator(
            [SubTask("A", TaskType.SEARCH, "Research A")],
            SimpleNamespace(run=research),
            SummarizerAgent("summarizer", summarize),
        )
        report = await runner.run("Question", RunConfig(enable_adversarial=False))
        final = _format_report(report, 1.0)
        body, sources = final.split("## 检索来源", 1)
        self.assertIn("本次共有四层。[S2](https://example.org/evidence)", body)
        self.assertEqual(body.count("https://example.org/evidence"), 1)
        self.assertIn(unsupported, body)
        self.assertIn(code, body)
        self.assertNotIn("https://example.org/invented", body)
        self.assertNotIn("https://example.org/unused", body)
        self.assertNotIn("【S", body)
        self.assertNotIn("[1]", body)
        self.assertIn("1. S1 [Other source](https://example.org/unused)", sources)

    async def test_blue_drops_old_citation_when_the_claim_changes(self):
        source = {"title": "Evidence", "url": "https://example.org/first", "snippet": "报告记录执行层数为四层"}
        original = ResearchReport("Question", "原说法为四层。【S1｜报告记录执行层数为四层】", [source])
        issue = Issue(Severity.MAJOR, Dimension.FACTUAL, "核对执行层数。")

        def revise(messages):
            if "只输出需要替换的片段" in messages[-1]["content"]:
                return SimpleNamespace(content=json.dumps({"changes": [
                    {"before": "原说法为四层。", "after": "修订后标为未经证实。"},
                ]}))
            return SimpleNamespace(content='{"has_new_issue": false, "new_issues": []}')

        report, _ = await BlueAgent(revise).defend(original, RedVerdict(issues=[issue]))
        self.assertEqual(report.content, "修订后标为未经证实。")
        self.assertIn("【S1｜", original.content)

    async def test_blue_can_cite_evidence_found_by_supplementary_search(self):
        original = ResearchReport(
            "Question", "具体层数待核对。",
            [{"title": "Initial", "url": "https://example.org/first", "snippet": "关于另一个话题的研究"}],
        )
        issue = Issue(
            Severity.MAJOR, Dimension.FACTUAL, "检索执行层数。", fix_type=FixType.SUPPLEMENTARY,
        )

        async def search(query):
            return {"results": [{
                "title": "Evidence", "url": "https://example.org/new",
                "snippet": "日志记录保留了四个执行层。",
            }]}

        def revise(messages):
            prompt = messages[-1]["content"]
            if "只输出需要替换的片段" in prompt:
                self.assertIn("S2 | Evidence | https://example.org/new", prompt)
                return SimpleNamespace(content=json.dumps({"changes": [{
                    "before": "具体层数待核对。",
                    "after": "这次有四层。【S2｜日志记录保留了四个执行层】",
                }]}))
            return SimpleNamespace(content='{"has_new_issue": false, "new_issues": []}')

        blue = BlueAgent(revise, tools=[SimpleNamespace(name="web_search", execute=search)])
        report, _ = await blue.defend(original, RedVerdict(issues=[issue]))
        self.assertEqual(len(original.sources), 1)
        self.assertEqual(len(report.sources), 2)
        self.assertIn("这次有四层。[S2](https://example.org/new)", _format_report(report, 1.0))
