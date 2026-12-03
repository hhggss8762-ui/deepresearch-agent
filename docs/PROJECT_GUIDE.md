# DeepResearch Agent 项目导读

项目接收一个自然语言研究问题，输出带来源链接的 Markdown 研究报告。主线从任务拆解到资料检索，再到报告合成、审查修订和独立评测。

```mermaid
flowchart LR
    Q["研究问题"] --> P["Planner 生成子任务 DAG"]
    P --> O["Orchestrator 按拓扑层并发"]
    O --> W["Researcher 检索网页与论文"]
    W --> M["共享记忆和上下文压缩"]
    M --> S["Summarizer 生成带证据的报告"]
    S --> B["Red 检查和 Blue 修订"]
    B --> R["Markdown 报告"]
    R --> RA["RACE 评估报告质量"]
    R --> FA["FACT 核验陈述与来源"]
```

## 主要入口和实现位置

| 想了解什么 | 从哪里读 |
|---|---|
| 如何执行一条任务 | [run_single.py](../scripts/run_single.py)、[runner.py](../src/core/runner.py) |
| DAG、状态机、并发和超时 | [planner.py](../src/planner/planner.py)、[orchestrator.py](../src/orchestrator/orchestrator.py)、[schemas.py](../src/orchestrator/schemas.py) |
| 检索、报告生成和证据如何传递 | [researcher.py](../src/agents/researcher.py)、[web_search.py](../src/tools/web_search.py)、[summarizer.py](../src/agents/summarizer.py) |
| 上下文如何压缩、共享结论如何召回 | [compressor.py](../src/compressor/compressor.py)、[memory_store.py](../src/memory/memory_store.py)、[prompt_manager.py](../src/memory/prompt_manager.py) |
| Red–Blue 修订和引用过滤 | [loop.py](../src/adversarial/loop.py)、[blue_agent.py](../src/adversarial/blue_agent.py)、[citations.py](../src/utils/citations.py) |
| 生成报告、判分、请求计数及续跑 | [生成脚本](../scripts/prepare_official_deepresearch_bench.py)、[评测入口](../scripts/run_official_deepresearch_bench.py)、[official_drb.py](../evaluation/official_drb.py)、[api_usage.py](../evaluation/api_usage.py) |

## 核心改动

- **证据绑定。** 合成报告时，模型为正文引用提供来源编号及原文片段。程序核对片段与已有检索摘录，过滤失配标记，再渲染链接。Blue Agent 修订正文时会重新执行引用校验。FACT 另行读取被引网页，判断网页能否支撑陈述。
- **长任务执行。** 编排器按 DAG 的拓扑层调度子任务，用 `Semaphore` 限制并发。任务预算控制子任务上限和全局超时。超时后优先返回已生成的报告，必要时用已完成的子任务整理部分报告。
- **共享上下文。** 长期记忆以 SQLite 持久化，先按任务主题、会话和时间等条件缩小候选范围，再使用向量相似度检索。压缩链路依次使用相关性过滤、关键句提取和分层摘要。
- **评测续跑。** 逐题保存报告与评分阶段产物，恢复时复用已完成的检查点。每次请求单独计数。实测开启了响应模型名校验及网页临时错误重试。

## 如何理解实验数字

50 道中文题使用百炼 `deepseek-v4.1-flash-1017` 生成报告，统一用 `gpt-5.6-sol` 清理和评分。RACE 综合分为 **0.4994**。FACT 有 1,669 条去重引用，其中 1,015 条可判定、813 条获支持。准确率按可判定引用计算为 **80.10%**，可判定覆盖率为 **60.81%**，有效引用按全部 50 题平均为 **16.26 条/题**。4 题没有提取到引用，仍计入最后一项的分母。第 45 题有 3 条 RACE 评分项由基准脚本使用维度内平均权重。

另有一组 3 题同稿引用对照。固定报告正文，比较轮询附链接规则和证据绑定规则。两组分别在 35 条可判定引用中得到 4 条和 22 条支持。实验仅改变引用规则。

[50 题逐题结果](results/zh50.json) · [三题对照](results/citation_comparison.json) · [引用判定示例](examples/citation-check.md) · [复现流程](official_deepresearch_bench_pipeline.md)
