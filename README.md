# DeepResearch Agent

面向复杂研究任务的多智能体 Deep Research 系统。项目覆盖规划、执行、上下文压缩、共享记忆、对抗式报告修订，以及研究报告级评测。

首次阅读可从 [项目导读](docs/PROJECT_GUIDE.md) 开始，里面有架构图、关键文件、调用链和指标口径。[引用判定示例](docs/examples/citation-check.md) 展示了一条真实的评测记录。

| DeepResearch Bench 中文 50 题 | 实测 |
|---|---:|
| RACE 综合分 | 0.4994 |
| FACT 引用准确率 | 80.10% |
| 引用可判定覆盖率 | 60.81% |
| 平均每题有效引用 | 16.26 |

[逐题分数](docs/results/zh50.json) · [引用规则对照](docs/results/citation_comparison.json) · [上游来源与许可](NOTICE.md)

## 项目特性

- 多智能体编排：基于 `asyncio` 的任务调度，支持 DAG 风格任务拆解与执行。
- 深度研究流程：从用户问题出发，完成检索、分析、汇总和最终报告生成。
- 证据引用：汇总与修订使用同一套来源编号。正文链接需要带一段可在工具返回中核对的原文证据，其余材料保留在文末来源列表。声明与证据是否一致，由审稿和 FACT 继续核验。
- 上下文压缩：报告合成前按预算压缩子任务材料，依次做 L1 相关性过滤、L2 关键句提取和 L3 层级摘要。L3 先逐篇摘要，再汇总成综合摘要。触发压缩时，日志记录压缩前后的估算 token 数。
- 超时降级：达到全局时间预算时，优先交付已生成的报告。只有子任务完成时，直接整理已完成的结论为部分报告。同步模型请求仍受服务端和客户端自身的超时配置约束。
- 共享记忆：长期记忆基于 `SQLite + embedding`，支持去重、候选过滤和冲突检测。
- Red-Blue 对抗：通过报告攻击与修复循环，提高报告稳健性。
- 研究报告级评测：内置 `ResearchBench`、`HotpotQA` 变体，并支持对接官方 `DeepResearch Bench`。

## 仓库结构

```text
configs/       配置文件
docs/          项目文档
evaluation/    评测基准与指标实现
scripts/       CLI 脚本入口
src/           核心代码
tests/         测试与环境检查脚本
```

`src/` 下的核心模块：

- `src/core/`: 配置加载、模块初始化、主执行流程
- `src/planner/`: 任务拆解与规划
- `src/orchestrator/`: 调度与执行
- `src/compressor/`: 上下文压缩
- `src/memory/`: 短期/长期记忆
- `src/adversarial/`: Red-Blue 对抗循环
- `src/tools/`: 搜索、浏览、文件、沙箱等工具
- `src/models/`: LLM 后端路由

## 环境准备

推荐 Python `3.10+`，本地使用虚拟环境运行。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

复制环境变量模板并填写 API Key：

```powershell
Copy-Item .env.template .env.local
```

最常用的变量：

```env
DEFAULT_LLM_BACKEND=openai
OPENAI_API_KEY=your_key
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_MODEL=gpt-4o

SEARCH_BACKEND=bocha
BOCHA_API_KEY=your_key
BOCHA_API_ENDPOINT=https://api.bochaai.com/v1/web-search
```

## 常用运行方式

### 1. 单条研究任务

```powershell
$env:PYTHONPATH='.'
python scripts/run_single.py --query "2025 年 AI Agent 行业趋势" --config configs/openai_bocha.yaml
```

### 2. 交互式 REPL

```powershell
$env:PYTHONPATH='.'
python scripts/run_repl.py
```

### 3. 运行评测

```powershell
$env:PYTHONPATH='.'
python scripts/run_eval.py --benchmark research_bench --num_questions 20 --config configs/openai_bocha.yaml
```

## 配置说明

默认配置文件：

- `configs/default.yaml`: 完整默认配置
- `configs/openai_bocha.yaml`: 使用 OpenAI + Bocha
- `configs/openai_jina.yaml`: 使用 OpenAI + Jina

注意：当前代码的 `load_config()` 是直接加载指定 YAML，不会自动与 `default.yaml` 进行深度合并。实际使用时，应确保目标配置文件中显式包含必要项，或者依赖代码中的兜底默认值。

## 评测体系

项目包含两类评测：

### 内置评测

- `ResearchBench`
- `ResearchBenchWithRefs`
- `HotpotQA` 深度研究变体

内置评测可用于快速验证：

- 事实准确性
- 逻辑一致性
- 引用覆盖
- 报告完整性

### 官方 DeepResearch Bench 对接

仓库提供了桥接脚本，用于生成官方评测所需的：

- `query.jsonl`
- `raw_data/<model>.jsonl`

相关脚本：

- `scripts/prepare_official_deepresearch_bench.py`
- `scripts/run_official_deepresearch_bench.py`

详细说明见：

- `docs/official_deepresearch_bench_pipeline.md`

## 记忆模块设计

项目采用双层记忆结构：

- 短期记忆：维护当前 session 的对话上下文
- 长期记忆：基于 `SQLite + embedding` 存储可复用知识

长期记忆的写入流程：

1. 质量过滤
2. 向量化
3. 基于 `topic / session_id / time window` 做候选过滤
4. 精确相似度匹配
5. 去重与冲突检测

冲突检测采用分层策略：

- 先做结构化候选过滤
- 再做相似度筛选
- 最后仅对少量高相似、存在歧义的样本使用 LLM judge

## License

MIT
