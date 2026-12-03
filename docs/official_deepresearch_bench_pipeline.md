# DeepResearch Bench 评测流程


先生成报告，再执行 RACE 或 FACT。每个阶段的产物保存在同一个评测目录。
以下命令从项目根目录运行。获取实测使用的 DeepResearch Bench 版本及 Windows CLI 兼容补丁：

```powershell
git clone https://github.com/Ayanami0730/deep_research_bench.git external/official_deepresearch_bench_workspace
git -C external/official_deepresearch_bench_workspace checkout --detach f2735b5c3636759c22f9e936c0232de8bf545b67
$patch = (Resolve-Path docs/deepresearch_bench_compat.patch).Path
git -C external/official_deepresearch_bench_workspace apply $patch
```

实际生成使用百炼兼容接口。在本地 `.env.local` 中配置 `DEEPSEEK_API_KEY`、`DEEPSEEK_BASE_URL`、`DEEPSEEK_MODEL=deepseek-v4.1-flash-1017` 和 `BOCHA_API_KEY`。判分使用 `LLM_BACKEND=openai`、评分服务的 `OPENAI_BASE_URL` 与 `OPENAI_API_KEY`，FACT 读取使用 `JINA_API_KEY`。

## 生成报告

```powershell
python scripts/prepare_official_deepresearch_bench.py `
  --dataset_path external/official_deepresearch_bench_workspace/data/prompt_data/query.jsonl --language zh --num_questions 3 `
  --benchmark_root outputs/evaluation/my_run --model_name bailian_flash1017 `
  --config configs/benchmark_bailian_zh.yaml --session_id my_run `
  --max-new-questions 3 --max-generation-requests 180 --max-bocha-requests 75 `
  --max-generation-reader-requests 30 --resume
```

复用原目录时，题目顺序、配置、模型路由与会话 ID 需一致。每题结束后保存状态，已完成题会跳过。失败记录和超时草稿留在备份或清单中，评分输入只纳入完整报告。
请求上限累积计算，包含失败或重试的尝试。可在 `data/test_data/manifests/` 查看状态和用量。

## 检查和执行评分

```powershell
python scripts/run_official_deepresearch_bench.py `
  --official_repo external/official_deepresearch_bench_workspace `
  --benchmark_root outputs/evaluation/my_run --model_name bailian_flash1017 `
  --race-model gpt-5.6-sol --clean-model gpt-5.6-sol --fact-model gpt-5.6-sol `
  --strict-judge-model --reader-retries 1 `
  --mode all --max-judge-requests 130 --max-reader-requests 130 --dry-run
```

`--dry-run` 核对题号、报告与题目文本、RACE 参考稿和评分标准并列出阶段。通过后移除 `--dry-run` 执行。`--mode` 可设为 `race`、`fact` 或 `all`。

本地 Python 驱动调用官方评分逻辑。官方副本的 `utils/api.py` 需兼容当前判分服务。评测按 `LLM_BACKEND` 选用 `OPENAI_API_KEY` 或 `OPENROUTER_API_KEY`，FACT 同时需要 `JINA_API_KEY`。

`scores/<model_name>/` 保存题级结果、引用明细、汇总和实际用量。续跑复用已完成项及同一实验内的已读取网页。切换题集、报告或评委时使用新的评测目录。

若需把题目与报告复制到官方仓库的数据目录，使用 `--sync-only`。

