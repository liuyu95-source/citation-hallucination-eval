# 大模型学术论述生成中的引文幻觉评测

Evaluating citation hallucinations in LLM-generated academic discourse — code for an automated, four-stage citation verification pipeline and the experiments built on it.

本仓库提供论文《大模型学术论述生成中的引文幻觉评测研究》的实验代码：从学术问题生成、被测模型作答，到引文自动化核验、统计分析与出图的完整流程。**仓库中不包含任何 API 密钥，也不包含实验产生的回答与结果数据。**

## 方法概览

以「声明 s、标记 c、书目 r、原文 d」四要素构成核验单元 ⟨s, c, r, d⟩，将引文幻觉分为三类八种：

| 类别 | 细分类型 |
|---|---|
| 引文结构对齐幻觉 | 悬空引用、幽灵参考文献、指向错位 |
| 书目元数据幻觉 | 文献虚构、元数据错配 |
| 语义归因幻觉 | 主题偏离、证据缺失、语义冲突 |

自动化核验分四个阶段：① 三元组抽取 → ② 原文检索（Crossref / OpenAlex / arXiv / Semantic Scholar 等，证据为题录 + 摘要）→ ③ 规则判定（结构对齐与书目元数据）→ ④ 多模型判断（语义归因）。核心指标为引文幻觉率 CHR：存在任一类幻觉的引用实例数占行内引用实例总数的比例。

## 目录

```
实验代码/
  config.py             密钥与接口地址（密钥只从环境变量 / .env 读取）
  gen_questions.py      学术问题生成（示例 + 学科/语种/热度三个超参数分层）
  answer_prompts.py     被测模型回答阶段的统一提示词
  run_batch.py          批量实验主入口：抽样 → 作答 → 核验 → 判断 → 汇总（可断点续跑）
  verify_citations.py   阶段一～三：三元组抽取、原文检索、规则判定
  judge_citations.py    阶段四：多模型判断（评判组、同厂替补、多数裁决）
  analyze_batch.py      统计分析（引文幻觉率、置信区间、Friedman、Spearman 等）
  make_figures.py / make_figures_v2.py   论文图表
  paper_numbers.py      写作取数的补充统计
  audit_checks.py       核验结果的抽样自查
  compare_judges.py     候选评判模型的一致率对比
  cc_answers.py         思考强度对比中经 Claude Code 子智能体作答的辅助脚本
  run_pipeline_demo.py  单题全流程演示
实验数据/queries/qgen_examples_v6.json   问题生成所用的提问示例
```

## 使用

```bash
pip install -r requirements.txt
cp .env.example .env        # 填入自己的密钥；.env 已被 .gitignore 排除
```

`.env` 中用到的变量：`DEEPSEEK_API_KEY`、`QWEN_API_KEY`、`KIMI_API_KEY`、`ZHIPU_API_KEY`、`MINIMAX_API_KEY`、`BAI_API_KEY`（海外模型所用的第三方聚合接口）。也可以直接设置同名环境变量。只做离线分析和出图时不需要任何密钥。

在 `实验代码/` 目录下按顺序运行：

```bash
python gen_questions.py                    # 生成 120 题题库（写入 实验数据/queries/）
python run_batch.py sample                 # 分层抽样 48 题并固定
python run_batch.py all --workers 6        # 作答 → 核验 → 判断（也可分阶段：answer / verify / judge）
python run_batch.py status                 # 查看各模型各阶段进度
python analyze_batch.py                    # 汇总统计，输出 实验数据/batch/分析/
python make_figures_v2.py                  # 出图
```

`run_batch.py` 的完整参数见文件头部说明。各阶段结果均落盘，已完成的单元会自动跳过；检索与模型调用带本地缓存。

## 说明

- 被测模型的清单、接口与思考档位在 `run_batch.py` 的 `MODELS` 中配置；评判组在 `judge_citations.py` 中配置，评判模型与被测模型同厂时自动换用替补。
- 语义归因判断的证据仅为题录与摘要（部分文献无法获取摘要，记为「无法判定」且不计为幻觉），相关幻觉率应理解为摘要证据条件下的估计。
- 调用商业大模型接口与学术数据库接口会产生费用并受限速约束，请先用 `--limit` 小规模试跑。
- 实验产生的回答、核验缓存与结果文件体积较大，已通过 `.gitignore` 排除。

## 引用

论文信息待补充。
