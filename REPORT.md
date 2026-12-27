# MiniRAG (ACL 2026) — Adapted Reproduction Report

## Abstract

We rebuilt and stress-tested the MiniRAG pipeline on LiHuaWorld (442 documents,
637 questions). The paper's Qwen2.5-3B-Instruct checkpoint was not accessible
through the available Alibaba Cloud Model Studio account (HTTP 403), so the
generator is **Qwen3.5-Flash** with hidden thinking disabled, the embeddings are
local ONNX MiniLM, and the judge is **Qwen-Plus**. This is therefore an
**adapted reproduction**, not a claim of exact numerical replication.

At `top_k=5` (the paper's stated setting) on all 637 questions, MiniRAG reaches
**47.57 ± 0.31% accuracy / 26.22 ± 0.63% error**, close to the paper's
Qwen2.5-3B cell (46.78 ± 4.55% / 24.33 ± 3.77%) but not obtained from the same
model. In the same adapted setup the repository's built-in baselines are
stronger overall: dense `naive` 59.03% accuracy and `light` 64.10%. The
question-type breakdown shows where MiniRAG actually helps: it is best at
`Null` questions (92.31% accuracy, i.e. correct abstention) but weakest on
multi-hop questions (22.22% vs 61.11% for `light`). A 20-question, three-repeat
pilot on Multi questions shows that the official default `top_k=60` raises
MiniRAG accuracy from 20.00% to 58.33%, identifying a material spec-vs-code
ambiguity.

**Main lesson:** the exact target-model replication was blocked by model
availability, and under a strong current efficient model the paper's relative
MiniRAG advantage did not carry over. The reproduction still produces a
useful, auditable picture of what MiniRAG's graph retrieval gets right and
wrong.

## 1. Target and deviations

- **Paper:** Tianyu Fan, Jingyuan Wang, Xubin Ren, Chao Huang. 2026.
  *MiniRAG: A Lightweight RAG system with Small Language Models.* ACL 2026
  (Long Papers), pp. 37121–37144. https://aclanthology.org/2026.acl-long.1721/
- **Paper reference (LiHuaWorld, Qwen2.5-3B-Instruct):**
  MiniRAG 46.78 ± 4.55% accuracy / 24.33 ± 3.77% error (Table 1);
  the same cell in Table 2 is 46.93 ± 4.55% (the paper has a 0.15-point
  inconsistency).
- **Generator actually used:** `qwen3.5-flash`, `enable_thinking=false`.
  `qwen2.5-3b-instruct` returned HTTP 403; the smaller Qwen2.5 0.5B/1.5B models
  also returned 403 and the 3B model was absent from the account's `/models`
  listing.
- **Judge:** `qwen-plus`, `enable_thinking=false`, three randomized-order
  repeats. The paper used GPT-4o.
- **Embedding:** `sentence-transformers/all-MiniLM-L6-v2` via ONNX Runtime CPU
  (384-d).
- **Baselines:** `naive` = dense chunk retrieval; `light` = the repository's
  LightRAG-style query path on the same index. These are **not** the paper's
  BM25 / end-to-end LightRAG baselines.

## 2. Protocol

- LiHuaWorld: 442 documents; 637 questions (Single 506, Multi 66, Null 65).
  Null answers are `Insufficient information`.
- Chunking: 1200 tokens, 100 overlap → 516 chunks.
- Query setting: `top_k=5`, all three modes, concurrency 8.
- Metrics: LLM judge score `1` = correct, `0` = irrelevant/uncertain/abstain,
  `-1` = incorrect. Accuracy is the 1-rate; error rate is the -1-rate. Mean±std
  is over three judge repeats with answer order randomized.
- The judge prompt is adapted from the paper's appendix (`gpt-4o_judge`) with
  an explicit rule for `Insufficient information` gold answers.
- Indexing: Qwen3.5-Flash, `max_tokens=2048`, thinking disabled. 9/1032 calls
  hit the 2048 ceiling (<1%).

## 3. Results

### 3.1 Main evaluation (N=637, top_k=5, 3 judge repeats)

| Method | Accuracy | Error rate | Abstain | Mean latency |
|---|---:|---:|---:|---:|
| MiniRAG (`mini`) | 47.57 ± 0.31% | 26.22 ± 0.63% | 26.22 ± 0.54% | 12.4 s |
| Naive (dense) | 59.03 ± 0.72% | 26.48 ± 0.95% | 14.50 ± 0.65% | 3.2 s |
| Light (repo LightRAG-style) | 64.10 ± 1.20% | 28.15 ± 1.05% | 7.74 ± 0.48% | 5.0 s |

Judge coverage: 637/637 questions, 1911/1911 calls parsed, no API errors.
Mean latency is elapsed query time at concurrency 8 (wall-clock per question
while the batch is running), not pure API latency.

Paper reference: MiniRAG 46.78 ± 4.55% / 24.33 ± 3.77%; LightRAG
41.76 ± 3.77% / 30.77 ± 2.83% (ACL 2026 Table 1, Qwen2.5-3B-Instruct).
Because the generator, judge, and `light` baseline implementation differ, the
two tables are not directly comparable. In particular, MiniRAG's absolute
accuracy being close to 46.78% should not be read as a successful replication.

### 3.2 By question type

| Type | n | Method | Accuracy | Error | Abstain |
|---|---:|---|---:|---:|---:|
| Single | 506 | MiniRAG | 45.13% | 25.56% | 29.31% |
| Single | 506 | Naive | 60.01% | 23.85% | 16.14% |
| Single | 506 | Light | 64.03% | 27.01% | 8.96% |
| Multi | 66 | MiniRAG | 22.22% | 51.52% | 26.26% |
| Multi | 66 | Naive | 32.83% | 53.03% | 14.14% |
| Multi | 66 | Light | 61.11% | 35.35% | 3.54% |
| Null | 65 | MiniRAG | 92.31% | 5.64% | 2.05% |
| Null | 65 | Naive | 77.95% | 20.00% | 2.05% |
| Null | 65 | Light | 67.69% | 29.74% | 2.56% |

The trade-off is clear: MiniRAG is the most conservative system (26.22%
overall abstention) and the best at recognizing unanswerable questions, while
`light` has the best coverage and accuracy on answerable Single/Multi
questions. On Multi questions, MiniRAG abstains 26.26% of the time and is
wrong 51.52% of the time; `light` answers 96.46% of them with 61.11% accuracy.

![Accuracy by question type](results/figures/accuracy_by_type.png)

Majority-vote robustness across the three judge repeats gives the same order:
MiniRAG 47.41% accuracy / 25.12% error / 26.84% abstain; Light 64.21% / 28.26%
/ 7.38%. Pairwise (majority, ties excluded), MiniRAG and Light are both
correct on 245 questions, MiniRAG-only on 56, Light-only on 160, and both not
correct on 171.

Wilson 95% confidence intervals for majority-vote accuracy: MiniRAG 47.41%
[43.56, 51.29], Naive 59.18% [55.32, 62.93], Light 64.21% [60.41, 67.83].
Exact two-sided McNemar tests (ties excluded): MiniRAG vs Light p = 8.65e-13
(56 Mini-only vs 160 Light-only); MiniRAG vs Naive p = 5.83e-8 (54 vs 127).
The pattern holds by type: on Multi, MiniRAG vs Light is 3 vs 29, p = 2.56e-6;
on Null, MiniRAG vs Light is 19 vs 1, p = 4.01e-5 in MiniRAG's favor.
MiniRAG vs Naive on Multi is not significant (5 vs 11, p = 0.21), reflecting
that both systems are weak on these multi-hop questions. These are
question-level tests on majority verdicts, not tests over judge repeats.

### 3.3 top_k pilot

The paper text says top-k retrieval is 5 documents; the official code's
`QueryParam.top_k` defaults to 60 and the official query script uses that
default. We ran the same first 20 Multi questions at both settings with three
randomized-order judge repeats:

| Method | top_k=60 accuracy / error | top_k=5 accuracy / error |
|---|---:|---:|
| MiniRAG | 58.33 ± 2.89% / 38.33 ± 2.89% | 20.00 ± 0.00% / 60.00 ± 5.00% |
| Naive | 46.67 ± 2.89% / 51.67 ± 2.89% | 28.33 ± 2.89% / 63.33 ± 5.77% |
| Light | 56.67 ± 7.64% / 33.33 ± 5.77% | 66.67 ± 10.41% / 28.33 ± 15.28% |

This is a 20-question pilot, not a precise full-dataset estimate; still, the
direction is large enough to flag `top_k` as a critical reproduction variable.
At top_k=60 MiniRAG is roughly tied with Light (within one std), whereas at
top_k=5 it drops sharply. A full top_k=60 run was not executed: measured cost
was ~314 s per 10 questions for all three modes, suggesting >5 hours for 637
questions.

![top_k pilot](results/figures/topk_pilot.png)

### 3.4 Cost and runtime

- **Indexing:** 1917 s (≈32 min), 1,032 API calls, 3,750,578 tokens; graph has
  2,433 nodes and 5,023 edges; working directory ≈28 MB (9 calls hit 2,048
  max tokens).
- **Query stage:** 637 × 3 modes; final query process took ≈25.5 min, 3,041
  calls / 11,257,216 tokens, plus 100 calls / 334,749 tokens for the first 20
  questions that were already done. The tracked query log also includes 51
  calls from an aborted pilot (total 3,192 calls / 11,677,677 tokens).
- **Judge:** 1,911 calls / 2,003,103 tokens, 0.8 s average API latency,
  concurrency 6.
- **Query latency (concurrency 8):** MiniRAG mean 12.4 s (p95 21.9 s);
  Naive mean 3.2 s (p95 4.9 s); Light mean 5.0 s (p95 7.1 s).

## 4. Error analysis

The generated per-question error and abstention CSVs are in
`results/error_cases/`. Representative patterns:

1. **Multi-hop temporal questions: MiniRAG misses evidence that Light finds.**
   For example, on questions asking whether Li Hua asked Jennifer about
   preventing muscle soreness before reporting soreness, or whether he asked
   about protein supplements before discussing daily protein powder, MiniRAG
   stated there was no evidence / the order was not supported, while Light
   retrieved the relevant earlier messages and answered correctly. Timestamps
   are critical in LiHuaWorld; the graph retrieval at `top_k=5` often misses
   the earlier fact needed for a temporal comparison.
2. **Null questions: MiniRAG abstains correctly where Light over-answers.**
   Example questions include the gym equipment Wolfgang uses, what Li Hua ate
   for dinner on 20 January 2026, and what payment method he used for groceries
   on 15 April 2026. MiniRAG says the information is unavailable; Light
   produced specific but unsupported details. This matches MiniRAG's 92.31%
   Null accuracy vs Light's 67.69%.
3. **Single-hop questions: MiniRAG's abstention rate is costly.** On 506
   Single questions, MiniRAG abstains 29.31% of the time vs 8.96% for Light;
   when it does answer, it is often correct, but its coverage is lower.

Examples are illustrative, not a formal annotation; the judge labels are the
source of the aggregate numbers.

## 5. Engineering contributions

1. Unified generator for indexing and QA; the upstream indexing default was
   `gpt-4o-mini` while QA could use a different local model.
2. Batched indexing to avoid upstream `ainsert` re-extracting every processed
   document on each call.
3. Offline mock server validating index → query → judge end-to-end without API
   spend.
4. CPU optimization: memoizing repeated `split_string_by_multi_markers` calls
   and replacing Counter allocations. A profiled MiniRAG query dropped from
   ≈19.7 s to 6.3 s (single-query, top_k=5), while preserving retrieval logic.
5. Reproducible judge protocol with randomized answer order, three repeats,
   schema repair/retry, resumable JSONL output, and error-example export.

## 6. Limitations

- **Not a strict replication:** target model Qwen2.5-3B unavailable; generator
  and judge were substituted; embedding runtime changed to ONNX.
- **Benchmark scope:** only LiHuaWorld; MultiHop-RAG, BM25/RAPTOR/HippoRAGv2
  baselines, and the paper's GraphRAG were not evaluated.
- **Parameter ambiguity:** full evaluation uses top_k=5 per paper text;
  official code defaults to 60. Pilot suggests this matters a lot.
- **Small pilot:** the top_k=60 comparison covers 20 Multi questions with three
  judge repeats and should not be generalized without a full run. A full
  top_k=60 run was infeasible in the available time (~314 s per 10 questions).
- **Judge variance:** the reported std is across judge repeats on fixed
  generations, not across generation seeds. Judge labels are LLM-produced, not
  human-verified at scale.
- **Truncation:** 9 indexing calls reached 2048 output tokens; some extraction
  content may be incomplete.

## 7. Reproduce

```powershell
# from repository root; Python 3.13 tested on Windows 11
python -m pip install -r requirements-study.txt
python -m pip install -e .
python scripts\download_embedding_model.py
# fill .env (copy .env.example) with LLM_API_KEY; do not commit .env
python scripts\run_experiment.py index --working-dir outputs\LiHuaWorld_qwen35flash
python scripts\run_experiment.py query --working-dir outputs\LiHuaWorld_qwen35flash `
  --mode mini,naive,light --top-k 5 --concurrency 8 --max-async 8
python scripts\judge.py --run-name LiHuaWorld_qwen35flash `
  --response-dir outputs\responses --modes mini,naive,light --repeats 3
python scripts\analyze_errors.py --judgment-file outputs\judgments\<file>.jsonl
python scripts\significance.py
python scripts\export_results.py
python scripts\make_figures.py
```

`results/RESULTS.md` contains ready-made tables; `docs/reproduction_protocol.md`
records the protocol decisions and deviations.

## 8. Resume bullets

**Code and measured results:** https://github.com/wjl222444/minirag-reproduce

**中文版**

- **MiniRAG（ACL 2026）适配复现与评测｜独立项目｜2026.12**
  - 复现 MiniRAG 的异构图索引与拓扑增强检索，完成 LiHuaWorld（442 篇文档、637 题）全量索引与 `mini / naive / light` 三模式评测；3 轮 LLM judge，637/637 有效。
  - 在 `top_k=5`、Qwen3.5-Flash 设置下，MiniRAG 准确率 47.57%±0.31、错误率 26.22%±0.63；分题型发现其 Null 题准确率 92.31%（最佳）但 Multi 仅 22.22%，定位多跳检索与时间证据覆盖瓶颈。
  - 识别论文正文 `top-k=5` 与官方代码默认 `top_k=60` 的口径差异；20 道 Multi 题、3 轮 judge 的 pilot 显示该参数使 MiniRAG 准确率从 58.33% 降至 20.00%，并修复官方逐文件索引重复抽取、索引/问答模型不一致等问题。
  - 优化路径检索中的重复字符串切分与计数逻辑，单题处理从 19.7s 降至 6.3s；搭建统一评测、3 轮 judge、错误分析与离线 mock 测试，代码、数据与报告开源。

**English version**

- *Adapted reproduction and audit of MiniRAG (ACL 2026).* Built an end-to-end
  evaluation harness for LiHuaWorld (442 documents, 637 questions) with three
  query modes and a three-repeat LLM-judge protocol (637/637 valid judgments).
- Measured 47.57% ± 0.31 accuracy / 26.22% ± 0.63 error for MiniRAG at
  top_k=5 with Qwen3.5-Flash; identified a sharp question-type split: best on
  unanswerable Null questions (92.31%) but weak on multi-hop questions
  (22.22%), pointing to temporal-evidence coverage as the bottleneck.
- Flagged a material spec-vs-code mismatch: the paper states top-k=5 while the
  official code defaults to 60; a 20-question pilot moved MiniRAG accuracy from
  20.00% to 58.33%. Also fixed upstream issues (per-file re-extraction,
  mismatched indexing/QA models) and cut single-query latency from 19.7 s to
  6.3 s.

> Only use the first two bullets in a resume if you can explain the model
> substitution and the negative relative result in an interview. The exact
> paper model was not available; do not present this as a strict replication.

## References

1. Fan, Wang, Ren, Huang. *MiniRAG: A Lightweight RAG system with Small
   Language Models.* ACL 2026. DOI: 10.18653/v1/2026.acl-long.1721.
2. HKUDS. *MiniRAG* repository. https://github.com/HKUDS/MiniRAG
3. Alibaba Cloud Model Studio model documentation (accessed 2026-12-27):
   https://help.aliyun.com/zh/model-studio/
