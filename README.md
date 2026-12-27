# MiniRAG Reproduction & Reproducibility Audit (ACL 2026)

**Repository:** https://github.com/wjl222444/minirag-reproduce

An independent, reproducible evaluation of [MiniRAG](https://github.com/HKUDS/MiniRAG) on LiHuaWorld, built as a fork of the upstream repository with an explicit protocol, three query modes, an LLM-judge harness, and error analysis.

> **Scope note.** The paper's exact generator, `Qwen2.5-3B-Instruct`, returned HTTP 403 on the available Alibaba Cloud Model Studio account. This repository therefore contains an **adapted reproduction** using `Qwen3.5-Flash` (hidden thinking disabled) and a `Qwen-Plus` judge. It is not a strict replication of the paper's Qwen2.5-3B cell; all claims below refer to this adapted setup.

## TL;DR (中文)

在 LiHuaWorld 的 637 道题上，以 Qwen3.5-Flash（关闭思考）和 top-k=5 复现 MiniRAG 流程：MiniRAG 准确率 **47.57%±0.31**、错误率 **26.22%±0.63**；同设定下仓库自带的 Naive 和 LightRAG-style 基线为 59.03% 和 64.10%。MiniRAG 在“信息不足”题上最稳（92.31%），但在多跳题上只有 22.22%。另外发现论文正文 top-k=5 与官方代码默认 top-k=60 不一致：20 道 Multi 题、3 轮 judge 中，MiniRAG 准确率从 20.00% 升到 58.33%。详见 [REPORT.md](REPORT.md)。

## Results at a glance

Full LiHuaWorld evaluation: 637/637 questions, 3 randomized-order judge repeats, `top_k=5`.

| Method | Accuracy | Error rate | Abstain | Mean query latency |
|---|---:|---:|---:|---:|
| MiniRAG (`mini`) | 47.57 ± 0.31% | 26.22 ± 0.63% | 26.22 ± 0.54% | 12.4 s |
| Naive (dense chunk retrieval) | 59.03 ± 0.72% | 26.48 ± 0.95% | 14.50 ± 0.65% | 3.2 s |
| Light (repository LightRAG-style path) | 64.10 ± 1.20% | 28.15 ± 1.05% | 7.74 ± 0.48% | 5.0 s |

**By question type (accuracy):**

| Type | n | MiniRAG | Naive | Light |
|---|---:|---:|---:|---:|
| Single | 506 | 45.13% | 60.01% | 64.03% |
| Multi | 66 | 22.22% | 32.83% | 61.11% |
| Null | 65 | **92.31%** | 77.95% | 67.69% |

MiniRAG is the most conservative system: it recognizes unanswerable questions best, but loses coverage on answerable questions—especially multi-hop ones. See [results/RESULTS.md](results/RESULTS.md) for the full tables, majority-vote robustness, latency, usage, and per-question error CSVs.

Majority-vote 95% CIs and paired exact McNemar tests are in [results/significance.json](results/significance.json): the overall MiniRAG–Light accuracy gap is significant (p ≈ 8.6e-13), and MiniRAG's Null-question advantage is also significant (p ≈ 4.0e-5); on Multi questions MiniRAG is significantly behind Light (p ≈ 2.6e-6).

![Accuracy by question type](results/figures/accuracy_by_type.png)

### top_k pilot (20 Multi questions, 3 judge repeats)

The paper text states top-k=5 documents; the official code's `QueryParam.top_k` default is 60. On the same first 20 Multi questions (accuracy / error, mean ± std over 3 judge repeats):

| Method | top_k=60 acc / err | top_k=5 acc / err |
|---|---:|---:|
| MiniRAG | 58.33 ± 2.89% / 38.33 ± 2.89% | 20.00 ± 0.00% / 60.00 ± 5.00% |
| Naive | 46.67 ± 2.89% / 51.67 ± 2.89% | 28.33 ± 2.89% / 63.33 ± 5.77% |
| Light | 56.67 ± 7.64% / 33.33 ± 5.77% | 66.67 ± 10.41% / 28.33 ± 15.28% |

This is a 20-question pilot, not a full-dataset estimate, but it identifies a material reproduction variable: at `top_k=60` MiniRAG becomes competitive with Light on these Multi questions, while at `top_k=5` it drops sharply. A full `top_k=60` run was not executed: the measured cost was ~314 s per 10 questions (three modes), suggesting >5 hours for all 637 questions.

![top_k pilot](results/figures/topk_pilot.png)

## What is in this repository

- `scripts/run_experiment.py` — unified runner for indexing and querying all three modes, with resumable JSONL output and concurrent queries.
- `scripts/judge.py` — three-repeat, randomized-order LLM judge following the paper's appendix prompt, with retries and schema repair.
- `scripts/analyze_errors.py` — exports per-mode error/abstention examples by majority vote.
- `scripts/export_results.py` — builds the measured-results artifacts under `results/`.
- `scripts/significance.py` — Wilson intervals and exact McNemar tests on majority verdicts.
- `scripts/make_figures.py` — regenerates the README/report figures from the measured JSON.
- `minirag/llm/api.py` — configurable OpenAI-compatible backend (DashScope or any compatible endpoint).
- `minirag/embeddings.py` — local ONNX MiniLM embeddings (CPU, no PyTorch required).
- `docs/reproduction_protocol.md` — protocol, deviations, and pilot findings.
- `REPORT.md` — full write-up, limitations, error analysis, and resume bullets.
- `tests/mock_openai_server.py` + fixtures — offline end-to-end test without spending API credits.
- `results/` — final measured tables, summaries, and error examples.
- `README_UPSTREAM.md` — original upstream README (preserved).

## Reproducibility issues found in the upstream repository

1. `reproduce/Step_0_index.py` defaults to `gpt-4o-mini` for indexing even when QA is configured with a local small model. Our runner uses one configured model for both.
2. `ainsert` re-runs entity extraction over all previously processed documents on every call; the official per-file loop is therefore quadratic in LLM calls. Our runner indexes the document list in one batch.
3. MiniRAG writes `<working_dir>/minirag.log` before creating the directory; the runner creates it first.
4. `QueryParam.top_k` defaults to 60 while the paper text states top-k=5. See the pilot above.
5. `path2chunk` repeatedly re-splits the same long strings. Caching the split results and replacing Counter additions reduced a profiled MiniRAG query from ~19.7 s to 6.3 s while preserving the retrieval logic.

## Quick start

Tested with Python 3.13 on Windows 11.

```powershell
python -m pip install -r requirements-study.txt
python -m pip install -e .
python scripts\download_embedding_model.py
Copy-Item .env.example .env
# edit .env and set LLM_API_KEY (and JUDGE_API_KEY or reuse LLM_API_KEY)
```

Then run the final configuration:

```powershell
python scripts\run_experiment.py index --working-dir outputs\LiHuaWorld_qwen35flash
python scripts\run_experiment.py query --working-dir outputs\LiHuaWorld_qwen35flash `
  --mode mini,naive,light --top-k 5 --concurrency 8 --max-async 8
python scripts\judge.py --run-name LiHuaWorld_qwen35flash `
  --response-dir outputs\responses --modes mini,naive,light --repeats 3
python scripts\analyze_errors.py --judgment-file outputs\judgments\<file>.jsonl
python scripts\export_results.py
```

The default `.env.example` targets Alibaba Cloud DashScope:

- generator: `qwen3.5-flash` (thinking disabled)
- judge: `qwen-plus` (thinking disabled)
- embeddings: local ONNX `all-MiniLM-L6-v2`

Do not commit `.env`. If `qwen2.5-3b-instruct` becomes available on your account, you can change `LLM_MODEL` and use the same pipeline.

## Offline validation

The full index → query → judge path can be exercised without API spend using the mock server:

```powershell
python tests\mock_openai_server.py --port 8765
# in another terminal, set LLM_API_KEY=dummy, LLM_BASE_URL=http://127.0.0.1:8765/v1
```

The fixture documents and QA are under `tests/fixtures/`. The mock outputs are structurally valid only; they are not meaningful answers.

## Limitations

- Not a strict replication: model, judge, GPU/API serving, and embedding runtime differ from the paper.
- LiHuaWorld only; the paper's BM25/RAPTOR/HippoRAGv2/GraphRAG baselines and the MultiHop-RAG dataset were not evaluated.
- `naive` and `light` are the repository's built-in dense and LightRAG-style paths, not the paper's exact baseline implementations.
- Query stage uses the paper text's `top_k=5`; the official code default is 60. The 20-question top_k=60 pilot suggests this choice matters; a full top_k=60 comparison was infeasible in the available time (estimated >5 hours).
- The judge reports variance across judge repeats on fixed generations, not across generation seeds.

## Citation and credit

This repository is a fork of [HKUDS/MiniRAG](https://github.com/HKUDS/MiniRAG) (MIT). The original implementation and dataset are by Tianyu Fan, Jingyuan Wang, Xubin Ren, and Chao Huang. If you use MiniRAG, cite:

```bibtex
@inproceedings{fan2026minirag,
  title={{MiniRAG}: A Lightweight {RAG} System with Small Language Models},
  author={Fan, Tianyu and Wang, Jingyuan and Ren, Xubin and Huang, Chao},
  booktitle={Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  year={2026},
  pages={37121--37144},
  doi={10.18653/v1/2026.acl-long.1721}
}
```

See [REPORT.md](REPORT.md) for the full adaptation report and resume bullets.
