# MiniRAG Reproduction Protocol (working document)

This document records the protocol and known deviations before real API runs,
so the final report can distinguish "what the paper did", "what the official
repository does", and "what this reproduction does".

## 1. Target paper and result

- Paper: **MiniRAG: A Lightweight RAG system with Small Language Models**,
  ACL 2026 (Long Papers), pp. 37121–37144.
- Primary target: **LiHuaWorld**, `Qwen2.5-3B-Instruct` row of ACL Table 1:
  - MiniRAG **accuracy 46.78 ± 4.55%**, **error rate 24.33 ± 3.77%**.
  - The ACL Table 2 ablation reports 46.93 ± 4.55% for the same cell; this
    small inconsistency is in the paper and should be mentioned in the report.
- The GitHub README still shows an older table (e.g. 48.75 / 26.02 for
  Qwen2.5-3B); this study uses the ACL 2026 camera-ready table as primary
  target and treats README numbers as legacy.
- **Model availability update (2026-12-27):** on the available Alibaba Cloud
  Model Studio account, `qwen2.5-3b-instruct`, `qwen2.5-1.5b-instruct` and
  `qwen2.5-0.5b-instruct` all returned HTTP 403 `Access denied` (the 3B model
  also did not appear in the account's `/models` list). The exact 3B target is
  therefore not reproducible on this account. We proceed with an explicitly
  labeled adapted reproduction using **`qwen3.5-flash`** (35B MoE, 3B active;
  hybrid thinking) with hidden thinking disabled. Its results are **not**
  directly comparable to the paper's Qwen2.5-3B cell; the paper numbers serve
  as context, and the main evidence will be within-run MiniRAG vs. baselines.

## 2. Dataset facts (computed locally)

- LiHuaWorld: 442 text documents, 637 questions.
- Question types: Single 506, Multi 66, Null 65. Null answers are
  `"Insufficient information"`.
- MiniRAG chunking settings from the paper: 1200 tokens, 100 overlap.
  Running the upstream chunker over all 442 documents produces **516 chunks**.
- Dataset source: the `LiHuaWorld.zip` bundled in the upstream repository.

## 3. Metrics and judge

The paper uses GPT-4o as an LLM judge:

- `1` = correct; `0` = irrelevant / uncertain / abstained; `-1` = incorrect.
- Accuracy = share of `1`; error rate = share of `-1`; the remainder is the
  abstention/uncertain share.
- Each evaluation is repeated three times with randomized answer order; the
  paper reports mean and variance.
- The appendix judge prompt (named `gpt-4o_judge`) is adapted in
  `scripts/judge.py`. We add one explicit rule for the `Insufficient
  information` gold answers so that explicit abstention counts as correct.

Our judge model is configurable. GPT-4o may not be available; if a substitute
is used, the report must name it, record its cost, and include a small manual
agreement check. The primary reproduction target above was judged with GPT-4o,
so a judge-model mismatch is a real threat to exact numerical comparison.

For this project we report the mean and sample standard deviation across the
three judge repeats. Coverage (number of questions with non-empty answers for
all compared methods) is reported next to every score; failed generations are
not silently scored as wrong.

## 4. Implementation choices and deviations

- **Generator (actual run):** `qwen3.5-flash` through the Alibaba Cloud
  DashScope OpenAI-compatible API, with `extra_body={"enable_thinking": false}`.
  This is a model substitution: the paper's Qwen2.5-3B-Instruct was not
  accessible. Qwen3.5-Flash is a 35B-total / 3B-active MoE, so its total
  parameter count (and likely capability) differs from the paper's dense 3B
  SLM. This is a central limitation of the adapted reproduction.
- **Indexing LLM:** the upstream `reproduce/Step_0_index.py` defaults to
  `gpt_4o_mini_complete` even when QA is configured for a small local model.
  This project uses the same configured model for indexing and QA.
- **Judge (actual run):** `qwen-plus`, with hidden thinking disabled. The paper
  used GPT-4o. Keep this substitution visible in the results table.
- **Embeddings:** local ONNX `Xenova/all-MiniLM-L6-v2` (384-d, CPU Runtime)
  instead of PyTorch/Sentence-Transformers. The paper's SLM setting uses
  `all-MiniLM-L6-v2`; the ONNX weights are the same model family. This is a
  runtime deviation introduced because PyTorch CPU wheels did not load on the
  available Windows 11 + Intel i7-10870H machine.
- **Index insertion:** upstream `ainsert` re-runs entity extraction over every
  already-processed document on each call. The upstream `Step_0` loop calls it
  once per file, which would be quadratic in LLM calls. Our runner passes the
  whole document list in one call.
- **Working-directory bug:** MiniRAG opens `<working_dir>/minirag.log` before
  creating the directory; the runner creates it first.
- **Query budget:** paper text says top-k retrieval is 5 documents; the
  official code's `QueryParam.top_k` default is 60. An initial 10-question pilot with
  the default 60 took ~535 s and produced a mean `mini` latency of ~192 s per
  question, dominated by very large contexts. The final evaluation therefore
  uses `top_k=5` (the paper's stated setting) for all three modes. The
  top_k=60 pilot is kept separately as a sensitivity/engineering observation.
- **Top-k pilot finding:** on the same first 20 Multi questions, three
  Qwen-Plus judge repeats gave MiniRAG accuracy **58.33 ± 2.89% at top_k=60**
  vs **20.00 ± 0.00% at top_k=5**; at top_k=60 vs 5, Naive was 46.67% vs 28.33%
  and Light was 56.67% vs 66.67%. This pilot is not a full-dataset estimate,
  but it shows that the paper text vs. official-default ambiguity is material.
  A full top_k=60 run was infeasible (~314 s per 10 questions for all modes,
  estimated >5 hours for 637 questions). We report the full evaluation at
  top_k=5 and flag top_k=60 as the main follow-up.
- **Local CPU optimization:** `path2chunk` repeatedly re-splits the same long
  entity descriptions and source-id strings. Caching
  `split_string_by_multi_markers` results and replacing Counter addition with
  in-place updates preserves the algorithm while reducing a profiled single
  `mini` query from ~19.7 s to 6.3 s. This optimization is documented in
  `REPORT.md`; it changes runtime, not retrieval formulas.

## 5. Planned experiment sequence

1. **M1 — primary reproduction:** index LiHuaWorld with Qwen2.5-3B-Instruct,
   run `mini` mode on all 637 questions, judge with the protocol above, and
   compare with ACL Table 1/2.
2. **M2 — baselines:** run the code's built-in `naive` and `light` query modes
   on the same index. These are *not* identical to the paper's BM25 /
   end-to-end LightRAG baselines; label them as dense-Naive and
   LightRAG-style, and state the difference. If budget permits, add a BM25
   baseline as an explicit extension.
3. **M3 — one ablation:** query-level `top_k` sensitivity (default vs 5/10/30)
   or retrieval-mode ablation. Report accuracy, error rate, response latency,
   storage size, and judge coverage.
4. **M4 — one small improvement:** only after M1–M3 work; candidates include a
   reranker or hybrid retrieval at answer time, an improved judge-protocol
   check, or a newer small model. The report will state whether the change
   actually helped.
5. **Reporting:** README with paper-vs-ours table, error examples by question
   type, storage/time measurements, and a short resume bullet block.

## 6. Current status

- Real API key validated; `qwen-plus` returned a normal completion.
- Exact Qwen2.5 models returned 403; accessible models include `qwen-flash`,
  `qwen3.5-flash` and `qwen-plus`.
- First real smoke run with thinking enabled was slow (3 chunks, 259 s, 26,439
  completion tokens). With `enable_thinking=false`, the same 3 chunks took
  11.2 s and 1,305 completion tokens.
- Smoke retrieval validated all three modes on the 3-document index; a query
  for a question whose evidence was not in those 3 documents correctly
  produced an abstention.
- Full LiHuaWorld indexing with `qwen3.5-flash` (thinking disabled,
  `max_tokens=2048`) completed: 442 documents, 516 chunks, 2,433 graph nodes,
  5,023 edges, 1,032 API calls, 3,750,578 tokens, 1,917 s indexing time;
  storage 27.36 MB. Nine calls hit the 2,048-token cap (<1%).
- Full query evaluation completed for 637/637 questions in all three modes with
  `top_k=5`, concurrency 8. Results (3 judge repeats, Qwen-Plus):
  MiniRAG 47.57 ± 0.31% accuracy / 26.22 ± 0.63% error; Naive 59.03 ± 0.72 /
  26.48 ± 0.95; Light 64.10 ± 1.20 / 28.15 ± 1.05. Judge coverage 637/637.
  `mini` single-query latency after the CPU optimization is about 6.3 s
  (pre-optimization ~19.7 s); a top_k=60 single query after optimization took
  about 27 s.
- Storage after evaluation is ~28.3 MB. Detailed tables and error examples are
  in `results/RESULTS.md` and `REPORT.md`.
