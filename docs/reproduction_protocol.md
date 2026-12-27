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

- **Generator:** Qwen2.5-3B-Instruct through an OpenAI-compatible API
  (Alibaba Cloud DashScope / Model Studio). The paper ran the local Hugging
  Face checkpoint on GPUs. Using the same named model via API is a serving
  deviation, not a model-family change.
- **Indexing LLM:** the upstream `reproduce/Step_0_index.py` defaults to
  `gpt_4o_mini_complete` even when QA is configured for a small local model.
  This project uses the same configured model for indexing and QA.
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
  official code's `QueryParam.top_k` default is 60 and the official query
  script uses the default. Initial reproduction uses the official defaults;
  a top-k sensitivity run is planned as an ablation, not silently mixed into
  the primary result.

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

## 6. Current status (before real API key)

- Environment and offline checks are complete:
  - Python 3.13 environment in `.venv`;
  - ONNX MiniLM model downloaded and verified (384-d); 
  - local init and embedding calls succeeded;
  - a mock OpenAI-compatible server validated indexing, all three query modes
    (`mini`, `naive`, `light`), and the judge/error-analysis scripts.
- No real API request has been made yet; `.env` currently has an empty key.
