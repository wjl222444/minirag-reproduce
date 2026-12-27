# MiniRAG adapted reproduction — measured results

These are single-run, adapted-reproduction measurements, not a claim of exact
replication of the paper's Qwen2.5-3B cell. The exact Qwen2.5-3B-Instruct
checkpoint returned HTTP 403 on the available Model Studio account.

## Main evaluation (N=637, top_k=5, qwen3.5-flash, judge=qwen-plus, 3 repeats)

| Method | Accuracy (mean ± std) | Error rate (mean ± std) | Abstain (mean ± std) | Mean latency |
|---|---:|---:|---:|---:|
| mini | 47.57 ± 0.31% | 26.22 ± 0.63% | 26.22 ± 0.54% | 12.4 s |
| naive | 59.03 ± 0.72% | 26.48 ± 0.95% | 14.50 ± 0.65% | 3.2 s |
| light | 64.10 ± 1.20% | 28.15 ± 1.05% | 7.74 ± 0.48% | 5.0 s |

Paper reference (ACL 2026 Table 1, LiHuaWorld, Qwen2.5-3B-Instruct):
MiniRAG 46.78 ± 4.55% acc, 24.33 ± 3.77% err; LightRAG 41.76 ± 3.77% acc,
30.77 ± 2.83% err. The paper uses a different model, and its exact light
baseline is not the repository's built-in `light` query path.

## By question type (mean over 3 judge repeats)

| Type | n | Method | Accuracy | Error | Abstain |
|---|---:|---|---:|---:|---:|
| Single | 506 | mini | 45.13% | 25.56% | 29.31% |
| Single | 506 | naive | 60.01% | 23.85% | 16.14% |
| Single | 506 | light | 64.03% | 27.01% | 8.96% |
| Multi | 66 | mini | 22.22% | 51.52% | 26.26% |
| Multi | 66 | naive | 32.83% | 53.03% | 14.14% |
| Multi | 66 | light | 61.11% | 35.35% | 3.54% |
| Null | 65 | mini | 92.31% | 5.64% | 2.05% |
| Null | 65 | naive | 77.95% | 20.00% | 2.05% |
| Null | 65 | light | 67.69% | 29.74% | 2.56% |

## top_k pilot (first 20 Multi questions, 3 judge repeats)

| Method | top_k=60 acc / err (mean ± std) | top_k=5 acc / err (mean ± std) |
|---|---:|---:|
| mini | 58.33 ± 2.89% / 38.33 ± 2.89% | 20.00 ± 0.00% / 60.00 ± 5.00% |
| naive | 46.67 ± 2.89% / 51.67 ± 2.89% | 28.33 ± 2.89% / 63.33 ± 5.77% |
| light | 56.67 ± 7.64% / 33.33 ± 5.77% | 66.67 ± 10.41% / 28.33 ± 15.28% |

## Efficiency

- Index: 1032 API calls, 3,750,578 tokens, 28.30 MB storage; graph 2,433 nodes / 5,023 edges.
- Query: 3192 API calls, 11,677,677 tokens (includes a small aborted top_k=5 pilot).
- Judge: 1911 API calls, 2,003,103 tokens.
- Query latencies (concurrency 8): mini: mean 12.4s, p95 21.9s; naive: mean 3.2s, p95 4.9s; light: mean 5.0s, p95 7.1s.

## Majority-vote robustness

- MiniRAG: acc 47.41%, err 25.12%, abstain 26.84%.
- Light: acc 64.21%, err 28.26%, abstain 7.38%.
- Pairwise MiniRAG vs Light (ties excluded): both correct 245, MiniRAG only 56, Light only 160, both not correct 171.

See `significance.json` for Wilson 95% intervals and exact two-sided McNemar tests.
- MiniRAG accuracy 95% CI: 43.56–51.29%.
- MiniRAG vs Light exact McNemar p = 8.65e-13 (56 vs 160 discordant).

Majority-vote details, latency, usage, and per-question error CSVs are in
the adjacent JSON files and `error_cases/`.
