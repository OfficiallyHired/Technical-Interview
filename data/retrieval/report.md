# Encoder Benchmark

Outcome: **inconclusive**

| Model | tuned alpha | nDCG@5 | MRR@5 | p95 latency (ms) | peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|
| Snowflake native | 0.25 | 0.7330 | 0.8889 | 6.70 | 1696.9 |
| Qwen native | 0.25 | 0.7295 | 0.8889 | 6.94 | 3362.9 |

Decision reason: Neither encoder cleared the predeclared BM25 quality gate.

Recall@15 is pool-relative. The 768-dimensional diagnostic is reported separately and is not used to substitute Qwen-native resources.
