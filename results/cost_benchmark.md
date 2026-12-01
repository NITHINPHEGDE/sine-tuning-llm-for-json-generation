# Step 19 — Cost & Performance Benchmark

Measured across **2350** test examples (avg **145.6** input tokens, **49.5** output tokens per request).

| Metric | Teacher API (`GPT-4o`) | Teacher API (`GPT-4o-mini`) | Fine-Tuned Local (`Q4_K_M` on RTX 3050) |
|---|---:|---:|---:|
| **Cost per 1,000 requests** | \$0.8590 | \$0.0515 | **\$0.0221** (\$0.0820 on cloud T4) |
| **Average latency** | ~1.0–2.0 s | ~0.8–1.5 s | **0.843 s** |
| **Local memory requirement** | 0 MB (cloud) | 0 MB (cloud) | **1057.2 MB VRAM** |
| **Extraction accuracy (`seen` F1 / EM)** | ~1.00 / ~100% (oracle) | ~0.95+ | **0.9384 F1 / 70.4% EM** |
| **Throughput (single stream)** | API rate-limited | API rate-limited | **1.19 req/s** (4284 req/hr) |

### Cost Notes
- Local inference is **not** treated as free: cost includes hardware amortization (\$0.08/hr) + electricity (120W @ \$0.12/kWh = \$0.0144/hr).
- Running 1,000 requests takes ~0.23 hours at 0.843s/req → **\$0.0221** locally, ~**38.9x cheaper** than GPT-4o.