# Step 17 — Quantization & Optimization Report

## Model Artifact & Compression

| Metric | FP16 Merged (`Qwen2.5-1.5B`) | Quantized (`Q4_K_M` GGUF) |
|---|---:|---:|
| **Model disk size** | ~3087 MB (3.0 GB) | **940.4 MB** (69.5% smaller) |
| **Measured Ollama runtime memory** | >3,200 MB (exceeds 4 GB GPU) | **1057.2 MB VRAM + 0.0 MB RAM** |
| **Inference latency (`seen`, `zero-shot`)** | — | **824 ms (p50)** |
| **JSON validity (`seen`, `zero-shot`)** | — | **98.40%** |
| **Field F1 (`seen`, `zero-shot`)** | — | **0.9384** |
| **Exact Match (`seen`, `zero-shot`)** | — | **70.40%** |

- **GGUF file:** `C:\Users\npheg\Desktop\project\structured-extraction-llm\models\quantized\qwen2.5-1.5b-structured-q4_k_m.gguf`
- **Ollama model tag:** `qwen2.5-1.5b-structured`