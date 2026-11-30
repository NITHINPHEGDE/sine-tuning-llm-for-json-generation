# Step 2: Base Model Selection & Configuration

**Project:** Fine-tuned Small LLM for Dynamic Structured JSON Extraction  
**Selected Base Model:** `Qwen/Qwen2.5-1.5B-Instruct`  
**Configuration File:** [`configs/model.yaml`](../configs/model.yaml)

---

## 1. Selection Criteria

To meet the project goals in `note .txt` and work cleanly within our hardware constraints, the base model must satisfy:

1. **Structured JSON & Instruction Following:** Strong out-of-the-box instruction following and JSON generation so baseline (zero-shot, few-shot, constrained decoding) and QLoRA fine-tuning comparisons are meaningful.
2. **Permissive Licensing & Frictionless Access:** Clean open-source licensing for publishing fine-tuned LoRA adapters, merged weights, and model cards on GitHub and Hugging Face (Step 20).
3. **Training & Local Deployment Fit:**
   - **Training (Step 11):** Must fine-tune smoothly with 4-bit QLoRA (PEFT + TRL / Unsloth) at sequence length `2048` on cloud GPUs (Colab/Kaggle).
   - **Local Inference & Evaluation (Steps 17–18):** Detected local GPU is an **NVIDIA GeForce RTX 3050 (4096 MiB / 4 GB VRAM)**. An FP16 1.5B model (~3 GB weights alone) leaves almost no room for KV cache/activations in 4 GB VRAM, whereas a 4-bit NF4 or `Q4_K_M` GGUF quantized ~1.5B model (~1.0–1.2 GB) fits comfortably in 4 GB VRAM alongside Ollama/FastAPI overhead.
4. **Pipeline Simplicity:** Establish the end-to-end data, evaluation, training, and quantization pipeline on one strong candidate first before running alternative model comparisons.

---

## 2. Candidate Evaluation Matrix

| Criteria | `Qwen/Qwen2.5-1.5B-Instruct` | `Qwen/Qwen3-1.7B` | `meta-llama/Llama-3.2-1B-Instruct` |
| :--- | :--- | :--- | :--- |
| **Role in Plan** | **Primary candidate (Selected)** | Alternative | Comparison |
| **Total Parameters** | ~1.54B (~1.31B non-embedding) | ~1.7B (~1.4B non-embedding) | ~1.23B |
| **Architecture** | Dense Transformer, GQA (12 Q / 2 KV heads), RoPE, SwiGLU, RMSNorm | Dense Transformer (28 layers), GQA (16 Q / 8 KV heads), SwiGLU, RMSNorm + QK-Norm | Dense Transformer, GQA, optimized for edge |
| **Context Length** | 32,768 tokens (8,192 max generation) | 32,768 tokens | 128,000 tokens |
| **License** | **Apache 2.0** (permissive, ungated) | **Apache 2.0** (permissive, ungated) | **Llama 3.2 Community License** (custom terms, 700M MAU limit, AUP, gated HF access) |
| **Structured JSON Fit** | Direct instruction-following chat format; clean JSON output without thinking-tag overhead | Strong reasoning, but hybrid thinking behavior can emit `<think>...</think>` blocks unless disabled, complicating strict JSON parsing/baselines | Lightweight 1B capacity; typically weaker zero-shot schema adherence on nested/unseen schemas than 1.5B–1.7B |
| **Tooling Support** | Mature support across Transformers, PEFT, TRL, Unsloth, `llama.cpp`, and Ollama | Supported in recent Transformers / `llama.cpp` / Ollama, requires version-checked templates | Mature ecosystem support, requires HF token/approval for gated downloads |

---

## 3. Decision & Rationale

### Selected Model: `Qwen/Qwen2.5-1.5B-Instruct`

1. **Best balance of capacity and 4 GB VRAM deployability:** At 1.54B parameters, it provides substantially better instruction following and schema comprehension than a 1B model while remaining compact enough to quantize to `Q4_K_M` GGUF and run locally on the RTX 3050 (4 GB VRAM).
2. **Cleanest JSON extraction behavior for baselines and SFT:** Unlike reasoning/thinking-enabled models where `<think>` tokens must be stripped or suppressed during both few-shot evaluation and SFT formatting, `Qwen2.5-1.5B-Instruct` responds directly in standard ChatML format, keeping Step 9–10 baselines (zero-shot, few-shot, constrained decoding) and Step 13 QLoRA training straightforward and reproducible.
3. **Permissive Apache 2.0 license & zero gating friction:** No access-request gates on Hugging Face in Colab/Kaggle notebooks, and completely permissive for publishing adapters/merged weights in Step 20.
4. **Mature library compatibility:** Broadly tested with Hugging Face `transformers`, `peft`, `trl`, `bitsandbytes`, `unsloth`, `llama.cpp`, and `ollama`.

### Deferred Candidates (Post-Pipeline Experiments)

- **`Qwen/Qwen3-1.7B` (Alternative):** Good candidate to benchmark once the dataset, evaluation harness, and QLoRA pipeline are validated (comparing with thinking disabled vs. `Qwen2.5-1.5B-Instruct`).
- **`meta-llama/Llama-3.2-1B-Instruct` (Comparison):** Useful later as a smaller-parameter comparison point to measure accuracy vs. latency/memory trade-offs.

---

## 4. Documented Configuration Summary

All base model settings are centralized in [`configs/model.yaml`](../configs/model.yaml):

- **Model ID:** `Qwen/Qwen2.5-1.5B-Instruct`
- **Sequence Length (`project_max_seq_length`):** `2048` (per Step 13; model supports up to `32768`)
- **QLoRA 4-bit Loading:** `load_in_4bit: true`, `bnb_4bit_quant_type: nf4`, `bnb_4bit_use_double_quant: true`
- **LoRA Target Modules:** `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`
- **Inference Decoding:** `do_sample: false`, `temperature: 0.0`, `max_new_tokens: 512` (deterministic output for repeatable JSON benchmarks)
- **Local Quantization Target:** `GGUF` (`Q4_K_M`) via `llama.cpp`, served locally with `ollama`
