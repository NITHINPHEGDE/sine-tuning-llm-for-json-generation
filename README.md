# Structured Extraction LLM

Fine-tuned **Qwen2.5-1.5B-Instruct** using **4-bit NF4 QLoRA** for **dynamic structured JSON extraction** from unstructured text given arbitrary, user-defined JSON schemas—generalizing across domains while minimizing hallucinations, quantized to **GGUF Q4_K_M** (`940.4 MB`) and served locally via **FastAPI + Ollama**.

---

## Architecture

```
Unstructured Text + Dynamic JSON Schema
                 │
                 ▼
   FastAPI (/extract & /prompt-to-json)
                 │
                 ▼
   Ollama (qwen2.5-1.5b-structured, Q4_K_M, 1.06 GB VRAM)
                 │
                 ▼
   JSON Parser + Schema Compliance Validator
```

---

## Key Results

### 1. Base vs. Fine-Tuned Evaluation (`Qwen2.5-1.5B`, Q4_K_M via Ollama)

Evaluated across **2,350** test examples in three leakage-controlled splits: **seen** (`750`), **unseen-schema** (`600`), and **unseen-domain** (`1,000`).

| Dataset | Mode | Base EM | Fine-Tuned EM | Base F1 | Fine-Tuned F1 | Base Hallucination | Fine-Tuned Hallucination |
|---|---|---:|---:|---:|---:|---:|---:|
| **seen** (`n=750`) | `zero-shot` | 61.2% | **70.4%** (+9.2%) | 0.9088 | **0.9384** | 15.1% | **1.2%** (-13.9%) |
| **seen** (`n=750`) | `constrained` | 59.1% | **68.8%** (+9.7%) | 0.9062 | **0.9464** | 10.7% | **2.4%** (-8.3%) |
| **unseen-domain** (`n=1,000`) | `zero-shot` | 57.9% | **60.9%** (+3.0%) | 0.8984 | **0.9103** | 7.5% | **1.6%** (-5.9%) |
| **unseen-domain** (`n=1,000`) | `constrained` | 57.2% | **63.9%** (+6.7%) | 0.8923 | **0.9196** | 8.1% | **4.9%** (-3.2%) |
| **unseen-schema** (`n=600`) | `zero-shot` | **64.2%** | 38.0% | **0.9159** | 0.8751 | **6.0%** | 8.7% |
| **unseen-schema** (`n=600`) | `constrained` | **64.7%** | 54.2% | **0.9131** | 0.8895 | **6.0%** | 10.3% |

**Highlights:**
- **12× fewer hallucinations** on `seen` (`15.1% → 1.2%`) and **4.7× fewer** on `unseen-domain` (`7.5% → 1.6%`).
- **+9.2% Exact Match** (`61.2% → 70.4%`) on `seen` (`zero-shot`) and **+6.7% Exact Match** (`57.2% → 63.9%`) on `unseen-domain` (`constrained`).
- `constrained` decoding recovers `unseen-schema` schema compliance from **71.2% → 98.8%**.

---

### 2. QLoRA Training Summary

| Parameter / Metric | Value |
|---|---|
| **Base Model** | `Qwen/Qwen2.5-1.5B-Instruct` (Apache-2.0) |
| **Method** | 4-bit NF4 QLoRA (`r=16`, `lora_alpha=32`, `lora_dropout=0.05`, all linear projections) |
| **Dataset Split** | 1,900 train / 750 validation (from 5,000 validated examples across 5 domains & 27 schemas) |
| **Hardware** | Google Colab Tesla T4 (16 GB) |
| **Training Time** | **66.47 min** (3 epochs, effective batch size 16, `lr=2e-4` cosine) |
| **Peak GPU VRAM** | **1.89 GB** |
| **Final Validation Loss** | **0.1253** (**95.25%** mean token accuracy) |

---

### 3. Error Analysis (`qwen2.5-1.5b-structured`, `zero-shot`, 985 / 2,350 failures)

| Failure Category | Count | % of Failures | Key Finding |
|---|---:|---:|---|
| `nested_structure_error` | 440 | 44.7% | Driven by array-of-objects schemas (`legal_obligations_v1`: 196/200 failures) |
| `schema_mismatch` | 229 | 23.2% | Partial overfitting to training field names on synonym schemas (`ecom_product_synonym_v1`, `hr_employee_synonym_v1`) |
| `missing_information` | 216 | 21.9% | Omitted optional/nested fields |
| `hallucinated_information` | 74 | 7.5% | Down from **181 (19.5%)** in the base model |
| `invalid_json` | 26 | 2.6% | Mostly early closing brace between top-level objects |

Full reports: [`results/error_analysis__qwen2.5-1.5b-structured__zero-shot.md`](results/error_analysis__qwen2.5-1.5b-structured__zero-shot.md) and [`results/error_analysis__qwen2.5_1.5b-instruct__zero-shot.md`](results/error_analysis__qwen2.5_1.5b-instruct__zero-shot.md).

---

### 4. Quantization (`llama.cpp` GGUF `Q4_K_M`)

| Metric | FP16 Merged | Quantized (`Q4_K_M`) |
|---|---:|---:|
| **Disk Size** | ~3,087 MB | **940.4 MB** (**69.5% smaller**) |
| **Live Ollama Memory (RTX 3050 4 GB)** | >3,200 MB | **1,057.2 MB VRAM** (`0.0 MB` RAM) |
| **Mean Latency (`seen`, `zero-shot`)** | — | **0.843 s** (`p50 = 0.824 s`) |
| **JSON Validity / Field F1 / Exact Match** | — | **98.4% / 0.9384 / 70.4%** |

---

### 5. Cost & Throughput Benchmark (per 1,000 Requests)

Measured across **2,350** test examples (avg **145.6** input tokens, **49.5** output tokens). Local cost includes hardware amortization (`$0.08/hr`) + electricity (`$0.0144/hr`).

| Metric | Teacher API (`GPT-4o`) | Teacher API (`GPT-4o-mini`) | Fine-Tuned Local (`Q4_K_M` on RTX 3050) |
|---|---:|---:|---:|
| **Cost per 1,000 requests** | \$0.8590 | \$0.0515 | **\$0.0221** (`\$0.0820` on cloud T4) |
| **Average Latency** | ~1.0–2.0 s | ~0.8–1.5 s | **0.843 s** |
| **Local Memory** | 0 MB (cloud) | 0 MB (cloud) | **1,057.2 MB VRAM** |
| **Throughput (single stream)** | Rate-limited | Rate-limited | **1.19 req/s** (~4,270 req/hr) |

---

## Quickstart & API Usage

### 1. Install dependencies
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Register the quantized model in Ollama
Place `qwen2.5-1.5b-structured-q4_k_m.gguf` in `models/quantized/` and run:
```bash
cd models/quantized
ollama create qwen2.5-1.5b-structured -f Modelfile
```

### 3. Start the FastAPI server
```bash
uvicorn src.deployment.app:app --host 127.0.0.1 --port 8000
```
Interactive Swagger UI: `http://127.0.0.1:8000/docs`

- **`POST /extract`** — Extract JSON strictly matching a custom schema:
  ```json
  {
    "text": "Rahul is 25 and works at Google.",
    "schema": {"name": "string", "age": "integer", "company": "string"}
  }
  ```
  Response:
  ```json
  {
    "success": true,
    "data": {"name": "Rahul", "age": 25, "company": "Google"},
    "schema_compliant": true,
    "compliance_error": null,
    "latency_ms": 840.2,
    "model": "qwen2.5-1.5b-structured",
    "error": null
  }
  ```

- **`POST /prompt-to-json`** — Convert raw text to structured JSON without a schema:
  ```json
  {
    "text": "Arun purchased a 2024 Tata Nexon EV for Rs. 15 lakh in Pune."
  }
  ```

### 4. Reproduce Evaluation, Error Analysis & Benchmarks
```bash
python src/evaluation/benchmark.py --mode all --datasets all --ollama-model qwen2.5-1.5b-structured
python src/evaluation/error_analysis.py --model qwen2.5-1.5b-structured --mode zero-shot
python src/quantization/quantize.py --report-only
python src/evaluation/cost_benchmark.py
pytest -q
```

---

## Repository Structure

```
structured-extraction-llm/
├── configs/                 # Model, training, and evaluation YAML configs
├── data/
│   ├── schemas/             # 27 JSON schemas (5 domains + OOD)
│   ├── train.jsonl          # 1,900 training examples
│   ├── validation.jsonl     # 750 validation examples
│   └── test*.jsonl          # seen (750), unseen-schema (600), unseen-domain (1,000)
├── models/quantized/        # Ollama Modelfile (GGUF weights gitignored)
├── results/                 # Summaries, error analysis, quantization & cost reports
├── src/
│   ├── data/                # Data generation, validation, splitting
│   ├── training/            # QLoRA fine-tuning (train.py)
│   ├── evaluation/          # Metrics, benchmark, error analysis, cost benchmark
│   ├── quantization/        # Merge + GGUF Q4_K_M export & memory report
│   └── deployment/          # FastAPI /extract & /prompt-to-json service (app.py)
└── tests/                   # Unit tests
```

## License

Base model `Qwen/Qwen2.5-1.5B-Instruct` is licensed under **Apache-2.0**.
