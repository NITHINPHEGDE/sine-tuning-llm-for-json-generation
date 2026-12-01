# Structured Extraction LLM

Fine-tuned small language model (`Qwen/Qwen2.5-1.5B-Instruct` with **4-bit NF4 QLoRA**) for **dynamic structured JSON extraction** from unstructured text given arbitrary, user-defined JSON schemas—including unseen domains and missing fields without hallucination.

## Key Results

### Base vs. Fine-Tuned (`Qwen2.5-1.5B`, Q4_K_M via Ollama)

| Dataset | Mode | Base EM | Fine-Tuned EM | Base F1 | Fine-Tuned F1 | Base Hallucination | Fine-Tuned Hallucination |
|---|---|---:|---:|---:|---:|---:|---:|
| **seen** (`n=750`) | `zero-shot` | 61.2% | **70.4%** (+9.2%) | 0.9088 | **0.9384** | 15.1% | **1.2%** (-13.9%) |
| **seen** (`n=750`) | `constrained` | 59.1% | **68.8%** (+9.7%) | 0.9062 | **0.9464** | 10.7% | **2.4%** (-8.3%) |
| **unseen-domain** (`n=1000`) | `zero-shot` | 57.9% | **60.9%** (+3.0%) | 0.8984 | **0.9103** | 7.5% | **1.6%** (-5.9%) |
| **unseen-domain** (`n=1000`) | `constrained` | 57.2% | **63.9%** (+6.7%) | 0.8923 | **0.9196** | 8.1% | **4.9%** (-3.2%) |
| **unseen-schema** (`n=600`) | `zero-shot` | **64.2%** | 38.0% | **0.9159** | 0.8751 | **6.0%** | 8.7% |
| **unseen-schema** (`n=600`) | `constrained` | **64.7%** | 54.2% | **0.9131** | 0.8895 | **6.0%** | 10.3% |

- **Hallucination reduction:** Cut hallucinations by **12×** on `seen` (`15.1% → 1.2%`) and **4.7×** on `unseen-domain` (`7.5% → 1.6%`).
- **Quantization (`Q4_K_M` GGUF):** **940.4 MB** on disk (**69.5% smaller** than 3,087 MB FP16), **1,057.2 MB VRAM** live in Ollama, **0.843 s** mean latency.
- **Cost per 1,000 requests:** **\$0.0221** locally (hardware amortization + electricity) vs. **\$0.8590** on GPT-4o (**~38.9× cheaper**).

## Pipeline Checklist

- [x] **Steps 1–4:** Core theory, base model selection (`Qwen/Qwen2.5-1.5B-Instruct`), 5 domains, 27 dynamic schemas (`data/schemas/domains.json`)
- [x] **Steps 5–8:** 5,000-example dataset generated, validated (`src/data/validate_data.py`), and split with leakage guard (`src/data/split_data.py`: 1,900 train / 750 val / 750 seen test / 600 unseen-schema / 1,000 unseen-domain)
- [x] **Steps 9–10:** Evaluation framework (`src/evaluation/metrics.py`, `src/evaluation/benchmark.py`) and full baseline suite
- [x] **Steps 11–13:** 4-bit QLoRA fine-tuning on Tesla T4 (`src/training/train.py`, `configs/training.yaml`, 66.47 min, `eval_loss=0.1253`, 1.89 GB peak VRAM)
- [x] **Steps 14–16:** Fine-tuned evaluation + automated error analysis (`src/evaluation/error_analysis.py`, `results/error_analysis__qwen2.5-1.5b-structured__zero-shot.md`)
- [x] **Step 17:** LoRA merge, GGUF export & `Q4_K_M` quantization (`src/quantization/quantize.py`, `results/quantization_report.md`)
- [x] **Step 18:** FastAPI deployment backed by Ollama (`src/deployment/app.py`)
- [x] **Steps 19–20:** Cost & throughput benchmark (`src/evaluation/cost_benchmark.py`, `results/cost_benchmark.md`) and documentation

## Quickstart

### 1. Install local dependencies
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

### 3. Run the FastAPI Extraction Service (`POST /extract`)
```bash
uvicorn src.deployment.app:app --host 127.0.0.1 --port 8000
```
Example request:
```bash
curl -X POST http://127.0.0.1:8000/extract \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Rahul is 25 and works at Google.",
    "schema": {"name": "string", "age": "integer", "company": "string"}
  }'
```

### 4. Run Evaluations, Error Analysis & Cost Benchmark
```bash
python src/evaluation/benchmark.py --mode all --datasets all --ollama-model qwen2.5-1.5b-structured
python src/evaluation/error_analysis.py --model qwen2.5-1.5b-structured --mode zero-shot
python src/quantization/quantize.py --report-only
python src/evaluation/cost_benchmark.py
```

## Repository Structure

```
structured-extraction-llm/
├── configs/                 # Model, training, and evaluation YAML configs
├── data/
│   ├── schemas/             # 27 JSON schemas (5 domains + OOD)
│   ├── train.jsonl          # 1,900 training examples
│   ├── validation.jsonl     # 750 validation examples
│   └── test*.jsonl          # seen (750), unseen-schema (600), unseen-domain (1,000)
├── results/                 # Benchmark summaries, error analysis, quantization & cost reports
├── src/
│   ├── data/                # Data generation, validation, splitting
│   ├── training/            # QLoRA training script (train.py)
│   ├── evaluation/          # Metrics, benchmark, error analysis, cost benchmark
│   ├── quantization/        # Merge + GGUF Q4_K_M export & memory report
│   └── deployment/          # FastAPI /extract API (app.py)
└── tests/                   # Unit tests
```

## License

Base model `Qwen/Qwen2.5-1.5B-Instruct` is licensed under Apache-2.0.
