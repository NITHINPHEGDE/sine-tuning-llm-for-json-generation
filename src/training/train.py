"""
src/training/train.py  — QLoRA fine-tuning (Steps 12 & 13)

Runs on a cloud CUDA GPU (Google Colab T4 / Kaggle GPU).
Automatically selects fp16 on T4 (sm_75) and bf16 on A100/L4 (sm_80+).

Usage:
    python src/training/train.py --config configs/training.yaml
    python src/training/train.py --config configs/training.yaml --check-data
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import yaml

ROOT_DIR = Path(__file__).resolve().parents[2]
(ROOT_DIR / "logs").mkdir(exist_ok=True)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(ROOT_DIR / "logs" / "train.log", mode="a", encoding="utf-8"),
    ],
)
log = logging.getLogger(__name__)

# Matches SYSTEM_ZERO_SHOT in src/evaluation/benchmark.py exactly
SYSTEM_PROMPT = (
    "You are a structured data extraction assistant. "
    "Extract information from the user's text exactly according to the provided JSON schema. "
    "Return ONLY a valid JSON object — no explanation, no markdown fences, no extra text. "
    "Set any field to null if the information is not explicitly stated in the text."
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_config(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                log.warning(f"[{path.name}:{lineno}] Skipping: {exc}")
    return rows


def to_messages(example: dict[str, Any]) -> list[dict[str, str]]:
    """Convert one dataset row into chat messages (same format as benchmark.py)."""
    schema_str = json.dumps(example["schema"], indent=2, ensure_ascii=False)
    return [
        {"role": "system",    "content": SYSTEM_PROMPT},
        {"role": "user",      "content": f"Schema:\n{schema_str}\n\nText:\n{example['input']}"},
        {"role": "assistant", "content": json.dumps(example["output"], ensure_ascii=False)},
    ]


# ---------------------------------------------------------------------------
# Data check (no GPU / torch required)
# ---------------------------------------------------------------------------

def check_data(cfg: dict[str, Any]) -> None:
    train_rows = load_jsonl(ROOT_DIR / cfg["paths"]["train_file"])
    val_rows   = load_jsonl(ROOT_DIR / cfg["paths"]["validation_file"])
    if not train_rows or not val_rows:
        raise RuntimeError("Train or validation dataset is empty.")
    log.info(f"Config OK | model={cfg['model']['huggingface_id']}")
    log.info(f"Train examples: {len(train_rows)} | Validation examples: {len(val_rows)}")
    log.info(f"Sample formatted messages:\n{json.dumps(to_messages(train_rows[0]), indent=2, ensure_ascii=False)}")


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(cfg: dict[str, Any]) -> None:
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    if not torch.cuda.is_available():
        raise RuntimeError(
            "No CUDA GPU found. Run QLoRA training on Google Colab or Kaggle GPU."
        )

    # ── Capability-based dtype ────────────────────────────────────────────────
    # T4 = sm_75  → fp16  (bf16 backward not supported)
    # L4 / A100   = sm_80+ → bf16
    major, minor = torch.cuda.get_device_capability(0)
    compute_dtype = torch.float16   # always fp16; AMP disabled, so bf16 never needed
    log.info(f"GPU: {torch.cuda.get_device_name(0)} (sm_{major}{minor}) | AMP disabled | LoRA in fp32 | bnb compute=fp16")

    model_cfg  = cfg["model"]
    quant_cfg  = cfg["quantization"]
    lora_cfg   = cfg["lora"]
    train_cfg  = cfg["training"]
    paths_cfg  = cfg["paths"]

    model_id   = model_cfg["huggingface_id"]
    output_dir = ROOT_DIR / paths_cfg["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Tokenizer ─────────────────────────────────────────────────────────────
    log.info(f"Loading tokenizer: {model_id}")
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        trust_remote_code=model_cfg.get("trust_remote_code", False),
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # ── Datasets ──────────────────────────────────────────────────────────────
    train_rows = load_jsonl(ROOT_DIR / paths_cfg["train_file"])
    val_rows   = load_jsonl(ROOT_DIR / paths_cfg["validation_file"])
    log.info(f"Loaded train={len(train_rows)}, validation={len(val_rows)}")

    def fmt(ex: dict[str, Any]) -> dict[str, str]:
        return {"text": tokenizer.apply_chat_template(
            to_messages(ex), tokenize=False, add_generation_prompt=False
        )}

    train_ds = Dataset.from_list([fmt(r) for r in train_rows])
    val_ds   = Dataset.from_list([fmt(r) for r in val_rows])

    # ── 4-bit Base Model ──────────────────────────────────────────────────────
    log.info("Loading 4-bit quantized base model...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,   # fp16 on T4, bf16 on A100/L4
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        torch_dtype=compute_dtype,
        device_map="auto",
        trust_remote_code=model_cfg.get("trust_remote_code", False),
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)

    # ── LoRA Adapter ──────────────────────────────────────────────────────────
    # Build adapter HERE (not inside SFTTrainer) so we can cast params before training
    peft_config = LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["lora_alpha"],
        lora_dropout=lora_cfg["lora_dropout"],
        bias=lora_cfg.get("bias", "none"),
        task_type="CAUSAL_LM",
        target_modules=lora_cfg["target_modules"],
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    # ── Warmup steps (warmup_ratio removed in newer trl/transformers) ─────────
    effective_bs = (
        train_cfg["per_device_train_batch_size"]
        * train_cfg["gradient_accumulation_steps"]
    )
    total_steps  = (len(train_rows) // effective_bs) * train_cfg["num_train_epochs"]
    warmup_steps = int(total_steps * float(train_cfg.get("warmup_ratio", 0.05)))

    # ── SFTConfig ─────────────────────────────────────────────────────────────
    # fp16=False, bf16=False: disable AMP entirely.
    # With a 4-bit quantized base model the LoRA adapters are tiny (~6 MB in fp32),
    # so we fit in VRAM without AMP. This eliminates the
    # _amp_foreach_non_finite_check_and_unscale_cuda BFloat16 crash on T4.
    sft_config = SFTConfig(
        output_dir=str(output_dir),
        num_train_epochs=train_cfg["num_train_epochs"],
        learning_rate=float(train_cfg["learning_rate"]),
        lr_scheduler_type=train_cfg["lr_scheduler_type"],
        warmup_steps=warmup_steps,
        weight_decay=float(train_cfg["weight_decay"]),
        per_device_train_batch_size=train_cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=train_cfg["per_device_eval_batch_size"],
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        max_length=train_cfg["max_seq_length"],
        dataset_text_field="text",
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        fp16=False,   # AMP disabled — avoids BF16 grad-scaler crash on T4 (sm_75)
        bf16=False,   # 4-bit base + fp32 LoRA fits fine in 16 GB T4 VRAM
        logging_steps=train_cfg["logging_steps"],
        eval_strategy=train_cfg["eval_strategy"],
        eval_steps=train_cfg["eval_steps"],
        save_strategy=train_cfg["save_strategy"],
        save_steps=train_cfg["save_steps"],
        save_total_limit=train_cfg["save_total_limit"],
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        seed=train_cfg["seed"],
        report_to="none",
    )

    # model is already a PeftModel — do NOT pass peft_config again
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        args=sft_config,
        train_dataset=train_ds,
        eval_dataset=val_ds,
    )

    # ── Train ─────────────────────────────────────────────────────────────────
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    log.info("Starting QLoRA training...")
    train_result = trainer.train()
    elapsed_s = time.perf_counter() - t0
    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)

    eval_metrics = trainer.evaluate()

    best_dir = output_dir / "best_adapter"
    trainer.save_model(str(best_dir))
    tokenizer.save_pretrained(str(best_dir))
    log.info(f"Saved best adapter → {best_dir}")

    summary = {
        "model_id": model_id,
        "gpu": torch.cuda.get_device_name(0),
        "dtype": "fp32_lora_4bit_fp16",
        "train_examples": len(train_rows),
        "val_examples": len(val_rows),
        "training_time_s": round(elapsed_s, 2),
        "training_time_min": round(elapsed_s / 60, 2),
        "peak_gpu_memory_gb": round(peak_vram_gb, 2),
        "train_metrics": train_result.metrics,
        "eval_metrics": eval_metrics,
        "best_adapter_dir": str(best_dir),
    }
    sp = ROOT_DIR / paths_cfg.get("summary_file", "results/training_summary.json")
    sp.parent.mkdir(parents=True, exist_ok=True)
    with open(sp, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)

    log.info(
        f"Training complete | {summary['training_time_min']} min | "
        f"Peak VRAM: {summary['peak_gpu_memory_gb']} GB | "
        f"eval_loss: {eval_metrics.get('eval_loss', 'N/A')}"
    )
    log.info(f"Summary → {sp}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Steps 12 & 13 — QLoRA fine-tuning.")
    parser.add_argument(
        "--config", type=Path,
        default=ROOT_DIR / "configs" / "training.yaml",
    )
    parser.add_argument(
        "--check-data", action="store_true",
        help="Validate config and data formatting locally without GPU.",
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    check_data(cfg) if args.check_data else train(cfg)


if __name__ == "__main__":
    main()
