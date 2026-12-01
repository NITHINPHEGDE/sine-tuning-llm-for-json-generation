"""
src/evaluation/benchmark.py
Step 9 — Evaluate the base model before fine-tuning.

Runs the model (via Ollama) against test datasets and records all metrics
defined in note.txt Step 9:
  • JSON validity
  • Schema compliance
  • Exact match
  • Field precision / recall / F1
  • Hallucination rate
  • Latency

Also implements the four baselines from Step 10:
  Baseline 1 — zero-shot   : model receives instruction + schema + input
  Baseline 2 — few-shot    : prepend k examples of correct extraction
  Baseline 3 — teacher     : placeholder column in the report
                             (actual teacher outputs already exist as 'output'
                              in the dataset — reuse them as an oracle baseline)
  Baseline 4 — constrained : model is given a strict JSON-only system prompt
                             (soft constraint via prompting; full grammar
                              constrained decoding requires llama.cpp/vLLM)

Usage
─────
  # Zero-shot baseline on the seen test set:
  python src/evaluation/benchmark.py --mode zero-shot

  # Few-shot baseline on all three test sets:
  python src/evaluation/benchmark.py --mode few-shot --datasets seen unseen-schema unseen-domain

  # Constrained decoding (JSON-only system prompt) baseline:
  python src/evaluation/benchmark.py --mode constrained

  # Oracle / teacher baseline (no model calls — scores teacher labels directly):
  python src/evaluation/benchmark.py --mode teacher

  # Run all four baselines on all datasets:
  python src/evaluation/benchmark.py --mode all --datasets all

  # Limit to 50 examples per dataset for a quick smoke-test:
  python src/evaluation/benchmark.py --mode zero-shot --max-examples 50

  # Use a different Ollama model:
  python src/evaluation/benchmark.py --mode zero-shot --ollama-model qwen2.5:1.5b-instruct
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import yaml

# Allow running from project root without installing the package
ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR / "src"))

from dotenv import load_dotenv

load_dotenv(ROOT_DIR / ".env")

(ROOT_DIR / "logs").mkdir(exist_ok=True)
(ROOT_DIR / "results").mkdir(exist_ok=True)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(ROOT_DIR / "logs" / "benchmark.log", mode="a", encoding="utf-8"),
    ],
)
log = logging.getLogger(__name__)

# Lazy import — only needed when actually scoring
from evaluation.metrics import (  # noqa: E402  (after sys.path insert)
    aggregate_results,
    exact_match,
    field_metrics,
    hallucination_details,
    is_json_valid,
    is_schema_compliant,
)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def load_eval_config() -> dict:
    cfg_path = ROOT_DIR / "configs" / "evaluation.yaml"
    with open(cfg_path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def load_jsonl(path: Path) -> list[dict]:
    examples: list[dict] = []
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                examples.append(json.loads(line))
            except json.JSONDecodeError as exc:
                log.warning(f"[{path.name}:{lineno}] Skipping bad JSON: {exc}")
    return examples


def sample_few_shot_examples(
    pool: list[dict],
    k: int,
    exclude_id: str,
    seed: int = 42,
) -> list[dict]:
    """Sample k examples from the pool, excluding the target example by id."""
    eligible = [ex for ex in pool if ex.get("id") != exclude_id]
    rng = random.Random(seed)
    return rng.sample(eligible, min(k, len(eligible)))


# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------

SYSTEM_ZERO_SHOT = (
    "You are a structured data extraction assistant. "
    "Extract information from the user's text exactly according to the provided JSON schema. "
    "Return ONLY a valid JSON object — no explanation, no markdown fences, no extra text. "
    "Set any field to null if the information is not explicitly stated in the text."
)

SYSTEM_CONSTRAINED = (
    "You are a JSON extraction engine. "
    "Your ONLY output must be a single valid JSON object conforming exactly to the schema provided. "
    "Do NOT output markdown, prose, or any text other than the JSON object itself. "
    "Every key in the schema MUST appear in your output. "
    "Set missing values to null. Never add keys not in the schema."
)

SYSTEM_FEW_SHOT = SYSTEM_ZERO_SHOT  # same system prompt; examples go in user turn


def _schema_str(schema: Any) -> str:
    return json.dumps(schema, indent=2)


def _build_zero_shot_messages(example: dict) -> list[dict]:
    user_content = (
        f"Schema:\n{_schema_str(example['schema'])}\n\n"
        f"Text:\n{example['input']}"
    )
    return [
        {"role": "system", "content": SYSTEM_ZERO_SHOT},
        {"role": "user", "content": user_content},
    ]


def _build_constrained_messages(example: dict) -> list[dict]:
    user_content = (
        f"Schema:\n{_schema_str(example['schema'])}\n\n"
        f"Text:\n{example['input']}"
    )
    return [
        {"role": "system", "content": SYSTEM_CONSTRAINED},
        {"role": "user", "content": user_content},
    ]


def _format_few_shot_example(ex: dict) -> str:
    return (
        f"Schema:\n{_schema_str(ex['schema'])}\n\n"
        f"Text:\n{ex['input']}\n\n"
        f"Output:\n{json.dumps(ex['output'], ensure_ascii=False)}"
    )


def _build_few_shot_messages(example: dict, shots: list[dict]) -> list[dict]:
    shot_block = "\n\n---\n\n".join(_format_few_shot_example(s) for s in shots)
    user_content = (
        f"Here are {len(shots)} example(s) of correct extraction:\n\n"
        f"{shot_block}\n\n"
        f"---\n\n"
        f"Now extract from the following:\n\n"
        f"Schema:\n{_schema_str(example['schema'])}\n\n"
        f"Text:\n{example['input']}"
    )
    return [
        {"role": "system", "content": SYSTEM_FEW_SHOT},
        {"role": "user", "content": user_content},
    ]


# ---------------------------------------------------------------------------
# Ollama client
# ---------------------------------------------------------------------------

def _ollama_chat(
    client: Any,
    messages: list[dict],
    model: str,
    temperature: float,
    top_p: float,
    num_ctx: int,
    num_predict: int,
    response_format: str | None = None,
) -> tuple[str, float]:
    """
    Call Ollama /api/chat and return (response_text, latency_seconds).
    Uses a shared `ollama.Client` instance with timeout configured.
    """
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "options": {
            "temperature": temperature,
            "top_p": top_p,
            "num_ctx": num_ctx,
            "num_predict": num_predict,
        },
    }
    if response_format:
        kwargs["format"] = response_format

    t0 = time.perf_counter()
    response = client.chat(**kwargs)
    latency = time.perf_counter() - t0
    text = response["message"]["content"]
    return text, latency


# ---------------------------------------------------------------------------
# Per-example scoring
# ---------------------------------------------------------------------------

def _score_example(
    predicted_text: str,
    latency_s: float,
    example: dict,
) -> dict[str, Any]:
    """Score one example and return a flat result dict."""
    schema = example["schema"]
    expected = example["output"]

    # 1. JSON validity
    valid, predicted_obj = is_json_valid(predicted_text)

    # 2. Schema compliance (only if JSON is valid)
    compliant, compliance_err = (
        is_schema_compliant(predicted_obj, schema) if valid else (False, "invalid JSON")
    )

    # 3. Exact match (only if schema-compliant)
    em = exact_match(predicted_obj, expected) if valid else False

    # 4. Field metrics (even if not schema-compliant — partial credit)
    fm = field_metrics(predicted_obj if valid else None, expected)

    # 5. Hallucination
    hall = hallucination_details(
        predicted_obj if valid else None, schema, expected
    )

    return {
        "id": example.get("id", ""),
        "domain": example.get("metadata", {}).get("domain", ""),
        "schema_id": example.get("metadata", {}).get("schema_id", ""),
        "split_role": example.get("metadata", {}).get("split_role", ""),
        "json_valid": valid,
        "schema_compliant": compliant,
        "compliance_error": compliance_err,
        "exact_match": em,
        "field_precision": fm["precision"],
        "field_recall": fm["recall"],
        "field_f1": fm["f1"],
        "field_tp": fm["tp"],
        "field_fp": fm["fp"],
        "field_fn": fm["fn"],
        "hallucinated": hall["hallucinated"],
        "extra_keys": hall["extra_keys"],
        "value_conflicts": hall["value_conflicts"],
        "latency_s": latency_s,
        "predicted_text": predicted_text,
        "predicted_obj": predicted_obj,
        "expected_obj": expected,
    }


def _score_teacher_example(example: dict) -> dict[str, Any]:
    """
    Baseline 3 (teacher/oracle): the teacher label IS the prediction.
    No model call needed — score the existing output field.
    """
    teacher_text = json.dumps(example["output"], ensure_ascii=False)
    return _score_example(teacher_text, 0.0, example)


# ---------------------------------------------------------------------------
# Dataset runner
# ---------------------------------------------------------------------------

def run_dataset(
    examples: list[dict],
    mode: str,
    cfg: dict,
    ollama_model: str,
    few_shot_pool: list[dict] | None = None,
) -> list[dict[str, Any]]:
    """
    Run inference + scoring for all examples under the given *mode*.

    mode: "zero-shot" | "few-shot" | "constrained" | "teacher"
    """
    gen_cfg = cfg.get("generation", {})
    oll_cfg = cfg.get("ollama", {})
    bench_cfg = cfg.get("benchmark", {})

    base_url = oll_cfg.get("base_url", "http://localhost:11434")
    temperature = float(gen_cfg.get("temperature", 0.0))
    top_p = float(gen_cfg.get("top_p", 1.0))
    num_ctx = int(gen_cfg.get("num_ctx", 2048))
    num_predict = int(gen_cfg.get("num_predict", 512))
    timeout = int(oll_cfg.get("request_timeout_s", 120))
    few_shot_k = int(bench_cfg.get("few_shot_k", 3))
    seed = int(bench_cfg.get("seed", 42))

    client = None
    if mode != "teacher":
        import ollama as _ollama  # noqa: PLC0415
        client = _ollama.Client(host=base_url, timeout=timeout)

    results: list[dict] = []

    for idx, ex in enumerate(examples):
        log.info(
            f"[{mode}] {idx + 1}/{len(examples)} "
            f"id={ex.get('id', '')[:8]}... "
            f"domain={ex.get('metadata', {}).get('domain', '')}"
        )

        try:
            if mode == "teacher":
                result = _score_teacher_example(ex)

            elif mode == "zero-shot":
                msgs = _build_zero_shot_messages(ex)
                text, latency = _ollama_chat(
                    client, msgs, ollama_model,
                    temperature, top_p, num_ctx, num_predict,
                )
                result = _score_example(text, latency, ex)

            elif mode == "constrained":
                msgs = _build_constrained_messages(ex)
                text, latency = _ollama_chat(
                    client, msgs, ollama_model,
                    temperature, top_p, num_ctx, num_predict,
                    response_format="json",
                )
                result = _score_example(text, latency, ex)

            elif mode == "few-shot":
                if not few_shot_pool:
                    raise ValueError("few-shot mode requires --few-shot-pool")
                shots = sample_few_shot_examples(
                    few_shot_pool, few_shot_k, ex.get("id", ""), seed
                )
                msgs = _build_few_shot_messages(ex, shots)
                text, latency = _ollama_chat(
                    client, msgs, ollama_model,
                    temperature, top_p, num_ctx, num_predict,
                )
                result = _score_example(text, latency, ex)

            else:
                raise ValueError(f"Unknown mode: {mode!r}")

        except Exception as exc:  # noqa: BLE001
            log.error(f"Error on example {ex.get('id', '??')}: {exc}")
            result = {
                "id": ex.get("id", ""),
                "domain": ex.get("metadata", {}).get("domain", ""),
                "schema_id": ex.get("metadata", {}).get("schema_id", ""),
                "error": str(exc),
                "json_valid": False,
                "schema_compliant": False,
                "exact_match": False,
                "field_precision": 0.0,
                "field_recall": 0.0,
                "field_f1": 0.0,
                "hallucinated": False,
                "latency_s": 0.0,
            }

        results.append(result)

    return results


# ---------------------------------------------------------------------------
# Report helpers
# ---------------------------------------------------------------------------

def _print_summary(summary: dict, dataset_name: str, mode: str) -> None:
    n = summary.get("n", 0)
    log.info(f"\n{'═' * 68}")
    log.info(f"  RESULTS  dataset={dataset_name}  mode={mode}  n={n}")
    log.info(f"{'═' * 68}")
    log.info(f"  JSON validity        : {summary['json_validity_rate']:.2%}")
    log.info(f"  Schema compliance    : {summary['schema_compliance_rate']:.2%}")
    log.info(f"  Exact match          : {summary['exact_match_rate']:.2%}")
    log.info(f"  Field precision      : {summary['field_precision_mean']:.4f}")
    log.info(f"  Field recall         : {summary['field_recall_mean']:.4f}")
    log.info(f"  Field F1             : {summary['field_f1_mean']:.4f}")
    log.info(f"  Hallucination rate   : {summary['hallucination_rate']:.2%}")
    log.info(f"  Latency mean (s)     : {summary['latency_mean_s']:.3f}")
    log.info(f"  Latency p50 (s)      : {summary['latency_p50_s']:.3f}")
    log.info(f"  Latency p95 (s)      : {summary['latency_p95_s']:.3f}")
    log.info(f"  Total time (s)       : {summary['latency_total_s']:.1f}")
    log.info(f"{'═' * 68}\n")


def _save_results(
    results: list[dict],
    summary: dict,
    out_dir: Path,
    dataset_name: str,
    mode: str,
    model_tag: str,
) -> None:
    """Write per-example JSONL + summary JSON to results/."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{model_tag}__{mode}__{dataset_name}"

    # Per-example JSONL (drop raw text to keep file size manageable)
    per_example_path = out_dir / f"{stem}__per_example.jsonl"
    with open(per_example_path, "w", encoding="utf-8") as fh:
        for r in results:
            # Serialisable subset only
            row = {k: v for k, v in r.items() if k not in {"predicted_obj", "expected_obj"}}
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Summary JSON
    summary_path = out_dir / f"{stem}__summary.json"
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(
            {"model": model_tag, "mode": mode, "dataset": dataset_name, **summary},
            fh, indent=2, ensure_ascii=False
        )

    log.info(f"  Saved per-example → {per_example_path}")
    log.info(f"  Saved summary     → {summary_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

DATASET_CHOICES = ["seen", "unseen-schema", "unseen-domain", "all"]
MODE_CHOICES = ["zero-shot", "few-shot", "constrained", "teacher", "all"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Step 9 — Evaluate the base model and establish baselines.\n\n"
            "Baselines:\n"
            "  zero-shot   : instruction + schema + input (no examples)\n"
            "  few-shot    : prepend k correct extractions in the prompt\n"
            "  constrained : strict JSON-only system prompt\n"
            "  teacher     : oracle score of the teacher-generated labels\n"
            "  all         : run all four"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--mode", choices=MODE_CHOICES, default="zero-shot",
        help="Baseline mode to run. (default: zero-shot)",
    )
    parser.add_argument(
        "--datasets", nargs="+", choices=DATASET_CHOICES, default=["seen"],
        help="Dataset split(s) to evaluate on. (default: seen)",
    )
    parser.add_argument(
        "--max-examples", type=int, default=None,
        help="Limit examples per dataset (for quick smoke-tests).",
    )
    parser.add_argument(
        "--ollama-model", type=str, default=None,
        help="Ollama model tag to use. Overrides evaluation.yaml.",
    )
    parser.add_argument(
        "--few-shot-k", type=int, default=None,
        help="Number of few-shot examples. Overrides evaluation.yaml.",
    )
    parser.add_argument(
        "--out-dir", type=Path, default=None,
        help="Results output directory. Overrides evaluation.yaml.",
    )
    parser.add_argument(
        "--config", type=Path, default=ROOT_DIR / "configs" / "evaluation.yaml",
        help="Path to evaluation.yaml config.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # ── Config ───────────────────────────────────────────────────────────────
    with open(args.config, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    bench_cfg = cfg.get("benchmark", {})
    oll_cfg = cfg.get("ollama", {})

    ollama_model: str = args.ollama_model or oll_cfg.get("model", "qwen2.5:1.5b-instruct")
    model_tag = ollama_model.replace(":", "_").replace("/", "_")
    out_dir = args.out_dir or ROOT_DIR / bench_cfg.get("results_dir", "results")
    max_examples: int | None = args.max_examples

    if args.few_shot_k is not None:
        bench_cfg["few_shot_k"] = args.few_shot_k

    # ── Dataset map ──────────────────────────────────────────────────────────
    ds_map = {
        "seen":           ROOT_DIR / bench_cfg.get("test_datasets", {}).get("seen", "data/test.jsonl"),
        "unseen-schema":  ROOT_DIR / bench_cfg.get("test_datasets", {}).get("unseen_schema", "data/test_unseen_schema.jsonl"),
        "unseen-domain":  ROOT_DIR / bench_cfg.get("test_datasets", {}).get("unseen_domain", "data/test_unseen_domain.jsonl"),
    }

    datasets_to_run = (
        list(ds_map.keys()) if "all" in args.datasets else args.datasets
    )
    modes_to_run = (
        ["zero-shot", "few-shot", "constrained", "teacher"]
        if args.mode == "all"
        else [args.mode]
    )

    # ── Few-shot pool (loaded once) ───────────────────────────────────────────
    few_shot_pool: list[dict] | None = None
    if any(m == "few-shot" for m in modes_to_run):
        pool_path = ROOT_DIR / bench_cfg.get("few_shot_pool", "data/train.jsonl")
        if pool_path.exists():
            few_shot_pool = load_jsonl(pool_path)
            log.info(f"Loaded {len(few_shot_pool)} examples for few-shot pool.")
        else:
            log.warning(f"Few-shot pool not found: {pool_path}")

    # ── Check Ollama is reachable (skip for teacher mode) ────────────────────
    needs_ollama = any(m != "teacher" for m in modes_to_run)
    if needs_ollama:
        try:
            import ollama as _ollama
            client = _ollama.Client(host=oll_cfg.get("base_url", "http://localhost:11434"))
            models_response = client.list()
            available = [m["model"] for m in models_response.get("models", [])]
            log.info(f"Ollama available models: {available}")
            if ollama_model not in available:
                log.warning(
                    f"Model '{ollama_model}' not found in Ollama. "
                    f"Pull it with: ollama pull {ollama_model}"
                )
        except Exception as exc:
            log.error(
                f"Cannot connect to Ollama at "
                f"{oll_cfg.get('base_url', 'http://localhost:11434')}: {exc}\n"
                f"Start Ollama with: ollama serve\n"
                f"Then pull the model: ollama pull {ollama_model}"
            )
            if not any(m == "teacher" for m in modes_to_run):
                sys.exit(1)

    # ── Main loop ─────────────────────────────────────────────────────────────
    all_summaries: list[dict] = []

    for mode in modes_to_run:
        for ds_name in datasets_to_run:
            ds_path = ds_map[ds_name]
            if not ds_path.exists():
                log.warning(f"Dataset not found, skipping: {ds_path}")
                continue

            examples = load_jsonl(ds_path)
            if max_examples is not None:
                examples = examples[:max_examples]

            log.info(
                f"\n── Running mode={mode!r} dataset={ds_name!r} "
                f"n={len(examples)} model={ollama_model} ──"
            )

            results = run_dataset(
                examples, mode, cfg, ollama_model, few_shot_pool
            )
            summary = aggregate_results(results)

            _print_summary(summary, ds_name, mode)
            _save_results(results, summary, out_dir, ds_name, mode, model_tag)

            all_summaries.append({
                "mode": mode,
                "dataset": ds_name,
                **summary,
            })

    # ── Combined summary table ────────────────────────────────────────────────
    if len(all_summaries) > 1:
        log.info(f"\n{'═' * 68}")
        log.info("  COMBINED RESULTS TABLE")
        log.info(f"{'─' * 68}")
        header = f"  {'mode':<12} {'dataset':<18} {'JSON%':>6} {'Schema%':>8} {'EM%':>6} {'F1':>6} {'Hall%':>7} {'ms':>7}"
        log.info(header)
        log.info(f"{'─' * 68}")
        for s in all_summaries:
            log.info(
                f"  {s['mode']:<12} {s['dataset']:<18} "
                f"{s['json_validity_rate']:>6.1%} "
                f"{s['schema_compliance_rate']:>8.1%} "
                f"{s['exact_match_rate']:>6.1%} "
                f"{s['field_f1_mean']:>6.4f} "
                f"{s['hallucination_rate']:>7.1%} "
                f"{s['latency_mean_s'] * 1000:>7.0f}"
            )
        log.info(f"{'═' * 68}\n")

    # ── Save combined summary ─────────────────────────────────────────────────
    combined_path = out_dir / f"{model_tag}__baseline_summary.json"
    with open(combined_path, "w", encoding="utf-8") as fh:
        json.dump(all_summaries, fh, indent=2, ensure_ascii=False)
    log.info(f"Combined summary → {combined_path}")


if __name__ == "__main__":
    main()
