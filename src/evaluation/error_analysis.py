"""
src/evaluation/error_analysis.py
Step 16 — Automated & inspectable error analysis of benchmark predictions.

Categorizes every failed example (exact_match == False) into the 7 failure
categories defined in the project plan:
  1. invalid_json              — output is not parseable JSON
  2. schema_mismatch           — valid JSON that violates the declared schema
  3. hallucinated_information  — extra keys or non-null values for absent info
  4. incorrect_data_types      — leaf value type differs from expected (e.g. str vs int)
  5. nested_structure_error    — error inside a nested dict or array of objects
  6. missing_information       — expected non-null value omitted / set to null
  7. incorrect_information     — wrong value extracted (same type, non-null)

Outputs:
  results/error_analysis_summary.json  — machine-readable counts + 50 samples
  results/error_analysis_report.md     — human-readable report + examples

Usage:
  python src/evaluation/error_analysis.py
  python src/evaluation/error_analysis.py --model qwen2.5-1.5b-structured --mode zero-shot
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

from src.evaluation.metrics import is_json_valid

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SPLITS = {
    "seen": "data/test.jsonl",
    "unseen-schema": "data/test_unseen_schema.jsonl",
    "unseen-domain": "data/test_unseen_domain.jsonl",
}

CATEGORIES = [
    "invalid_json",
    "schema_mismatch",
    "nested_structure_error",
    "hallucinated_information",
    "incorrect_data_types",
    "missing_information",
    "incorrect_information",
]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _inspect_leaf_diffs(
    expected: Any,
    predicted: Any,
    path: str = "root",
) -> dict[str, list[str]]:
    """Walk expected vs predicted structures to find type, missing, wrong, and nested errors."""
    diffs: dict[str, list[str]] = {
        "type_errors": [],
        "missing": [],
        "wrong_values": [],
        "nested_errors": [],
    }
    is_nested = path.count(".") >= 2 or "[" in path

    if isinstance(expected, dict) and isinstance(predicted, dict):
        for k, exp_v in expected.items():
            sub_path = f"{path}.{k}"
            if k not in predicted:
                diffs["missing"].append(sub_path)
                if is_nested:
                    diffs["nested_errors"].append(sub_path)
            else:
                sub = _inspect_leaf_diffs(exp_v, predicted[k], sub_path)
                for key in diffs:
                    diffs[key].extend(sub[key])
        return diffs

    if isinstance(expected, list) and isinstance(predicted, list):
        if len(expected) != len(predicted):
            diffs["nested_errors"].append(f"{path} (len {len(predicted)} != {len(expected)})")
            if len(predicted) < len(expected):
                diffs["missing"].append(path)
        for idx, (exp_item, pred_item) in enumerate(zip(expected, predicted)):
            sub = _inspect_leaf_diffs(exp_item, pred_item, f"{path}[{idx}]")
            for key in diffs:
                diffs[key].extend(sub[key])
        return diffs

    # Structural container mismatch (e.g. dict vs list/scalar)
    if isinstance(expected, (dict, list)) or isinstance(predicted, (dict, list)):
        if expected is not None and predicted is not None:
            diffs["nested_errors"].append(f"{path}: {type(predicted).__name__} vs {type(expected).__name__}")
            diffs["type_errors"].append(path)
        elif expected is not None and predicted is None:
            diffs["missing"].append(path)
        return diffs

    # Both are scalars (or None)
    if expected == predicted:
        return diffs

    if expected is not None and predicted is None:
        diffs["missing"].append(path)
    elif expected is None and predicted is not None:
        # Handled by hallucinated / value_conflicts, also record if needed
        pass
    elif type(expected) is not type(predicted):
        # Allow int/float numeric equivalence when values are equal
        if isinstance(expected, (int, float)) and isinstance(predicted, (int, float)) and not isinstance(expected, bool) and not isinstance(predicted, bool):
            if expected != predicted:
                diffs["wrong_values"].append(f"{path}: {predicted!r} != {expected!r}")
        else:
            diffs["type_errors"].append(f"{path}: {type(predicted).__name__} != {type(expected).__name__}")
    else:
        diffs["wrong_values"].append(f"{path}: {predicted!r} != {expected!r}")

    if is_nested and (expected != predicted):
        diffs["nested_errors"].append(path)

    return diffs


def categorize_failure(
    pred_row: dict[str, Any],
    gold_row: dict[str, Any],
) -> tuple[str, list[str], dict[str, Any]]:
    """Return (primary_category, all_categories, detail_dict) for one failed example."""
    tags: list[str] = []
    valid, parsed = is_json_valid(pred_row["predicted_text"])

    if not valid:
        tags.append("invalid_json")
        return "invalid_json", tags, {"error": "unparseable JSON"}

    comp_err = pred_row.get("compliance_error", "")
    if not pred_row.get("schema_compliant", True):
        tags.append("schema_mismatch")
        # Nested path error (e.g. root.loan_terms: missing key ...)
        if comp_err.startswith("root.") and ("[" in comp_err or comp_err.split(":")[0].count(".") >= 1):
            # root.foo: ... has 1 dot (top-level object), root.foo.bar or [idx] is nested
            prefix = comp_err.split(":")[0]
            if prefix.count(".") >= 2 or "[" in prefix or "expected array" in comp_err or "expected object" in comp_err:
                tags.append("nested_structure_error")

    if pred_row.get("hallucinated", False) or pred_row.get("extra_keys") or pred_row.get("value_conflicts"):
        tags.append("hallucinated_information")

    diffs = _inspect_leaf_diffs(gold_row["output"], parsed)
    if diffs["type_errors"]:
        tags.append("incorrect_data_types")
    if diffs["nested_errors"] and "nested_structure_error" not in tags:
        tags.append("nested_structure_error")
    if diffs["missing"] or pred_row.get("field_fn", 0) > 0:
        tags.append("missing_information")
    if diffs["wrong_values"]:
        tags.append("incorrect_information")

    if not tags:
        tags.append("incorrect_information")

    # Pick most specific primary category by priority order
    priority = [
        "invalid_json",
        "schema_mismatch",
        "hallucinated_information",
        "incorrect_data_types",
        "nested_structure_error",
        "missing_information",
        "incorrect_information",
    ]
    primary = next((c for c in priority if c in tags), tags[0])
    return primary, tags, diffs


def analyze(
    model_tag: str,
    mode: str,
    results_dir: Path,
    sample_count: int = 45,
    seed: int = 42,
) -> dict[str, Any]:
    """Run error analysis across all 3 splits for a given model & mode."""
    split_summaries: dict[str, Any] = {}
    all_failures: list[dict[str, Any]] = []
    overall_primary = Counter()
    overall_tags = Counter()
    total_examples = 0
    total_failures = 0

    for split_name, data_rel in SPLITS.items():
        per_ex_path = results_dir / f"{model_tag}__{mode}__{split_name}__per_example.jsonl"
        if not per_ex_path.exists():
            print(f"[WARN] Missing results file: {per_ex_path}")
            continue

        gold_rows = {r["id"]: r for r in load_jsonl(ROOT_DIR / data_rel)}
        pred_rows = load_jsonl(per_ex_path)

        primary_counts = Counter()
        tag_counts = Counter()
        domain_failures = Counter()
        schema_failures = Counter()
        schema_totals = Counter()
        split_failures: list[dict[str, Any]] = []

        for prow in pred_rows:
            schema_totals[prow["schema_id"]] += 1
            if prow["exact_match"]:
                continue

            grow = gold_rows[prow["id"]]
            primary, tags, diffs = categorize_failure(prow, grow)

            primary_counts[primary] += 1
            overall_primary[primary] += 1
            for t in tags:
                tag_counts[t] += 1
                overall_tags[t] += 1

            domain_failures[prow["domain"]] += 1
            schema_failures[prow["schema_id"]] += 1

            split_failures.append({
                "split": split_name,
                "id": prow["id"],
                "domain": prow["domain"],
                "schema_id": prow["schema_id"],
                "primary_category": primary,
                "all_categories": tags,
                "compliance_error": prow.get("compliance_error", ""),
                "extra_keys": prow.get("extra_keys", []),
                "value_conflicts": prow.get("value_conflicts", []),
                "diffs": diffs,
                "input": grow["input"],
                "schema": grow["schema"],
                "expected": grow["output"],
                "predicted_text": prow["predicted_text"],
            })

        n = len(pred_rows)
        n_fail = len(split_failures)
        total_examples += n
        total_failures += n_fail
        all_failures.extend(split_failures)

        worst_schemas = [
            {
                "schema_id": sid,
                "failures": cnt,
                "total": schema_totals[sid],
                "fail_rate_pct": round(100 * cnt / schema_totals[sid], 1),
            }
            for sid, cnt in schema_failures.most_common(10)
        ]

        split_summaries[split_name] = {
            "total": n,
            "failures": n_fail,
            "exact_match_pct": round(100 * (n - n_fail) / n, 2) if n else 0.0,
            "primary_category_counts": dict(primary_counts.most_common()),
            "all_category_counts": dict(tag_counts.most_common()),
            "failures_by_domain": dict(domain_failures.most_common()),
            "worst_schemas": worst_schemas,
        }

    # Stratified sample of failures across splits/categories for manual inspection
    rng = random.Random(seed)
    sampled: list[dict[str, Any]] = []
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for f in all_failures:
        by_cat[f["primary_category"]].append(f)

    per_cat = max(1, sample_count // max(1, len(by_cat)))
    for cat, items in by_cat.items():
        rng.shuffle(items)
        sampled.extend(items[:per_cat])
    if len(sampled) < sample_count:
        remaining = [f for f in all_failures if f not in sampled]
        rng.shuffle(remaining)
        sampled.extend(remaining[: sample_count - len(sampled)])
    sampled = sampled[:sample_count]

    return {
        "model": model_tag,
        "mode": mode,
        "total_examples": total_examples,
        "total_failures": total_failures,
        "overall_exact_match_pct": round(100 * (total_examples - total_failures) / total_examples, 2) if total_examples else 0.0,
        "overall_primary_counts": dict(overall_primary.most_common()),
        "overall_all_tag_counts": dict(overall_tags.most_common()),
        "splits": split_summaries,
        "inspected_samples": sampled,
    }


def write_markdown_report(summary: dict[str, Any], out_md: Path) -> None:
    lines: list[str] = [
        f"# Error Analysis Report — `{summary['model']}` (`{summary['mode']}`)",
        "",
        f"- **Total evaluated:** {summary['total_examples']} examples",
        f"- **Total failures (Exact Match = False):** {summary['total_failures']} ({100 - summary['overall_exact_match_pct']:.2f}%)",
        f"- **Overall Exact Match:** {summary['overall_exact_match_pct']:.2f}%",
        "",
        "## 1. Failure Categories (All Splits Combined)",
        "",
        "| Category | Primary Count | % of Failures | Total Occurrences (multi-label) |",
        "|---|---:|---:|---:|",
    ]
    total_fail = max(1, summary["total_failures"])
    for cat in CATEGORIES:
        p_cnt = summary["overall_primary_counts"].get(cat, 0)
        a_cnt = summary["overall_all_tag_counts"].get(cat, 0)
        lines.append(f"| `{cat}` | {p_cnt} | {100 * p_cnt / total_fail:.1f}% | {a_cnt} |")

    lines.append("")
    lines.append("## 2. Breakdown by Dataset Split")
    for split_name, s in summary["splits"].items():
        lines.extend([
            "",
            f"### `{split_name}` ({s['failures']}/{s['total']} failed | EM = {s['exact_match_pct']}%)",
            "",
            "**Primary failure causes:** " + ", ".join(f"`{k}`={v}" for k, v in s["primary_category_counts"].items()),
            "",
            "**Top failing schemas:**",
            "",
            "| Schema ID | Failures / Total | Failure Rate |",
            "|---|---:|---:|",
        ])
        for ws in s["worst_schemas"][:5]:
            lines.append(f"| `{ws['schema_id']}` | {ws['failures']} / {ws['total']} | {ws['fail_rate_pct']}% |")

    lines.extend([
        "",
        f"## 3. Sampled Failed Examples ({len(summary['inspected_samples'])} inspected)",
    ])
    for idx, ex in enumerate(summary["inspected_samples"][:30], 1):
        lines.extend([
            "",
            f"### Example {idx} — `{ex['split']}` | `{ex['schema_id']}` | `{ex['primary_category']}`",
            f"- **All tags:** {', '.join(ex['all_categories'])}",
            f"- **Compliance error:** `{ex['compliance_error'] or 'None'}`",
            f"- **Input:** {ex['input']}",
            f"- **Expected:** `{json.dumps(ex['expected'], ensure_ascii=False)}`",
            f"- **Predicted:** `{ex['predicted_text']}`",
        ])

    out_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 16 — Error analysis on evaluation results.")
    parser.add_argument("--model", default="qwen2.5-1.5b-structured", help="Model tag used in results filenames.")
    parser.add_argument("--mode", default="zero-shot", help="Benchmark mode to analyze.")
    parser.add_argument("--results-dir", type=Path, default=ROOT_DIR / "results")
    parser.add_argument("--samples", type=int, default=45, help="Number of failed examples to sample.")
    args = parser.parse_args()

    summary = analyze(args.model, args.mode, args.results_dir, sample_count=args.samples)

    out_json = args.results_dir / f"error_analysis__{args.model}__{args.mode}.json"
    out_md = args.results_dir / f"error_analysis__{args.model}__{args.mode}.md"

    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    write_markdown_report(summary, out_md)

    print(f"Analyzed {summary['total_examples']} examples -> {summary['total_failures']} failures (EM={summary['overall_exact_match_pct']}%)")
    print("\nPrimary failure breakdown:")
    for k, v in summary["overall_primary_counts"].items():
        pct = 100 * v / max(1, summary["total_failures"])
        print(f"  {k:<26} {v:>4} ({pct:5.1f}%)")
    print(f"\nSaved JSON   -> {out_json}")
    print(f"Saved Report -> {out_md}")


if __name__ == "__main__":
    main()
