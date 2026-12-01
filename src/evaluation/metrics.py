"""
src/evaluation/metrics.py
Step 9 — Pure metric computation (no model I/O).

All functions are stateless and work on plain Python objects.
They are imported by benchmark.py and error_analysis.py.

Metrics implemented
───────────────────
json_valid          bool   — predicted string is parseable JSON
schema_compliant    bool   — predicted JSON conforms to the declared schema DSL
exact_match         bool   — predicted output == expected output (deep equality)
field_precision     float  — TP / (TP + FP)   at the leaf-field level
field_recall        float  — TP / (TP + FN)   at the leaf-field level
field_f1            float  — harmonic mean of precision and recall
hallucinated        bool   — predicted output contains extra keys not in schema
latency_s           float  — wall-clock inference time (measured externally)
"""
from __future__ import annotations

import json
import re
from typing import Any

# ---------------------------------------------------------------------------
# 1. JSON validity
# ---------------------------------------------------------------------------

_JSON_FENCE_RE = re.compile(
    r"```(?:json)?\s*([\s\S]*?)```",
    re.IGNORECASE,
)


def extract_json_from_text(text: str) -> str:
    """Strip markdown fences and surrounding prose; return the innermost JSON."""
    # Try fenced block first
    match = _JSON_FENCE_RE.search(text)
    if match:
        return match.group(1).strip()
    # Heuristic: find the first '{' or '[' and the matching closing bracket
    for start_char, end_char in [('{', '}'), ('[', ']')]:
        start = text.find(start_char)
        if start == -1:
            continue
        # Walk backwards from the end to find the matching close
        end = text.rfind(end_char)
        if end != -1 and end >= start:
            return text[start:end + 1].strip()
    return text.strip()


def is_json_valid(predicted_text: str) -> tuple[bool, Any]:
    """
    Try to parse *predicted_text* as JSON.

    Returns:
        (True, parsed_object)  on success
        (False, None)          on failure
    """
    cleaned = extract_json_from_text(predicted_text)
    try:
        return True, json.loads(cleaned)
    except (json.JSONDecodeError, ValueError):
        return False, None


# ---------------------------------------------------------------------------
# 2. Schema compliance  (reuses the DSL checker from validate_data)
# ---------------------------------------------------------------------------

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _schema_compliant_recursive(
    output: Any,
    schema: Any,
    path: str = "root",
) -> str | None:
    """Return None if compliant, else a human-readable error string."""
    if isinstance(schema, dict):
        if not isinstance(output, dict):
            return f"{path}: expected object, got {type(output).__name__}"
        for key, child_schema in schema.items():
            if key not in output:
                return f"{path}: missing key '{key}'"
            err = _schema_compliant_recursive(
                output[key], child_schema, f"{path}.{key}"
            )
            if err:
                return err
        extra = set(output.keys()) - set(schema.keys())
        if extra:
            return f"{path}: unexpected keys {extra}"
        return None

    if isinstance(schema, list):
        if not isinstance(output, list):
            return f"{path}: expected array, got {type(output).__name__}"
        if not schema:
            return None
        for i, item in enumerate(output):
            err = _schema_compliant_recursive(
                item, schema[0], f"{path}[{i}]"
            )
            if err:
                return err
        return None

    # Primitive — None / null always valid (missing information policy)
    if output is None:
        return None

    _TYPE_MAP: dict[str, Any] = {
        "string": str,
        "integer": int,
        "number": (int, float),
        "boolean": bool,
        "date": str,
    }
    expected = _TYPE_MAP.get(str(schema))
    if expected is None:
        return None  # unknown primitive — skip
    if not isinstance(output, expected):
        return f"{path}: expected {schema}, got {type(output).__name__}"
    if schema == "integer" and isinstance(output, bool):
        return f"{path}: bool is not a valid integer"
    if schema == "date" and isinstance(output, str) and not _DATE_RE.match(output):
        return f"{path}: date must be YYYY-MM-DD, got {output!r}"
    return None


def is_schema_compliant(predicted_obj: Any, schema: Any) -> tuple[bool, str]:
    """
    Returns:
        (True, "")                 — compliant
        (False, error_message)     — non-compliant
    """
    err = _schema_compliant_recursive(predicted_obj, schema)
    if err:
        return False, err
    return True, ""


# ---------------------------------------------------------------------------
# 3. Exact match
# ---------------------------------------------------------------------------

def _normalise_value(v: Any, case_insensitive: bool = False) -> Any:
    if isinstance(v, str) and case_insensitive:
        return v.strip().lower()
    return v


def exact_match(
    predicted: Any,
    expected: Any,
    case_insensitive: bool = False,
) -> bool:
    """Deep equality check between predicted and expected output objects."""
    if type(predicted) != type(expected):
        # Allow int/float comparison for numbers
        if isinstance(predicted, (int, float)) and isinstance(expected, (int, float)):
            return float(predicted) == float(expected)
        return False
    if isinstance(expected, dict):
        if set(predicted.keys()) != set(expected.keys()):
            return False
        return all(
            exact_match(predicted[k], expected[k], case_insensitive)
            for k in expected
        )
    if isinstance(expected, list):
        if len(predicted) != len(expected):
            return False
        return all(
            exact_match(p, e, case_insensitive)
            for p, e in zip(predicted, expected)
        )
    p = _normalise_value(predicted, case_insensitive)
    e = _normalise_value(expected, case_insensitive)
    return p == e


# ---------------------------------------------------------------------------
# 4. Field-level precision / recall / F1
# ---------------------------------------------------------------------------

def _extract_leaf_pairs(
    obj: Any,
    path: str = "",
) -> dict[str, Any]:
    """
    Flatten a nested JSON object into a dict of dot-path → leaf_value.
    Arrays are indexed numerically: items[0].field
    """
    leaves: dict[str, Any] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            child_path = f"{path}.{k}" if path else k
            leaves.update(_extract_leaf_pairs(v, child_path))
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            child_path = f"{path}[{i}]"
            leaves.update(_extract_leaf_pairs(item, child_path))
    else:
        leaves[path] = obj
    return leaves


def _values_equal(a: Any, b: Any) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(a) == float(b)
    return a == b


def field_metrics(
    predicted: Any,
    expected: Any,
) -> dict[str, float]:
    """
    Compute precision, recall and F1 at the leaf-field level.

    A predicted field is:
      - True Positive  (TP): path exists in both and values match
      - False Positive (FP): path exists in predicted but not expected,
                              OR path exists in both but values differ
      - False Negative (FN): path exists in expected but not in predicted,
                              OR path exists in both but values differ

    Null fields in the *expected* output that are also null in *predicted*
    count as TP (correct abstention).  Null fields in expected that are
    non-null in predicted count as FP (hallucination).
    """
    if predicted is None:
        pred_leaves: dict[str, Any] = {}
    else:
        pred_leaves = _extract_leaf_pairs(predicted)

    if expected is None:
        exp_leaves: dict[str, Any] = {}
    else:
        exp_leaves = _extract_leaf_pairs(expected)

    all_paths = set(pred_leaves) | set(exp_leaves)

    tp = fp = fn = 0
    for path in all_paths:
        in_pred = path in pred_leaves
        in_exp = path in exp_leaves
        if in_pred and in_exp:
            if _values_equal(pred_leaves[path], exp_leaves[path]):
                tp += 1
            else:
                fp += 1
                fn += 1
        elif in_pred and not in_exp:
            fp += 1
        else:  # in_exp and not in_pred
            fn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


# ---------------------------------------------------------------------------
# 5. Hallucination detection
# ---------------------------------------------------------------------------

def _collect_extra_keys(
    predicted: Any,
    schema: Any,
    path: str = "root",
) -> list[str]:
    """Return list of paths present in predicted but absent from schema."""
    extras: list[str] = []
    if isinstance(schema, dict) and isinstance(predicted, dict):
        for key in predicted:
            if key not in schema:
                extras.append(f"{path}.{key}")
            else:
                extras.extend(
                    _collect_extra_keys(
                        predicted[key], schema[key], f"{path}.{key}"
                    )
                )
    elif isinstance(schema, list) and isinstance(predicted, list):
        item_schema = schema[0] if schema else {}
        for i, item in enumerate(predicted):
            extras.extend(
                _collect_extra_keys(item, item_schema, f"{path}[{i}]")
            )
    return extras


def hallucination_details(
    predicted: Any,
    schema: Any,
    expected: Any,
) -> dict[str, Any]:
    """
    Returns:
        hallucinated     bool   — any unsupported key or non-null value where
                                  expected is null
        extra_keys       list   — schema-level extra keys
        value_conflicts  list   — paths where expected=null but predicted≠null
    """
    extra_keys: list[str] = []
    value_conflicts: list[str] = []

    if predicted is not None and schema is not None:
        extra_keys = _collect_extra_keys(predicted, schema)

    # Check for non-null values where expected is null
    if predicted is not None and expected is not None:
        pred_leaves = _extract_leaf_pairs(predicted)
        exp_leaves = _extract_leaf_pairs(expected)
        for path, exp_val in exp_leaves.items():
            if exp_val is None and path in pred_leaves and pred_leaves[path] is not None:
                value_conflicts.append(path)

    return {
        "hallucinated": bool(extra_keys or value_conflicts),
        "extra_keys": extra_keys,
        "value_conflicts": value_conflicts,
    }


# ---------------------------------------------------------------------------
# 6. Aggregate over a list of per-example result dicts
# ---------------------------------------------------------------------------

def aggregate_results(results: list[dict]) -> dict[str, Any]:
    """
    Aggregate per-example metric dicts into summary statistics.

    Each dict in *results* must have:
        json_valid        bool
        schema_compliant  bool
        exact_match       bool
        field_precision   float
        field_recall      float
        field_f1          float
        hallucinated      bool
        latency_s         float
    """
    n = len(results)
    if n == 0:
        return {}

    def _mean(key: str) -> float:
        vals = [r[key] for r in results if key in r]
        return sum(vals) / len(vals) if vals else 0.0

    def _rate(key: str) -> float:
        vals = [r[key] for r in results if key in r]
        return sum(1 for v in vals if v) / len(vals) if vals else 0.0

    latencies = [r["latency_s"] for r in results if "latency_s" in r]

    return {
        "n": n,
        "json_validity_rate":      _rate("json_valid"),
        "schema_compliance_rate":  _rate("schema_compliant"),
        "exact_match_rate":        _rate("exact_match"),
        "field_precision_mean":    _mean("field_precision"),
        "field_recall_mean":       _mean("field_recall"),
        "field_f1_mean":           _mean("field_f1"),
        "hallucination_rate":      _rate("hallucinated"),
        "latency_mean_s":          sum(latencies) / len(latencies) if latencies else 0.0,
        "latency_p50_s":           _percentile(latencies, 50),
        "latency_p95_s":           _percentile(latencies, 95),
        "latency_total_s":         sum(latencies),
    }


def _percentile(data: list[float], pct: int) -> float:
    if not data:
        return 0.0
    sorted_data = sorted(data)
    idx = max(0, int(len(sorted_data) * pct / 100) - 1)
    return sorted_data[idx]
