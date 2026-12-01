import sys
sys.path.insert(0, 'src')

from evaluation.metrics import (
    is_json_valid, field_metrics, exact_match,
    is_schema_compliant, hallucination_details, aggregate_results
)

# Test 1: JSON validity
ok, obj = is_json_valid('{"name": "Rahul", "age": 25}')
assert ok and obj == {"name": "Rahul", "age": 25}, "json_valid fail"

# Test 2: JSON in markdown fence
ok2, obj2 = is_json_valid("```json\n{\"a\": 1}\n```")
assert ok2 and obj2 == {"a": 1}, "fence strip fail"

# Test 3: schema compliance — correct types
schema = {"name": "string", "age": "integer"}
ok3, err = is_schema_compliant({"name": "Rahul", "age": 25}, schema)
assert ok3, f"schema fail: {err}"

# Test 4: schema compliance — wrong type
ok4, err4 = is_schema_compliant({"name": "Rahul", "age": "twenty"}, schema)
assert not ok4, "should fail type check"

# Test 5: exact match
assert exact_match({"a": 1, "b": "x"}, {"a": 1, "b": "x"})
assert not exact_match({"a": 1}, {"a": 2})

# Test 6: null allowed by missing info policy
ok5, _ = is_schema_compliant({"name": None, "age": None}, schema)
assert ok5, "null should be allowed for missing info"

# Test 7: field metrics — perfect match
fm_perfect = field_metrics({"a": 1, "b": 2}, {"a": 1, "b": 2})
assert fm_perfect["f1"] == 1.0, f"expected 1.0, got {fm_perfect['f1']}"

# Test 8: field metrics — partial match
fm_partial = field_metrics({"a": 1, "b": 2}, {"a": 1, "b": 99})
assert fm_partial["f1"] < 1.0, "f1 should be < 1 when b differs"

# Test 9: field metrics — empty prediction
fm_empty = field_metrics(None, {"a": 1, "b": 2})
assert fm_empty["recall"] == 0.0

# Test 10: hallucination — extra key
h = hallucination_details({"name": "x", "extra": "boom"}, {"name": "string"}, {"name": "x"})
assert h["hallucinated"], "should detect extra key"

# Test 11: hallucination — non-null where expected null
h2 = hallucination_details({"name": "ghost"}, {"name": "string"}, {"name": None})
assert h2["hallucinated"], "should detect non-null where expected null"

# Test 12: aggregate
results = [
    {"json_valid": True,  "schema_compliant": True,  "exact_match": True,
     "field_precision": 1.0, "field_recall": 1.0, "field_f1": 1.0,
     "hallucinated": False, "latency_s": 0.5},
    {"json_valid": False, "schema_compliant": False, "exact_match": False,
     "field_precision": 0.0, "field_recall": 0.0, "field_f1": 0.0,
     "hallucinated": True,  "latency_s": 1.0},
]
agg = aggregate_results(results)
assert agg["json_validity_rate"] == 0.5,     f"got {agg['json_validity_rate']}"
assert agg["field_f1_mean"] == 0.5,          f"got {agg['field_f1_mean']}"
assert agg["hallucination_rate"] == 0.5,     f"got {agg['hallucination_rate']}"
assert agg["latency_mean_s"] == 0.75,        f"got {agg['latency_mean_s']}"

print("All metric unit tests PASSED")
