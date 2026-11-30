"""Unit tests validating Step 3 domains and Step 4 dynamic JSON schemas."""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
SCHEMAS_DIR = ROOT_DIR / "data" / "schemas"
DOMAINS_FILE = SCHEMAS_DIR / "domains.json"
DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")
ALLOWED_SPLIT_ROLES = {"train_seen", "unseen_schema", "unseen_domain"}
REQUIRED_ENTRY_KEYS = {
    "schema_id",
    "domain",
    "subdomain",
    "concept_group",
    "variant",
    "complexity",
    "split_role",
    "features",
    "description",
    "schema",
    "sample_input",
    "sample_output",
}


def load_all_schemas() -> list[dict[str, Any]]:
    """Load every schema entry from data/schemas/*.json excluding domains.json."""
    entries: list[dict[str, Any]] = []
    for path in sorted(SCHEMAS_DIR.glob("*.json")):
        if path.name == "domains.json":
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise AssertionError(f"{path.name} must contain a JSON list of schemas")
        entries.extend(data)
    return entries


def validate_schema_spec(spec: Any, allowed_primitives: set[str], path: str = "root") -> None:
    """Recursively verify that a schema definition follows the project DSL."""
    if isinstance(spec, str):
        if spec not in allowed_primitives:
            raise AssertionError(f"Unsupported primitive type {spec!r} at {path}")
        return
    if isinstance(spec, dict):
        if not spec:
            raise AssertionError(f"Empty object schema at {path}")
        for key, child in spec.items():
            if not isinstance(key, str) or not key.strip():
                raise AssertionError(f"Invalid key {key!r} at {path}")
            validate_schema_spec(child, allowed_primitives, f"{path}.{key}")
        return
    if isinstance(spec, list):
        if len(spec) != 1:
            raise AssertionError(f"Array schema at {path} must have exactly 1 element template")
        validate_schema_spec(spec[0], allowed_primitives, f"{path}[]")
        return
    raise AssertionError(f"Invalid schema node {spec!r} at {path}")


def validate_instance(value: Any, spec: Any, path: str = "root") -> None:
    """Recursively validate a sample_output value against its schema spec."""
    if isinstance(spec, dict):
        if not isinstance(value, dict):
            raise AssertionError(f"Expected object at {path}, got {type(value).__name__}")
        expected_keys = set(spec.keys())
        actual_keys = set(value.keys())
        if expected_keys != actual_keys:
            raise AssertionError(
                f"Key mismatch at {path}: expected {sorted(expected_keys)}, got {sorted(actual_keys)}"
            )
        for key, child_spec in spec.items():
            validate_instance(value[key], child_spec, f"{path}.{key}")
        return

    if isinstance(spec, list):
        if not isinstance(value, list):
            raise AssertionError(f"Expected list at {path}, got {type(value).__name__}")
        elem_spec = spec[0]
        for idx, item in enumerate(value):
            validate_instance(item, elem_spec, f"{path}[{idx}]")
        return

    if value is None:
        return
    if spec == "string":
        if not isinstance(value, str):
            raise AssertionError(f"Expected string/null at {path}, got {type(value).__name__}")
    elif spec == "integer":
        if not (isinstance(value, int) and not isinstance(value, bool)):
            raise AssertionError(f"Expected integer/null at {path}, got {type(value).__name__}")
    elif spec == "number":
        if not (isinstance(value, (int, float)) and not isinstance(value, bool)):
            raise AssertionError(f"Expected number/null at {path}, got {type(value).__name__}")
    elif spec == "boolean":
        if not isinstance(value, bool):
            raise AssertionError(f"Expected boolean/null at {path}, got {type(value).__name__}")
    elif spec == "date":
        if not isinstance(value, str) or not DATE_PATTERN.match(value):
            raise AssertionError(f"Expected YYYY-MM-DD date/null at {path}, got {value!r}")


def contains_null(obj: Any) -> bool:
    """Return True if any leaf value in a JSON structure is None."""
    if obj is None:
        return True
    if isinstance(obj, dict):
        return any(contains_null(v) for v in obj.values())
    if isinstance(obj, list):
        return any(contains_null(item) for item in obj)
    return False


class TestDomainsAndSchemas(unittest.TestCase):
    """Validate domain registry, schema DSL compliance, and Step 4 coverage."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.domains_doc = json.loads(DOMAINS_FILE.read_text(encoding="utf-8"))
        cls.allowed_primitives = set(cls.domains_doc["allowed_primitive_types"])
        cls.schemas = load_all_schemas()

    def test_five_core_domains_defined(self) -> None:
        domain_ids = {d["id"] for d in self.domains_doc["domains"]}
        self.assertEqual(domain_ids, {"finance", "hr", "ecommerce", "legal", "general"})

    def test_schema_entries_valid_and_unique(self) -> None:
        seen_ids: set[str] = set()
        for entry in self.schemas:
            self.assertTrue(REQUIRED_ENTRY_KEYS.issubset(entry.keys()), entry.get("schema_id"))
            schema_id = entry["schema_id"]
            self.assertNotIn(schema_id, seen_ids, f"Duplicate schema_id: {schema_id}")
            seen_ids.add(schema_id)
            self.assertIn(entry["split_role"], ALLOWED_SPLIT_ROLES, schema_id)
            self.assertTrue(entry["sample_input"].strip(), schema_id)
            validate_schema_spec(entry["schema"], self.allowed_primitives, schema_id)
            validate_instance(entry["sample_output"], entry["schema"], schema_id)

    def test_multi_schema_variants_per_core_domain(self) -> None:
        core_domains = {"finance", "hr", "ecommerce", "general", "legal"}
        for domain in core_domains:
            domain_entries = [s for s in self.schemas if s["domain"] == domain]
            self.assertGreaterEqual(len(domain_entries), 5, f"Expected >=5 schemas for {domain}")
            # At least one concept_group must have 3 schema variants sharing the same input
            by_group: dict[str, list[dict[str, Any]]] = {}
            for item in domain_entries:
                by_group.setdefault(item["concept_group"], []).append(item)
            multi_groups = [g for g in by_group.values() if len(g) >= 3]
            self.assertTrue(multi_groups, f"Expected a 3-variant concept_group in {domain}")
            shared_inputs = {item["sample_input"] for item in multi_groups[0]}
            self.assertEqual(len(shared_inputs), 1, f"Variants in {domain} should share sample_input")

    def test_step4_feature_and_split_coverage(self) -> None:
        all_features = {feat for s in self.schemas for feat in s["features"]}
        for expected in {
            "flat",
            "nested_object",
            "array_of_strings",
            "array_of_objects",
            "boolean",
            "integer",
            "number",
            "date",
            "nullable",
            "synonym_keys",
        }:
            self.assertIn(expected, all_features)

        split_roles = {s["split_role"] for s in self.schemas}
        self.assertEqual(split_roles, ALLOWED_SPLIT_ROLES)

        null_examples = [s["schema_id"] for s in self.schemas if contains_null(s["sample_output"])]
        self.assertGreaterEqual(len(null_examples), 10)


if __name__ == "__main__":
    unittest.main()
