"""
src/data/validate_data.py
Step 7 — Dataset cleaning and validation.

Checks (using Python json + Pydantic):
  1. Valid JSON syntax
  2. Required fields (id, instruction, schema, input, output, metadata)
  3. Required metadata fields (schema_id, domain, split_role, teacher_model)
  4. Duplicate example IDs
  5. Schema compliance — output conforms to the declared schema DSL
  6. Correct data types (string, integer, number, boolean, date YYYY-MM-DD)
  7. Empty / all-null outputs
  8. Unsupported extracted information (hallucination_flag)

Usage:
    python src/data/validate_data.py --input data/raw/finance_raw.jsonl
    python src/data/validate_data.py --input data/raw/ --all   # all *.jsonl in dir
    python src/data/validate_data.py --input data/raw/ --all --strict  # reject hallucinated
"""
from __future__ import annotations

import argparse
import json
import logging
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Union

from dotenv import load_dotenv
from pydantic import BaseModel, field_validator, model_validator, ValidationError

# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[2]
load_dotenv(ROOT_DIR / ".env")
(ROOT_DIR / "logs").mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(ROOT_DIR / "logs" / "validate_data.log", mode="a"),
    ],
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

ALLOWED_DOMAINS = {"finance", "hr", "ecommerce", "legal", "general"}
ALLOWED_SPLIT_ROLES = {
    "train_seen", "train_unseen_schema",
    "val_seen", "val_unseen_schema",
    "test_seen", "test_unseen_schema", "test_unseen_domain",
    # legacy / raw labels accepted during validation
    "seen", "unseen_schema", "unseen_domain",
}
PRIMITIVE_TYPES = {"string", "integer", "number", "boolean", "date"}

# ---------------------------------------------------------------------------
# Pydantic models — structural validation
# ---------------------------------------------------------------------------

class MetadataModel(BaseModel):
    """Pydantic model for the 'metadata' sub-object of each training example."""
    schema_id: str
    domain: str
    split_role: str
    teacher_model: str

    # optional but validated when present
    subdomain: str | None = None
    complexity: str | None = None
    hallucination_flag: bool = False
    features: list[str] = []

    @field_validator("domain")
    @classmethod
    def domain_must_be_known(cls, v: str) -> str:
        if v not in ALLOWED_DOMAINS:
            raise ValueError(f"Unknown domain '{v}'. Allowed: {ALLOWED_DOMAINS}")
        return v

    @field_validator("split_role")
    @classmethod
    def split_role_must_be_known(cls, v: str) -> str:
        if v not in ALLOWED_SPLIT_ROLES:
            raise ValueError(f"Unknown split_role '{v}'. Allowed: {ALLOWED_SPLIT_ROLES}")
        return v

    @field_validator("schema_id")
    @classmethod
    def schema_id_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("schema_id must not be empty")
        return v


class ExampleModel(BaseModel):
    """Pydantic model for a single training example (top-level object)."""
    id: str
    instruction: str
    schema_: Any  # named 'schema' in JSON; mapped below
    input: str
    output: Any
    metadata: MetadataModel

    model_config = {"populate_by_name": True}

    @model_validator(mode="before")
    @classmethod
    def remap_schema_key(cls, data: dict) -> dict:
        """'schema' is a reserved Pydantic name; remap it."""
        if "schema" in data and "schema_" not in data:
            data["schema_"] = data.pop("schema")
        return data

    @field_validator("id")
    @classmethod
    def id_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("id must not be empty")
        return v

    @field_validator("instruction")
    @classmethod
    def instruction_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("instruction must not be empty")
        return v

    @field_validator("input")
    @classmethod
    def input_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("input must not be empty")
        return v


# ---------------------------------------------------------------------------
# Schema-DSL compliance checker  (recursive, pure Python)
# ---------------------------------------------------------------------------

def check_schema_compliance(
    output: object,
    schema: object,
    path: str = "root",
) -> str | None:
    """Recursively validate *output* against the project schema DSL.

    DSL rules:
      - dict  → output must be a dict with exactly the same keys
      - list  → output must be a list; each element validated against schema[0]
      - str   → one of PRIMITIVE_TYPES; output may be None (missing = null)
    """
    # --- Object ---
    if isinstance(schema, dict):
        if not isinstance(output, dict):
            return f"{path}: expected object, got {type(output).__name__}"
        for key, child_schema in schema.items():
            if key not in output:
                return f"{path}: missing required key '{key}'"
            err = check_schema_compliance(output[key], child_schema, f"{path}.{key}")
            if err:
                return err
        extra = set(output.keys()) - set(schema.keys())
        if extra:
            return f"{path}: unexpected keys {extra} (possible hallucination)"
        return None

    # --- Array ---
    if isinstance(schema, list):
        if not isinstance(output, list):
            return f"{path}: expected array, got {type(output).__name__}"
        if not schema:
            return None  # untyped array — accept anything
        item_schema = schema[0]
        for i, item in enumerate(output):
            err = check_schema_compliance(item, item_schema, f"{path}[{i}]")
            if err:
                return err
        return None

    # --- Primitive (null allowed for missing info) ---
    if output is None:
        return None  # missing information → null is valid per project policy

    TYPE_MAP: dict[str, Any] = {
        "string": str,
        "integer": int,
        "number": (int, float),
        "boolean": bool,
        "date": str,
    }
    expected = TYPE_MAP.get(str(schema))
    if expected is None:
        # Unknown primitive type in schema definition — warn but don't reject
        log.debug(f"{path}: unknown primitive type '{schema}' in schema DSL")
        return None

    if not isinstance(output, expected):
        return f"{path}: expected {schema}, got {type(output).__name__} ({output!r})"

    # Extra precision checks
    if schema == "integer" and isinstance(output, bool):
        return f"{path}: bool is not a valid integer"
    if schema == "date" and isinstance(output, str) and not DATE_RE.match(output):
        return f"{path}: date must be YYYY-MM-DD, got {output!r}"

    return None


# ---------------------------------------------------------------------------
# Empty-output check
# ---------------------------------------------------------------------------

def _all_null(obj: Any) -> bool:
    """Recursively return True iff every leaf value is None."""
    if obj is None:
        return True
    if isinstance(obj, dict):
        return all(_all_null(v) for v in obj.values())
    if isinstance(obj, list):
        return all(_all_null(v) for v in obj)
    return False


def check_empty_output(output: Any) -> bool:
    """Return True if output is an empty container or all-null object."""
    if isinstance(output, dict):
        return not output or _all_null(output)
    if isinstance(output, list):
        return not output or _all_null(output)
    return False


# ---------------------------------------------------------------------------
# Per-file validation
# ---------------------------------------------------------------------------

def validate_file(path: Path, strict_hallucination: bool = False) -> tuple[dict, list[str]]:
    """Validate every example in *path* (JSONL).

    Returns:
        stats       – dict of counters (total, valid, invalid_json, …)
        valid_lines – list of raw JSON strings that passed all checks
    """
    stats: dict[str, Any] = defaultdict(int)
    seen_ids: set[str] = set()
    valid_lines: list[str] = []

    with open(path, encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, 1):
            raw = raw.strip()
            if not raw:
                continue
            stats["total"] += 1

            # ── 1. JSON syntax ───────────────────────────────────────────────
            try:
                obj: dict = json.loads(raw)
            except json.JSONDecodeError as exc:
                log.warning(f"[{path.name}:{lineno}] Invalid JSON — {exc}")
                stats["invalid_json"] += 1
                continue

            if not isinstance(obj, dict):
                log.warning(f"[{path.name}:{lineno}] Root value is not an object")
                stats["invalid_json"] += 1
                continue

            # ── 2 & 3. Required fields + metadata (Pydantic) ─────────────────
            try:
                example = ExampleModel.model_validate(obj)
            except ValidationError as exc:
                # Summarise first error only to keep logs readable
                first = exc.errors()[0]
                field_path = " → ".join(str(p) for p in first["loc"])
                log.warning(
                    f"[{path.name}:{lineno}] Pydantic validation failed at "
                    f"'{field_path}': {first['msg']}"
                )
                stats["missing_fields"] += 1
                continue

            # ── 4. Duplicate IDs ─────────────────────────────────────────────
            uid = example.id
            if uid in seen_ids:
                log.warning(f"[{path.name}:{lineno}] Duplicate id '{uid}'")
                stats["duplicates"] += 1
                continue
            seen_ids.add(uid)

            # ── 5 & 6. Schema compliance + correct data types ─────────────────
            schema_err = check_schema_compliance(example.output, example.schema_)
            if schema_err:
                log.warning(
                    f"[{path.name}:{lineno}] ({example.metadata.schema_id}) "
                    f"Schema/type mismatch — {schema_err}"
                )
                stats["schema_mismatch"] += 1
                continue

            # ── 7. Empty output ───────────────────────────────────────────────
            if check_empty_output(example.output):
                log.warning(f"[{path.name}:{lineno}] Empty / all-null output")
                stats["empty_output"] += 1
                continue

            # ── 8. Unsupported information (hallucination flag) ───────────────
            if example.metadata.hallucination_flag:
                stats["hallucination_flagged"] += 1
                if strict_hallucination:
                    log.warning(
                        f"[{path.name}:{lineno}] Rejected — hallucination_flag=true "
                        f"(--strict mode)"
                    )
                    stats["rejected_hallucination"] += 1
                    continue
                else:
                    log.debug(
                        f"[{path.name}:{lineno}] hallucination_flag=true (kept — "
                        f"use --strict to reject)"
                    )

            stats["valid"] += 1
            valid_lines.append(raw)

    return dict(stats), valid_lines


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Step 7 — Clean and validate JSONL datasets (json + Pydantic)."
    )
    parser.add_argument(
        "--input", type=Path, required=True,
        help="Path to a single JSONL file or a directory.",
    )
    parser.add_argument(
        "--all", action="store_true",
        help="Validate all *.jsonl files found in --input directory.",
    )
    parser.add_argument(
        "--out-dir", type=Path, default=ROOT_DIR / "data" / "processed",
        help="Directory for cleaned output JSONL files. (default: data/processed/)",
    )
    parser.add_argument(
        "--strict", action="store_true",
        help="Reject examples where hallucination_flag=true (default: keep & count).",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.all and args.input.is_dir():
        paths = sorted(args.input.glob("*.jsonl"))
    else:
        paths = [args.input]

    if not paths:
        log.error(f"No JSONL files found under {args.input}")
        return

    overall: dict[str, int] = defaultdict(int)

    for path in paths:
        log.info(f"── Validating: {path} ──")
        stats, clean_lines = validate_file(path, strict_hallucination=args.strict)

        for k, v in stats.items():
            if isinstance(v, int):
                overall[k] += v

        out_path = args.out_dir / (path.stem + "_clean.jsonl")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(clean_lines))
            if clean_lines:
                fh.write("\n")

        total = stats.get("total", 0)
        valid = stats.get("valid", 0)
        rejected = total - valid
        log.info(
            f"  {path.name}: {valid}/{total} valid "
            f"({rejected} rejected) "
            f"| invalid_json={stats.get('invalid_json', 0)} "
            f"| missing_fields={stats.get('missing_fields', 0)} "
            f"| duplicates={stats.get('duplicates', 0)} "
            f"| schema_mismatch={stats.get('schema_mismatch', 0)} "
            f"| empty_output={stats.get('empty_output', 0)} "
            f"| hallucination_flagged={stats.get('hallucination_flagged', 0)}"
            f"\n  → {out_path}"
        )

    if len(paths) > 1:
        total = overall["total"]
        valid = overall["valid"]
        log.info(
            f"\n{'─' * 60}\n"
            f"TOTAL across {len(paths)} files: {valid}/{total} valid "
            f"({total - valid} rejected)\n"
            f"  hallucination_flagged : {overall['hallucination_flagged']}\n"
            f"  schema_mismatch       : {overall['schema_mismatch']}\n"
            f"  invalid_json          : {overall['invalid_json']}\n"
            f"  missing_fields        : {overall['missing_fields']}\n"
            f"  duplicates            : {overall['duplicates']}\n"
            f"  empty_output          : {overall['empty_output']}"
        )


if __name__ == "__main__":
    main()
