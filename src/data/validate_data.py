"""
src/data/validate_data.py
Step 7 — Dataset cleaning and validation.

Usage:
    python src/data/validate_data.py --input data/raw/finance_raw.jsonl
    python src/data/validate_data.py --input data/raw/ --all    # validates all raw files
"""
from __future__ import annotations

import argparse
import json
import logging
import re
from collections import defaultdict
from pathlib import Path

from dotenv import load_dotenv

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

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
REQUIRED_FIELDS = {"id", "instruction", "schema", "input", "output", "metadata"}
REQUIRED_META = {"schema_id", "domain", "split_role", "teacher_model"}


def validate_json_syntax(raw: str) -> tuple[bool, dict | None, str]:
    try:
        obj = json.loads(raw)
        return True, obj, ""
    except json.JSONDecodeError as e:
        return False, None, str(e)


def check_required_fields(obj: dict) -> str | None:
    missing = REQUIRED_FIELDS - obj.keys()
    if missing:
        return f"Missing top-level fields: {missing}"
    missing_meta = REQUIRED_META - obj.get("metadata", {}).keys()
    if missing_meta:
        return f"Missing metadata fields: {missing_meta}"
    return None


def check_schema_compliance(output: object, schema: object, path: str = "root") -> str | None:
    """Recursively validate output against schema DSL."""
    if isinstance(schema, dict):
        if not isinstance(output, dict):
            return f"{path}: expected object, got {type(output).__name__}"
        for key, child_schema in schema.items():
            if key not in output:
                return f"{path}: missing key '{key}'"
            err = check_schema_compliance(output[key], child_schema, f"{path}.{key}")
            if err:
                return err
        extra = set(output.keys()) - set(schema.keys())
        if extra:
            return f"{path}: unexpected keys {extra}"
        return None
    if isinstance(schema, list):
        if not isinstance(output, list):
            return f"{path}: expected array, got {type(output).__name__}"
        for i, item in enumerate(output):
            err = check_schema_compliance(item, schema[0], f"{path}[{i}]")
            if err:
                return err
        return None
    # Primitive — null allowed
    if output is None:
        return None
    TYPE_MAP = {
        "string": str, "integer": int, "number": (int, float), "boolean": bool, "date": str,
    }
    expected_type = TYPE_MAP.get(schema)
    if expected_type and not isinstance(output, expected_type):
        return f"{path}: expected {schema}, got {type(output).__name__}"
    if schema == "integer" and isinstance(output, bool):
        return f"{path}: bool is not a valid integer"
    if schema == "date" and isinstance(output, str) and not DATE_RE.match(output):
        return f"{path}: date must be YYYY-MM-DD, got {output!r}"
    return None


def check_empty_output(output: object) -> bool:
    """Return True if the output is an empty dict or all-null object."""
    if isinstance(output, dict):
        return not output or all(v is None for v in output.values())
    return False


def validate_file(path: Path) -> dict:
    """Validate a JSONL file. Returns a stats dict."""
    stats: dict = defaultdict(int)
    seen_ids: set = set()
    valid_lines: list[str] = []

    with open(path, encoding="utf-8") as f:
        for lineno, raw in enumerate(f, 1):
            raw = raw.strip()
            if not raw:
                continue
            stats["total"] += 1

            # 1. JSON syntax
            ok, obj, err = validate_json_syntax(raw)
            if not ok:
                log.warning(f"Line {lineno}: invalid JSON — {err}")
                stats["invalid_json"] += 1
                continue

            # 2. Required fields
            field_err = check_required_fields(obj)
            if field_err:
                log.warning(f"Line {lineno}: {field_err}")
                stats["missing_fields"] += 1
                continue

            # 3. Duplicate IDs
            uid = obj.get("id")
            if uid in seen_ids:
                log.warning(f"Line {lineno}: duplicate id '{uid}'")
                stats["duplicates"] += 1
                continue
            seen_ids.add(uid)

            # 4. Schema compliance
            schema_err = check_schema_compliance(obj["output"], obj["schema"])
            if schema_err:
                log.warning(f"Line {lineno} ({obj['metadata'].get('schema_id')}): schema mismatch — {schema_err}")
                stats["schema_mismatch"] += 1
                continue

            # 5. Empty output
            if check_empty_output(obj["output"]):
                log.warning(f"Line {lineno}: empty/all-null output")
                stats["empty_output"] += 1
                continue

            # 6. Hallucination flag (record but don't reject automatically)
            if obj.get("metadata", {}).get("hallucination_flag"):
                stats["hallucination_flagged"] += 1

            stats["valid"] += 1
            valid_lines.append(raw)

    stats["path"] = str(path)
    return dict(stats), valid_lines


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 7 — Validate and clean JSONL datasets.")
    parser.add_argument("--input", type=Path, required=True, help="JSONL file or directory of JSONL files.")
    parser.add_argument("--all", action="store_true", help="Process all *.jsonl files in directory.")
    parser.add_argument("--out-dir", type=Path, default=ROOT_DIR / "data" / "processed",
                        help="Where to write cleaned JSONL files.")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    paths = list(args.input.glob("*.jsonl")) if args.all and args.input.is_dir() else [args.input]

    overall = defaultdict(int)
    for path in paths:
        log.info(f"Validating {path} ...")
        stats, clean_lines = validate_file(path)
        for k, v in stats.items():
            if isinstance(v, int):
                overall[k] += v
        out_path = args.out_dir / (path.stem + "_clean.jsonl")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write("\n".join(clean_lines))
            if clean_lines:
                f.write("\n")
        log.info(
            f"{path.name}: {stats.get('valid', 0)}/{stats.get('total', 0)} valid, "
            f"{stats.get('schema_mismatch', 0)} schema errors, "
            f"{stats.get('hallucination_flagged', 0)} hallucination-flagged → {out_path}"
        )

    if len(paths) > 1:
        log.info(
            f"TOTAL: {overall['valid']}/{overall['total']} valid across {len(paths)} files. "
            f"Hallucination-flagged: {overall['hallucination_flagged']}"
        )


if __name__ == "__main__":
    main()
