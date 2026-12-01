"""
src/data/split_data.py
Step 8 — Leakage-controlled dataset splitting.

The note requires three separate evaluation groups plus a training set:

  Group 1 — seen domain   + seen schema patterns    (train / val / test)
  Group 2 — seen domain   + unseen schema patterns  (test_unseen_schema)
  Group 3 — unseen domain + unseen schema patterns  (test_unseen_domain)

Splitting strategy
──────────────────
• The 'split_role' field stamped on each example at generation time drives
  placement:

    split_role            → destination
    ─────────────────────────────────────────────────────────────────────
    train_seen            → train.jsonl
    train_unseen_schema   → train.jsonl  (model still sees varied schemas)
    seen / val_seen       → seen-eval pool  → validation.jsonl
    unseen_schema         → unseen-schema eval pool
    unseen_domain         → unseen-domain eval pool (legal by default)
    test_seen             → explicit seen test pool
    test_unseen_schema    → explicit unseen-schema test pool
    test_unseen_domain    → explicit unseen-domain test pool

• Examples whose domain is in UNSEEN_DOMAINS are NEVER placed in training.
• Near-duplicate guard: examples that share the same normalised input text
  with an already-assigned training example are excluded from evaluation
  splits (and vice-versa) to prevent leakage.

Output files (written to --out-dir, default: data/)
  train.jsonl
  validation.jsonl
  test.jsonl                 (seen domain + seen schema)
  test_unseen_schema.jsonl   (seen domain + unseen schema)
  test_unseen_domain.jsonl   (unseen domain + unseen schema)

Usage
─────
  # Use the processed (validated) files:
  python src/data/split_data.py --input data/processed/ --all

  # Use raw files directly (validation skipped — not recommended):
  python src/data/split_data.py --input data/raw/ --all

  # Custom output directory:
  python src/data/split_data.py --input data/processed/ --all --out-dir data/splits/

  # Dry-run (print counts, write nothing):
  python src/data/split_data.py --input data/processed/ --all --dry-run

  # Override sizes:
  python src/data/split_data.py --input data/processed/ --all \\
      --n-train 3500 --n-val 750 --n-test-seen 750
"""
from __future__ import annotations

import argparse
import json
import logging
import random
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

from dotenv import load_dotenv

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
        logging.FileHandler(ROOT_DIR / "logs" / "split_data.log", mode="a"),
    ],
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Domains treated as fully held-out for Group 3 evaluation.
# They must NOT appear in training at all.
UNSEEN_DOMAINS: set[str] = {"legal"}

# split_role values that go to training
TRAIN_ROLES: set[str] = {"train_seen", "train_unseen_schema"}

# Default target sizes (can be overridden via CLI)
DEFAULT_N_TRAIN = 3_500
DEFAULT_N_VAL = 750
DEFAULT_N_TEST_SEEN = 750

SEED = 42


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _normalise_text(text: str) -> str:
    """Lowercase, strip accents, collapse whitespace — for near-dup detection."""
    text = unicodedata.normalize("NFD", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _load_jsonl(path: Path) -> list[dict]:
    examples: list[dict] = []
    with open(path, encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, 1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
                examples.append(obj)
            except json.JSONDecodeError as exc:
                log.warning(f"[{path.name}:{lineno}] Skipping invalid JSON — {exc}")
    return examples


def _write_jsonl(examples: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for ex in examples:
            fh.write(json.dumps(ex, ensure_ascii=False) + "\n")
    log.info(f"  Written {len(examples):>5} examples → {path}")


def _get_domain(ex: dict) -> str:
    return ex.get("metadata", {}).get("domain", "unknown")


def _get_split_role(ex: dict) -> str:
    return ex.get("metadata", {}).get("split_role", "")


def _get_schema_id(ex: dict) -> str:
    return ex.get("metadata", {}).get("schema_id", "")


# ---------------------------------------------------------------------------
# Near-duplicate guard
# ---------------------------------------------------------------------------

class NearDupGuard:
    """Track normalised input fingerprints to prevent leakage across splits."""

    def __init__(self) -> None:
        self._seen: set[str] = set()

    def is_dup(self, example: dict) -> bool:
        fp = _normalise_text(example.get("input", ""))
        return fp in self._seen

    def register(self, example: dict) -> None:
        fp = _normalise_text(example.get("input", ""))
        self._seen.add(fp)

    def register_many(self, examples: list[dict]) -> None:
        for ex in examples:
            self.register(ex)

    @property
    def size(self) -> int:
        return len(self._seen)


# ---------------------------------------------------------------------------
# Core split logic
# ---------------------------------------------------------------------------

def _route_by_split_role(
    all_examples: list[dict],
) -> dict[str, list[dict]]:
    """First-pass: separate examples into buckets by their stamped split_role.

    Buckets:
        train_pool          — eligible for training
        seen_eval_pool      — eligible for val / test (seen domain + seen schema)
        unseen_schema_pool  — test_unseen_schema group (Group 2)
        unseen_domain_pool  — test_unseen_domain group (Group 3)
    """
    buckets: dict[str, list[dict]] = defaultdict(list)

    for ex in all_examples:
        domain = _get_domain(ex)
        role = _get_split_role(ex)

        # Group 3: unseen domain — never in training regardless of role
        if domain in UNSEEN_DOMAINS:
            buckets["unseen_domain_pool"].append(ex)
            continue

        # Explicit test/val roles
        if role in {"test_seen", "val_seen", "seen"}:
            buckets["seen_eval_pool"].append(ex)
        elif role in {"test_unseen_schema", "unseen_schema"}:
            buckets["unseen_schema_pool"].append(ex)
        elif role == "test_unseen_domain":
            buckets["unseen_domain_pool"].append(ex)
        elif role in TRAIN_ROLES:
            buckets["train_pool"].append(ex)
        else:
            # Unknown/unlabelled — treat as train by default
            log.debug(
                f"Unknown split_role '{role}' for id={ex.get('id')} "
                f"— routing to train_pool"
            )
            buckets["train_pool"].append(ex)

    return dict(buckets)


def build_splits(
    all_examples: list[dict],
    n_train: int = DEFAULT_N_TRAIN,
    n_val: int = DEFAULT_N_VAL,
    n_test_seen: int = DEFAULT_N_TEST_SEEN,
    seed: int = SEED,
) -> dict[str, list[dict]]:
    """
    Build leakage-controlled splits.

    Returns a dict with keys:
        train, validation, test, test_unseen_schema, test_unseen_domain
    """
    rng = random.Random(seed)

    # ── First-pass routing ───────────────────────────────────────────────────
    buckets = _route_by_split_role(all_examples)
    train_pool = buckets.get("train_pool", [])
    seen_eval_pool = buckets.get("seen_eval_pool", [])
    unseen_schema_pool = buckets.get("unseen_schema_pool", [])
    unseen_domain_pool = buckets.get("unseen_domain_pool", [])

    rng.shuffle(train_pool)
    rng.shuffle(seen_eval_pool)
    rng.shuffle(unseen_schema_pool)
    rng.shuffle(unseen_domain_pool)

    log.info(
        f"Routing buckets | "
        f"train_pool={len(train_pool)} "
        f"seen_eval_pool={len(seen_eval_pool)} "
        f"unseen_schema_pool={len(unseen_schema_pool)} "
        f"unseen_domain_pool={len(unseen_domain_pool)}"
    )

    # ── If no seen_eval_pool, carve val + test_seen from train_pool ───────────
    # This handles datasets where all seen examples are labelled 'train_seen'
    # and no explicit val_seen/test_seen split_roles exist.
    need_val = n_val
    need_test_seen = n_test_seen
    if not seen_eval_pool and train_pool:
        carve_total = need_val + need_test_seen
        if len(train_pool) > carve_total + 100:  # keep at least 100 for training
            carved = train_pool[:carve_total]
            train_pool = train_pool[carve_total:]
            seen_eval_pool = carved
            log.info(
                f"No seen_eval_pool in data — carved {carve_total} examples "
                f"from train_pool for val+test (train_pool now {len(train_pool)})"
            )
        else:
            log.warning(
                "train_pool too small to carve a seen eval set without depleting training. "
                "val and test (Group 1) will be empty."
            )

    # ── Training set ─────────────────────────────────────────────────────────
    # If train_pool is bigger than requested, sample; if smaller, use all.
    train_examples = train_pool[:n_train]
    dup_guard = NearDupGuard()
    dup_guard.register_many(train_examples)

    # ── Seen evaluation sets (Group 1 → val + test) ───────────────────────
    # Strip near-dups vs training first.
    seen_eval_deduped = [ex for ex in seen_eval_pool if not dup_guard.is_dup(ex)]
    seen_dup_count = len(seen_eval_pool) - len(seen_eval_deduped)
    if seen_dup_count:
        log.info(f"Dropped {seen_dup_count} near-duplicate(s) from seen eval pool.")

    # If the pool has explicit split_role test_seen / val_seen, honour them;
    # otherwise randomly split 50/50 between val and test_seen.
    val_explicit = [
        ex for ex in seen_eval_deduped
        if _get_split_role(ex) in {"val_seen", "seen"}
    ]
    test_seen_explicit = [
        ex for ex in seen_eval_deduped
        if _get_split_role(ex) == "test_seen"
    ]
    unassigned_seen = [
        ex for ex in seen_eval_deduped
        if _get_split_role(ex) not in {"val_seen", "seen", "test_seen"}
    ]

    rng.shuffle(unassigned_seen)
    half = len(unassigned_seen) // 2
    val_examples = (val_explicit + unassigned_seen[:half])[:n_val]
    test_seen_examples = (test_seen_explicit + unassigned_seen[half:])[:n_test_seen]

    dup_guard.register_many(val_examples)
    dup_guard.register_many(test_seen_examples)

    # ── Unseen schema eval (Group 2) ─────────────────────────────────────────
    unseen_schema_deduped = [
        ex for ex in unseen_schema_pool if not dup_guard.is_dup(ex)
    ]
    us_dup_count = len(unseen_schema_pool) - len(unseen_schema_deduped)
    if us_dup_count:
        log.info(f"Dropped {us_dup_count} near-duplicate(s) from unseen-schema pool.")

    # Also pull unseen-schema examples out of the train_pool overflow
    # (examples labelled train_unseen_schema that exceeded n_train budget)
    extra_unseen_schema = [
        ex for ex in train_pool[n_train:]
        if _get_split_role(ex) == "train_unseen_schema"
        and not dup_guard.is_dup(ex)
    ]
    test_unseen_schema_examples = unseen_schema_deduped + extra_unseen_schema
    dup_guard.register_many(test_unseen_schema_examples)

    # ── Unseen domain eval (Group 3) ─────────────────────────────────────────
    unseen_domain_deduped = [
        ex for ex in unseen_domain_pool if not dup_guard.is_dup(ex)
    ]
    ud_dup_count = len(unseen_domain_pool) - len(unseen_domain_deduped)
    if ud_dup_count:
        log.info(f"Dropped {ud_dup_count} near-duplicate(s) from unseen-domain pool.")
    test_unseen_domain_examples = unseen_domain_deduped

    return {
        "train": train_examples,
        "validation": val_examples,
        "test": test_seen_examples,
        "test_unseen_schema": test_unseen_schema_examples,
        "test_unseen_domain": test_unseen_domain_examples,
    }


# ---------------------------------------------------------------------------
# Summary helpers
# ---------------------------------------------------------------------------

def _domain_counts(examples: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for ex in examples:
        counts[_get_domain(ex)] += 1
    return dict(sorted(counts.items()))


def print_split_summary(splits: dict[str, list[dict]]) -> None:
    total = sum(len(v) for v in splits.values())
    log.info(f"\n{'═' * 64}")
    log.info(f"  SPLIT SUMMARY  (total examples: {total})")
    log.info(f"{'═' * 64}")
    for name, examples in splits.items():
        dc = _domain_counts(examples)
        log.info(f"\n  [{name}]  n={len(examples)}")
        for domain, count in dc.items():
            log.info(f"    {domain:<20} {count:>5}")

    log.info(f"\n{'═' * 64}")
    log.info("  Evaluation group breakdown (Step 8):")
    log.info(
        f"    Group 1 — seen domain + seen schema          "
        f": test                 n={len(splits['test'])}"
    )
    log.info(
        f"    Group 2 — seen domain + unseen schema        "
        f": test_unseen_schema   n={len(splits['test_unseen_schema'])}"
    )
    log.info(
        f"    Group 3 — unseen domain + unseen schema      "
        f": test_unseen_domain   n={len(splits['test_unseen_domain'])}"
    )
    log.info(f"{'═' * 64}\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Step 8 — Leakage-controlled dataset splitting.\n\n"
            "Produces: train.jsonl, validation.jsonl, test.jsonl,\n"
            "          test_unseen_schema.jsonl, test_unseen_domain.jsonl"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input", type=Path, required=True,
        help="Path to a single JSONL file or a directory of JSONL files.",
    )
    parser.add_argument(
        "--all", action="store_true",
        help="Load all *.jsonl files in the given directory.",
    )
    parser.add_argument(
        "--out-dir", type=Path, default=ROOT_DIR / "data",
        help="Output directory for split JSONL files. (default: data/)",
    )
    parser.add_argument(
        "--n-train", type=int, default=DEFAULT_N_TRAIN,
        help=f"Maximum training examples. (default: {DEFAULT_N_TRAIN})",
    )
    parser.add_argument(
        "--n-val", type=int, default=DEFAULT_N_VAL,
        help=f"Maximum validation examples. (default: {DEFAULT_N_VAL})",
    )
    parser.add_argument(
        "--n-test-seen", type=int, default=DEFAULT_N_TEST_SEEN,
        help=f"Maximum seen-eval test examples. (default: {DEFAULT_N_TEST_SEEN})",
    )
    parser.add_argument(
        "--seed", type=int, default=SEED,
        help=f"Random seed for shuffling. (default: {SEED})",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Compute splits and print counts without writing any files.",
    )
    args = parser.parse_args()

    # ── Load data ────────────────────────────────────────────────────────────
    if args.all and args.input.is_dir():
        paths = sorted(args.input.glob("*.jsonl"))
    else:
        paths = [args.input]

    if not paths:
        log.error(f"No JSONL files found at {args.input}")
        return

    all_examples: list[dict] = []
    for p in paths:
        loaded = _load_jsonl(p)
        log.info(f"Loaded {len(loaded):>5} examples from {p.name}")
        all_examples.extend(loaded)

    log.info(f"Total loaded: {len(all_examples)} examples from {len(paths)} file(s)")

    # ── Build splits ─────────────────────────────────────────────────────────
    splits = build_splits(
        all_examples,
        n_train=args.n_train,
        n_val=args.n_val,
        n_test_seen=args.n_test_seen,
        seed=args.seed,
    )

    # ── Summary ──────────────────────────────────────────────────────────────
    print_split_summary(splits)

    if args.dry_run:
        log.info("--dry-run: no files written.")
        return

    # ── Write ────────────────────────────────────────────────────────────────
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    _write_jsonl(splits["train"],               out / "train.jsonl")
    _write_jsonl(splits["validation"],           out / "validation.jsonl")
    _write_jsonl(splits["test"],                 out / "test.jsonl")
    _write_jsonl(splits["test_unseen_schema"],   out / "test_unseen_schema.jsonl")
    _write_jsonl(splits["test_unseen_domain"],   out / "test_unseen_domain.jsonl")

    log.info("Split complete.")


if __name__ == "__main__":
    main()
