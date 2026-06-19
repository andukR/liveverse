#!/usr/bin/env python3
"""Build a parser regression suite from manual annotations plus curated cases."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from bible_parser_core.parser import parse_live_reference
from build_case_library import normalize_pattern, parse_ref_parts


CORE_ROOT = Path(__file__).resolve().parents[1]
EVAL_DATA_DIR = CORE_ROOT / "data" / "eval"
TESTS_DIR = CORE_ROOT / "tests"

DEFAULT_INPUT = EVAL_DATA_DIR / "spacy_train_manual.json"
DEFAULT_MANUAL = TESTS_DIR / "parser_regression_manual_cases.json"
DEFAULT_OUTPUT = TESTS_DIR / "parser_regression_cases.json"


def load_json_list(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a JSON list")
    return data


def record_key(record: dict) -> tuple[str, str]:
    return (str(record.get("text") or "").strip(), str(record.get("ref") or "").strip())


def build_cases(records: list[dict], manual_cases: list[dict], limit: int) -> dict:
    exact_cases: list[dict] = []
    seen_patterns: set[str] = set()
    pattern_counts: Counter[str] = Counter()

    for item in records:
        text = str(item.get("text") or "").strip()
        ref = str(item.get("ref") or "").strip()
        if not text or not ref:
            continue
        if parse_ref_parts(ref) is None:
            continue
        predicted = parse_live_reference(text)
        if not predicted or predicted.ref != ref:
            continue
        pattern = normalize_pattern(text)
        pattern_counts[pattern] += 1
        if pattern in seen_patterns:
            continue
        seen_patterns.add(pattern)
        exact_cases.append(
            {
                "text": text,
                "ref": ref,
                "source": str(item.get("source") or ""),
                "line": int(item.get("line") or 0),
                "tags": ["from_manual_exact"],
                "pattern": pattern,
            }
        )
        if len(exact_cases) >= limit:
            break

    merged: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for item in manual_cases + exact_cases:
        key = record_key(item)
        if key in seen:
            continue
        seen.add(key)
        merged.append(item)

    return {
        "summary": {
            "manual_cases": len(manual_cases),
            "exact_cases_selected": len(exact_cases),
            "total_cases": len(merged),
        },
        "cases": merged,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build parser regression cases from the annotated corpus.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--manual", default=str(DEFAULT_MANUAL))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--limit", type=int, default=250, help="Max number of auto-selected exact-match patterns.")
    args = parser.parse_args()

    input_path = Path(args.input)
    manual_path = Path(args.manual)
    output_path = Path(args.output)

    records = load_json_list(input_path)
    manual_cases = load_json_list(manual_path) if manual_path.exists() else []
    report = build_cases(records, manual_cases, args.limit)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Input: {input_path}")
    print(f"Manual cases: {manual_path if manual_path.exists() else 'missing'}")
    print(f"Output: {output_path}")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
