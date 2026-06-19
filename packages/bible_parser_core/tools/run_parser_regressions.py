#!/usr/bin/env python3
"""Run parser regressions against a curated case set."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from bible_parser_core.parser import parse_live_reference
from bible_parser_core.reference_resolver import resolve_best_reference_candidate, resolve_reference_candidates


CORE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CASES = CORE_ROOT / "tests" / "parser_regression_manual_cases.json"
DEFAULT_RESOLVER_CASES = CORE_ROOT / "tests" / "reference_resolver_cases.json"


def load_cases(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        cases = data.get("cases")
        if isinstance(cases, list):
            return cases
    if isinstance(data, list):
        return data
    raise ValueError(f"{path} must contain a case list or an object with 'cases'")


def run_parser_cases(cases: list[dict], max_failures: int) -> int:
    failures: list[dict] = []
    tags = Counter()
    for case in cases:
        expected = str(case.get("ref") or "").strip()
        text = str(case.get("text") or "").strip()
        parsed = parse_live_reference(text)
        predicted = parsed.ref if parsed else ""
        if predicted != expected:
            failures.append(
                {
                    "expected": expected,
                    "predicted": predicted,
                    "text": text,
                    "source": case.get("source"),
                    "line": case.get("line"),
                    "tags": case.get("tags") or [],
                }
            )
        for tag in case.get("tags") or []:
            tags[tag] += 1

    passed = len(cases) - len(failures)
    print(f"Cases: {len(cases)}")
    print(f"Passed: {passed}")
    print(f"Failed: {len(failures)}")
    print(f"Accuracy: {passed / len(cases):.2%}" if cases else "Accuracy: n/a")

    if tags:
        print("Tags:")
        for tag, count in tags.most_common():
            print(f"  {tag}: {count}")

    if failures:
        print("\nFailures:")
        for item in failures[:max_failures]:
            location = f"{item['source']}:{item['line']}" if item.get("source") else "manual"
            print(f"- {location}")
            print(f"  expected: {item['expected']}")
            print(f"  predicted: {item['predicted']}")
            print(f"  text: {item['text']}")
        return 1
    return 0


def run_resolver_cases(path: Path, max_failures: int) -> int:
    if not path.exists():
        return 0

    cases = load_cases(path)
    failures: list[dict] = []
    for case in cases:
        text = str(case.get("text") or "").strip()
        expected_top = str(case.get("top_ref") or case.get("ref") or "").strip()
        expected_best = case.get("best_ref")
        expected_best = str(expected_best).strip() if expected_best is not None else None
        top = resolve_reference_candidates(text, limit=1)
        best = resolve_best_reference_candidate(text)
        predicted_top = top[0].ref if top else None
        predicted_best = best.ref if best else None
        if predicted_top != expected_top or (expected_best is not None and predicted_best != expected_best):
            failures.append(
                {
                    "expected_top": expected_top,
                    "predicted_top": predicted_top,
                    "expected_best": expected_best,
                    "predicted_best": predicted_best,
                    "text": text,
                }
            )

    passed = len(cases) - len(failures)
    print("\nResolver:")
    print(f"Cases: {len(cases)}")
    print(f"Passed: {passed}")
    print(f"Failed: {len(failures)}")
    if failures:
        print("\nResolver failures:")
        for item in failures[:max_failures]:
            print(f"- expected top: {item['expected_top']}")
            print(f"  predicted top: {item['predicted_top']}")
            if item["expected_best"] is not None:
                print(f"  expected best: {item['expected_best']}")
                print(f"  predicted best: {item['predicted_best']}")
            print(f"  text: {item['text']}")
        return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Run parser regressions against curated Bible-reference cases.")
    parser.add_argument("--cases", default=str(DEFAULT_CASES))
    parser.add_argument("--resolver-cases", default=str(DEFAULT_RESOLVER_CASES))
    parser.add_argument("--max-failures", type=int, default=30, help="How many failures to print.")
    args = parser.parse_args()

    cases_path = Path(args.cases)
    cases = load_cases(cases_path)
    parser_status = run_parser_cases(cases, args.max_failures)
    resolver_status = run_resolver_cases(Path(args.resolver_cases), args.max_failures)
    return 1 if parser_status or resolver_status else 0


if __name__ == "__main__":
    raise SystemExit(main())
