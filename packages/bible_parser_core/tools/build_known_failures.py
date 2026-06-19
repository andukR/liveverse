#!/usr/bin/env python3
"""Build a prioritized backlog of known parser failures from the case library."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


DEFAULT_INPUT = Path("case_library_report.json")
DEFAULT_OUTPUT = Path("known_failures.json")
DEFAULT_MARKDOWN = Path("known_failures.md")


ERROR_PRIORITY = {
    "range_collapsed_to_single": 100,
    "wrong_range_start": 90,
    "wrong_range_end": 88,
    "wrong_verse_span": 86,
    "wrong_book": 82,
    "wrong_chapter": 80,
    "single_became_range": 70,
    "not_found": 60,
    "other_mismatch": 50,
    "bad_expected_ref": 0,
}


def load_report(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def case_signature(case: dict) -> str:
    expected = str(case.get("expected_ref") or "")
    predicted = str(case.get("predicted_ref") or "")
    error_type = str(case.get("error_type") or "")
    pattern = str(case.get("pattern_key") or "")
    return f"{error_type}|{expected}|{predicted}|{pattern}"


def recommended_action(case: dict) -> str:
    error_type = str(case.get("error_type") or "")
    tags = set(case.get("tags") or [])
    if error_type == "bad_expected_ref":
        return "clean_manual_dataset"
    if "expected_range" in tags and "predicted_single" in tags:
        return "tighten_range_parsing_and_defer_single_publish"
    if error_type in {"wrong_range_start", "wrong_range_end", "wrong_verse_span", "range_collapsed_to_single"}:
        return "expand_range_patterns"
    if error_type == "wrong_book":
        return "improve_book_disambiguation_or_asr_normalization"
    if error_type == "wrong_chapter":
        return "improve_chapter_detection_and_number_fallback_rules"
    if error_type == "not_found":
        return "add_missing_asr_variant_or_context_join_rule"
    return "inspect_case_manually"


def case_score(case: dict) -> tuple[int, int, int, int]:
    error_type = str(case.get("error_type") or "")
    tags = set(case.get("tags") or [])
    priority = ERROR_PRIORITY.get(error_type, 10)
    range_bonus = 15 if "expected_range" in tags else 0
    named_book_bonus = 8 if "named_book_phrase" in tags else 0
    ordinal_bonus = 5 if "ordinal_words" in tags else 0
    return (
        priority + range_bonus + named_book_bonus + ordinal_bonus,
        len(tags),
        len(str(case.get("text") or "")),
        -int(case.get("line") or 0),
    )


def build_known_failures(report: dict, limit: int) -> dict:
    cases = [case for case in report.get("cases", []) if case.get("error_type") != "bad_expected_ref"]
    cases = sorted(cases, key=case_score, reverse=True)

    unique_cases: list[dict] = []
    seen_signatures: set[str] = set()
    for case in cases:
        signature = case_signature(case)
        if signature in seen_signatures:
            continue
        seen_signatures.add(signature)
        unique_cases.append(case)

    selected = unique_cases[:limit]
    by_action: dict[str, list[dict]] = defaultdict(list)
    by_error = Counter()
    for case in selected:
        action = recommended_action(case)
        by_action[action].append(case)
        by_error[str(case.get("error_type") or "")] += 1

    groups = []
    for action, action_cases in sorted(by_action.items(), key=lambda item: (-len(item[1]), item[0])):
        groups.append(
            {
                "action": action,
                "count": len(action_cases),
                "error_types": Counter(str(case.get("error_type") or "") for case in action_cases),
                "examples": [
                    {
                        "expected_ref": case.get("expected_ref"),
                        "predicted_ref": case.get("predicted_ref"),
                        "text": case.get("text"),
                        "source": case.get("source"),
                        "line": case.get("line"),
                        "tags": case.get("tags") or [],
                    }
                    for case in action_cases[:8]
                ],
            }
        )

    return {
        "summary": {
            "total_failures_in_report": len(report.get("cases", [])),
            "usable_failures": len(cases),
            "selected_failures": len(selected),
        },
        "error_counts": by_error,
        "groups": groups,
        "cases": selected,
    }


def render_markdown(backlog: dict) -> str:
    summary = backlog["summary"]
    lines = [
        "# Known Failures",
        "",
        f"- Total failures in report: {summary['total_failures_in_report']}",
        f"- Usable failures: {summary['usable_failures']}",
        f"- Selected failures: {summary['selected_failures']}",
        "",
    ]
    if backlog["error_counts"]:
        lines.append("## Error Counts")
        lines.append("")
        for error_type, count in backlog["error_counts"].most_common():
            lines.append(f"- `{error_type}`: {count}")
        lines.append("")

    for group in backlog["groups"]:
        lines.append(f"## {group['action']} ({group['count']})")
        lines.append("")
        for example in group["examples"]:
            lines.append(
                f"- `{example['expected_ref']}` -> `{example['predicted_ref']}` "
                f"at `{example['source']}:{example['line']}`"
            )
            lines.append(f"  - tags: {', '.join(example['tags']) if example['tags'] else '-'}")
            lines.append(f"  - {example['text']}")
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a prioritized backlog of known parser failures.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--markdown", default=str(DEFAULT_MARKDOWN))
    parser.add_argument("--limit", type=int, default=200)
    args = parser.parse_args()

    report = load_report(Path(args.input))
    backlog = build_known_failures(report, args.limit)
    Path(args.output).write_text(json.dumps(backlog, ensure_ascii=False, indent=2), encoding="utf-8")
    Path(args.markdown).write_text(render_markdown(backlog), encoding="utf-8")

    print(json.dumps(backlog["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
