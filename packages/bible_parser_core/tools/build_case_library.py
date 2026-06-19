#!/usr/bin/env python3
"""Build a case library from manually annotated Bible reference fragments."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from bible_parser_core.parser import normalize_text, parse_live_reference


CORE_ROOT = Path(__file__).resolve().parents[1]
EVAL_DATA_DIR = CORE_ROOT / "data" / "eval"

DEFAULT_INPUT = EVAL_DATA_DIR / "spacy_train_manual.json"
DEFAULT_OUTPUT = Path("case_library_report.json")
DEFAULT_TEXT_OUTPUT = Path("case_library_report.md")


@dataclass(frozen=True)
class RefParts:
    book: str
    chapter: int
    start_verse: int
    end_verse: int


def parse_ref_parts(ref: str) -> RefParts | None:
    match = re.match(r"^\s*(.+?)\s+(\d+):(\d+)(?:-(\d+))?\s*$", ref)
    if not match:
        return None
    book = match.group(1).strip()
    chapter = int(match.group(2))
    start_verse = int(match.group(3))
    end_verse = int(match.group(4) or match.group(3))
    return RefParts(book=book, chapter=chapter, start_verse=start_verse, end_verse=end_verse)


def error_type(expected: RefParts | None, predicted: RefParts | None) -> str:
    if expected is None:
        return "bad_expected_ref"
    if predicted is None:
        return "not_found"
    if expected == predicted:
        return "exact_match"
    if expected.book != predicted.book:
        return "wrong_book"
    if expected.chapter != predicted.chapter:
        return "wrong_chapter"
    if expected.start_verse == predicted.start_verse and expected.end_verse != predicted.end_verse:
        return "wrong_range_end"
    if expected.start_verse != predicted.start_verse and expected.end_verse == predicted.end_verse:
        return "wrong_range_start"
    if expected.start_verse != predicted.start_verse and expected.end_verse != predicted.end_verse:
        expected_is_range = expected.end_verse > expected.start_verse
        predicted_is_range = predicted.end_verse > predicted.start_verse
        if expected_is_range and not predicted_is_range:
            return "range_collapsed_to_single"
        if not expected_is_range and predicted_is_range:
            return "single_became_range"
        return "wrong_verse_span"
    return "other_mismatch"


def contains_range_language(text: str) -> bool:
    normalized = normalize_text(text)
    patterns = (
        r"\bс\s+\d+\s+по\s+\d+\b",
        r"\b\d+\s*-\s*\d+\s+стих\b",
        r"\b\d+\s+и\s+\d+\s+стих\b",
        r"\bс\s+(?:перв\w+|втор\w+|трет\w+|четверт\w+|пят\w+)\s+по\b",
        r"\bпо\s+(?:перв\w+|втор\w+|трет\w+|четверт\w+|пят\w+)\s+стих\w*\b",
    )
    return any(re.search(pattern, normalized) for pattern in patterns)


def issue_tags(text: str, expected: RefParts | None, predicted: RefParts | None) -> list[str]:
    normalized = normalize_text(text)
    tags: list[str] = []
    if contains_range_language(text):
        tags.append("range_language")
    if expected and expected.end_verse > expected.start_verse:
        tags.append("expected_range")
    if predicted and predicted.end_verse == predicted.start_verse:
        tags.append("predicted_single")
    if re.search(r"\b(книга|послание|евангелие|пророка)\b", normalized):
        tags.append("named_book_phrase")
    if re.search(r"\b(?:перв|втор|трет|четверт|пят)\w+\b", normalized):
        tags.append("ordinal_words")
    if re.search(r"\b\d+\s*:\s*\d+(?:\s*-\s*\d+)?\b", text):
        tags.append("colon_format")
    return tags


def normalize_pattern(text: str) -> str:
    normalized = normalize_text(text)
    normalized = re.sub(r"\b\d+\b", "<N>", normalized)
    return normalized


def load_annotations(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a JSON list")
    return data


def summarize_examples(cases: list[dict], limit: int = 5) -> list[dict]:
    examples = []
    for case in cases[:limit]:
        examples.append(
            {
                "ref": case["expected_ref"],
                "predicted_ref": case["predicted_ref"],
                "source": case["source"],
                "line": case["line"],
                "text": case["text"],
            }
        )
    return examples


def build_case_library(records: list[dict]) -> dict:
    cases: list[dict] = []
    exact = 0
    bad_expected = 0
    by_error: dict[str, list[dict]] = defaultdict(list)
    by_pattern: dict[str, list[dict]] = defaultdict(list)
    by_book_pair: Counter[tuple[str, str]] = Counter()

    for item in records:
        text = str(item.get("text") or "").strip()
        expected_ref = str(item.get("ref") or "").strip()
        source = str(item.get("source") or "")
        line = int(item.get("line") or 0)
        if not text or not expected_ref:
            continue
        expected = parse_ref_parts(expected_ref)
        predicted = parse_live_reference(text)
        predicted_ref = predicted.ref if predicted else None
        predicted_parts = parse_ref_parts(predicted_ref) if predicted_ref else None
        kind = error_type(expected, predicted_parts)
        if kind == "exact_match":
            exact += 1
            continue
        if kind == "bad_expected_ref":
            bad_expected += 1
        case = {
            "error_type": kind,
            "expected_ref": expected_ref,
            "predicted_ref": predicted_ref,
            "source": source,
            "line": line,
            "text": text,
            "normalized_text": normalize_text(text),
            "pattern_key": normalize_pattern(text),
            "tags": issue_tags(text, expected, predicted_parts),
        }
        cases.append(case)
        by_error[kind].append(case)
        by_pattern[case["pattern_key"]].append(case)
        if expected and predicted_parts:
            by_book_pair[(expected.book, predicted_parts.book)] += 1

    total = exact + len(cases)
    grouped_patterns = []
    for pattern, pattern_cases in sorted(by_pattern.items(), key=lambda item: (-len(item[1]), item[0])):
        if len(pattern_cases) < 2:
            continue
        grouped_patterns.append(
            {
                "pattern": pattern,
                "count": len(pattern_cases),
                "error_types": Counter(case["error_type"] for case in pattern_cases),
                "examples": summarize_examples(pattern_cases, limit=3),
            }
        )

    error_groups = []
    for kind, group_cases in sorted(by_error.items(), key=lambda item: (-len(item[1]), item[0])):
        error_groups.append(
            {
                "error_type": kind,
                "count": len(group_cases),
                "examples": summarize_examples(group_cases, limit=5),
            }
        )

    book_confusions = [
        {"expected_book": expected, "predicted_book": predicted, "count": count}
        for (expected, predicted), count in by_book_pair.most_common(20)
        if expected != predicted
    ]

    return {
        "summary": {
            "records_total": total,
            "exact_matches": exact,
            "mismatches": len(cases),
            "accuracy": round(exact / total, 4) if total else 0.0,
            "bad_expected_refs": bad_expected,
        },
        "error_groups": error_groups,
        "pattern_groups": grouped_patterns,
        "book_confusions": book_confusions,
        "cases": cases,
    }


def render_markdown(report: dict) -> str:
    summary = report["summary"]
    lines = [
        "# Case Library Report",
        "",
        f"- Records: {summary['records_total']}",
        f"- Exact matches: {summary['exact_matches']}",
        f"- Mismatches: {summary['mismatches']}",
        f"- Accuracy: {summary['accuracy']:.2%}",
        "",
        "## Error Groups",
        "",
    ]
    for group in report["error_groups"]:
        lines.append(f"### {group['error_type']} ({group['count']})")
        lines.append("")
        for example in group["examples"]:
            lines.append(f"- `{example['ref']}` -> `{example['predicted_ref']}`")
            lines.append(f"  - `{example['source']}:{example['line']}`")
            lines.append(f"  - {example['text']}")
        lines.append("")

    if report["pattern_groups"]:
        lines.append("## Repeated Patterns")
        lines.append("")
        for group in report["pattern_groups"][:20]:
            lines.append(f"### `{group['pattern']}` ({group['count']})")
            lines.append("")
            for example in group["examples"]:
                lines.append(f"- `{example['ref']}` -> `{example['predicted_ref']}`")
                lines.append(f"  - {example['text']}")
            lines.append("")

    if report["book_confusions"]:
        lines.append("## Book Confusions")
        lines.append("")
        for item in report["book_confusions"]:
            lines.append(f"- `{item['expected_book']}` -> `{item['predicted_book']}`: {item['count']}")
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a reusable case library from annotated Bible-reference fragments.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--markdown", default=str(DEFAULT_TEXT_OUTPUT))
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    markdown_path = Path(args.markdown)

    records = load_annotations(input_path)
    report = build_case_library(records)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    markdown_path.write_text(render_markdown(report), encoding="utf-8")

    print(f"Input: {input_path}")
    print(f"JSON report: {output_path}")
    print(f"Markdown report: {markdown_path}")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
