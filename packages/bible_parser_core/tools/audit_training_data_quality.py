#!/usr/bin/env python3
"""Audit manual NER training data for incomplete Bible-reference annotations."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from bible_parser_core.parser import parse_live_reference


CORE_ROOT = Path(__file__).resolve().parents[1]
EVAL_DATA_DIR = CORE_ROOT / "data" / "eval"
DEFAULT_INPUT = EVAL_DATA_DIR / "spacy_train_manual.json"
DEFAULT_JSON = Path(".cache") / "training_data_quality_report.json"
DEFAULT_MD = Path(".cache") / "training_data_quality_report.md"


BOOKISH_RE = re.compile(
    r"\b(книга|книг|евангел|послание|псал|пророк|"
    r"быт|исход|левит|числ|второзак|навин|суд|руф|царств|"
    r"ездр|неем|есф|иов|притч|еккл|песн|исай|иерем|"
    r"иезек|дани|осия|иоил|амос|авд|ион|мих|наум|"
    r"аввак|софон|агг|захар|малах|матф|марк|лук|иоан|"
    r"деян|рим|коринф|галат|ефес|филип|колос|фесс|тимоф|"
    r"тит|филим|евре|иаков|петр|петра|иуд|откров)\w*\b",
    re.IGNORECASE,
)
CHAPTER_RE = re.compile(r"\bглав\w*\b", re.IGNORECASE)
VERSE_RE = re.compile(r"\bстих\w*\b", re.IGNORECASE)
DIGIT_RE = re.compile(r"\d")


def load_items(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a JSON list")
    return data


def normalize(value: str) -> str:
    return re.sub(r"\s+", " ", value.lower().replace("ё", "е")).strip()


def span_texts(item: dict[str, Any]) -> list[str]:
    text = str(item.get("text") or "")
    spans = []
    for entity in item.get("entities") or []:
        if not isinstance(entity, list | tuple) or len(entity) < 3:
            continue
        start, end, label = entity[:3]
        if label != "BIBLE_REF":
            continue
        if isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= len(text):
            spans.append(text[start:end])
    return spans


def classify_span(span: str) -> str | None:
    normalized = normalize(span)
    if not normalized:
        return "empty_span"
    has_book = bool(BOOKISH_RE.search(normalized))
    has_chapter = bool(CHAPTER_RE.search(normalized))
    has_verse = bool(VERSE_RE.search(normalized))
    has_digit = bool(DIGIT_RE.search(normalized))
    parsed = parse_live_reference(span)
    if parsed:
        return None
    if has_book and not has_chapter and not has_verse and not has_digit:
        return "span_book_only"
    if not has_book and (has_chapter or has_verse or has_digit):
        return "span_chapter_or_verse_only"
    return "span_parse_failed"


def classify_item(index: int, item: dict[str, Any]) -> list[str]:
    categories = []
    spans = span_texts(item)
    if not spans:
        categories.append("no_entities")
    if not str(item.get("ref") or "").strip():
        categories.append("empty_ref")

    for span in spans:
        category = classify_span(span)
        if category:
            categories.append(category)

    return sorted(set(categories))


def audit(items: list[dict[str, Any]], max_examples: int) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    bad_indexes = []

    for index, item in enumerate(items):
        categories = classify_item(index, item)
        if categories:
            bad_indexes.append(index)
        for category in categories:
            counts[category] += 1
            if len(examples[category]) < max_examples:
                examples[category].append(
                    {
                        "index": index,
                        "ref": item.get("ref"),
                        "source": item.get("source"),
                        "line": item.get("line"),
                        "spans": span_texts(item),
                        "text_preview": re.sub(r"\s+", " ", str(item.get("text") or "")).strip()[:320],
                    }
                )

    return {
        "records_total": len(items),
        "records_with_issues": len(bad_indexes),
        "counts": dict(counts.most_common()),
        "examples": dict(examples),
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Training Data Quality Report",
        "",
        f"- records_total: {report['records_total']}",
        f"- records_with_issues: {report['records_with_issues']}",
        "",
        "## Counts",
        "",
    ]
    for category, count in report["counts"].items():
        lines.append(f"- {category}: {count}")

    lines.append("")
    lines.append("## Examples")
    lines.append("")
    for category, examples in report["examples"].items():
        lines.append(f"### {category}")
        lines.append("")
        for example in examples:
            lines.append(f"- index={example['index']} ref={example.get('ref')} source={example.get('source')}:{example.get('line')}")
            if example["spans"]:
                for span in example["spans"]:
                    lines.append(f"  - span: `{span}`")
            lines.append(f"  - text: {example['text_preview']}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit manual spaCy NER training data quality.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--json-output", default=str(DEFAULT_JSON))
    parser.add_argument("--markdown-output", default=str(DEFAULT_MD))
    parser.add_argument("--max-examples", type=int, default=8)
    args = parser.parse_args()

    input_path = Path(args.input)
    report = audit(load_items(input_path), args.max_examples)

    json_path = Path(args.json_output)
    markdown_path = Path(args.markdown_output)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    markdown_path.write_text(render_markdown(report), encoding="utf-8")

    print(f"records_total={report['records_total']}")
    print(f"records_with_issues={report['records_with_issues']}")
    for category, count in report["counts"].items():
        print(f"{category}={count}")
    print(f"json={json_path}")
    print(f"markdown={markdown_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
