#!/usr/bin/env python3
"""Build clean/quarantine training-data splits from the raw manual corpus."""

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
DEFAULT_CLEAN = EVAL_DATA_DIR / "spacy_train_clean.json"
DEFAULT_QUARANTINE = EVAL_DATA_DIR / "spacy_train_quarantine.json"
DEFAULT_REPORT_JSON = Path(".cache") / "clean_training_data_report.json"
DEFAULT_REPORT_MD = Path(".cache") / "clean_training_data_report.md"


REF_RE = re.compile(r"^\s*(.+?)\s+(\d+):(\d+)(?:-(\d+))?\s*$")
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


def load_json_list(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a JSON list")
    return data


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def normalize(value: str) -> str:
    return re.sub(r"\s+", " ", value.lower().replace("ё", "е")).strip()


def ref_is_parseable(value: object) -> bool:
    if not isinstance(value, str):
        return False
    return bool(REF_RE.match(value.strip()))


def entity_ranges(item: dict[str, Any]) -> list[tuple[int, int, str]]:
    ranges = []
    for entity in item.get("entities") or []:
        if isinstance(entity, list) and len(entity) >= 3:
            start, end, label = entity[:3]
            if isinstance(start, int) and isinstance(end, int) and isinstance(label, str):
                ranges.append((start, end, label))
    return ranges


def valid_entity_errors(item: dict[str, Any], max_span_chars: int) -> list[str]:
    errors = []
    text = str(item.get("text") or "")
    seen: list[tuple[int, int]] = []
    for entity in item.get("entities") or []:
        if not isinstance(entity, list) or len(entity) != 3:
            errors.append("bad_entity_shape")
            continue
        start, end, label = entity
        if label != "BIBLE_REF":
            errors.append("bad_entity_label")
        if not (isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= len(text)):
            errors.append("bad_entity_bounds")
            continue
        if end - start > max_span_chars:
            errors.append("span_too_long")
        if any(start < old_end and end > old_start for old_start, old_end in seen):
            errors.append("overlapping_entities")
        seen.append((start, end))
    return errors


def span_texts(item: dict[str, Any]) -> list[str]:
    text = str(item.get("text") or "")
    spans = []
    for start, end, label in entity_ranges(item):
        if label == "BIBLE_REF" and 0 <= start < end <= len(text):
            spans.append(text[start:end])
    return spans


def classify_span(span: str) -> str | None:
    normalized = normalize(span)
    if not normalized:
        return "empty_span"
    if parse_live_reference(span):
        return None
    has_book = bool(BOOKISH_RE.search(normalized))
    has_chapter = bool(CHAPTER_RE.search(normalized))
    has_verse = bool(VERSE_RE.search(normalized))
    has_digit = bool(DIGIT_RE.search(normalized))
    if has_book and not has_chapter and not has_verse and not has_digit:
        return "span_book_only"
    if not has_book and (has_chapter or has_verse or has_digit):
        return "span_chapter_or_verse_only"
    return "span_parse_failed"


def span_ref_errors(item: dict[str, Any]) -> list[str]:
    errors = []
    span_refs = item.get("span_refs") or []
    if not span_refs:
        return errors
    entity_keys = {(start, end, label) for start, end, label in entity_ranges(item)}
    for span in span_refs:
        if not isinstance(span, dict):
            errors.append("bad_span_ref_shape")
            continue
        key = (span.get("start"), span.get("end"), span.get("label"))
        if key not in entity_keys:
            errors.append("span_ref_without_matching_entity")
        if not ref_is_parseable(span.get("ref")):
            errors.append("bad_span_ref")
    return errors


def classify_item(item: dict[str, Any], max_span_chars: int, allow_contextual_spans: bool) -> tuple[str, list[str]]:
    reasons = []
    text = str(item.get("text") or "").strip()
    has_entities = bool(item.get("entities"))
    has_ref = bool(str(item.get("ref") or "").strip())

    if not text:
        return "quarantine", ["empty_text"]

    if item.get("kind") == "negative":
        if has_ref or has_entities:
            return "quarantine", ["negative_with_ref_or_entities"]
        return "clean", ["verified_negative"]

    if not has_entities and not has_ref:
        return "quarantine", ["unverified_negative"]

    if not has_entities:
        reasons.append("no_entities")
    if not ref_is_parseable(item.get("ref")):
        reasons.append("bad_or_missing_ref")

    reasons.extend(valid_entity_errors(item, max_span_chars))
    reasons.extend(span_ref_errors(item))

    for span in span_texts(item):
        span_issue = classify_span(span)
        if not span_issue:
            continue
        if allow_contextual_spans and span_issue == "span_chapter_or_verse_only":
            continue
        reasons.append(span_issue)

    if reasons:
        return "quarantine", sorted(set(reasons))
    return "clean", ["verified_positive"]


def preview(item: dict[str, Any], limit: int = 260) -> str:
    value = re.sub(r"\s+", " ", str(item.get("text") or "")).strip()
    return value if len(value) <= limit else value[: limit - 1].rstrip() + "..."


def quarantine_item(index: int, item: dict[str, Any], reasons: list[str]) -> dict[str, Any]:
    quarantined = dict(item)
    quarantined["_quarantine"] = {
        "raw_index": index,
        "reasons": reasons,
    }
    return quarantined


def build_clean_split(
    items: list[dict[str, Any]],
    max_span_chars: int,
    allow_contextual_spans: bool,
    max_examples: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    clean = []
    quarantine = []
    reason_counts: Counter[str] = Counter()
    clean_reasons: Counter[str] = Counter()
    examples: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for index, item in enumerate(items):
        bucket, reasons = classify_item(item, max_span_chars, allow_contextual_spans)
        if bucket == "clean":
            clean.append(item)
            clean_reasons.update(reasons)
            continue
        quarantine.append(quarantine_item(index, item, reasons))
        reason_counts.update(reasons)
        for reason in reasons:
            if len(examples[reason]) < max_examples:
                examples[reason].append(
                    {
                        "index": index,
                        "ref": item.get("ref"),
                        "source": item.get("source"),
                        "line": item.get("line"),
                        "spans": span_texts(item),
                        "text": preview(item),
                    }
                )

    report = {
        "summary": {
            "records_total": len(items),
            "clean": len(clean),
            "quarantine": len(quarantine),
            "clean_positive": clean_reasons.get("verified_positive", 0),
            "clean_negative": clean_reasons.get("verified_negative", 0),
        },
        "clean_reason_counts": dict(clean_reasons.most_common()),
        "quarantine_reason_counts": dict(reason_counts.most_common()),
        "examples": dict(examples),
    }
    return clean, quarantine, report


def render_markdown(report: dict[str, Any]) -> str:
    summary = report["summary"]
    lines = [
        "# Clean Training Data Report",
        "",
        f"- records_total: {summary['records_total']}",
        f"- clean: {summary['clean']}",
        f"- clean_positive: {summary['clean_positive']}",
        f"- clean_negative: {summary['clean_negative']}",
        f"- quarantine: {summary['quarantine']}",
        "",
        "## Clean Counts",
        "",
    ]
    for reason, count in report["clean_reason_counts"].items():
        lines.append(f"- {reason}: {count}")
    lines.extend(["", "## Quarantine Counts", ""])
    for reason, count in report["quarantine_reason_counts"].items():
        lines.append(f"- {reason}: {count}")
    lines.extend(["", "## Quarantine Examples", ""])
    for reason, examples in report["examples"].items():
        lines.append(f"### {reason}")
        lines.append("")
        for example in examples:
            lines.append(
                f"- index={example['index']} ref={example.get('ref')} "
                f"source={example.get('source')}:{example.get('line')}"
            )
            if example["spans"]:
                lines.append(f"  - spans: {' | '.join(example['spans'])}")
            lines.append(f"  - text: {example['text']}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Build clean/quarantine splits from raw manual NER data.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--clean-output", default=str(DEFAULT_CLEAN))
    parser.add_argument("--quarantine-output", default=str(DEFAULT_QUARANTINE))
    parser.add_argument("--report-json", default=str(DEFAULT_REPORT_JSON))
    parser.add_argument("--report-markdown", default=str(DEFAULT_REPORT_MD))
    parser.add_argument("--max-span-chars", type=int, default=220)
    parser.add_argument(
        "--allow-contextual-spans",
        action="store_true",
        help="Keep spans like 'third verse' as clean when the item ref is valid.",
    )
    parser.add_argument("--max-examples", type=int, default=8)
    args = parser.parse_args()

    clean, quarantine, report = build_clean_split(
        load_json_list(Path(args.input)),
        args.max_span_chars,
        args.allow_contextual_spans,
        args.max_examples,
    )
    write_json(Path(args.clean_output), clean)
    write_json(Path(args.quarantine_output), quarantine)
    write_json(Path(args.report_json), report)
    Path(args.report_markdown).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report_markdown).write_text(render_markdown(report), encoding="utf-8")

    for key, value in report["summary"].items():
        print(f"{key}={value}")
    print(f"clean={args.clean_output}")
    print(f"quarantine={args.quarantine_output}")
    print(f"report={args.report_markdown}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
