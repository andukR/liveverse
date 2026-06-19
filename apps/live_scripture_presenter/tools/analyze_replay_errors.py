#!/usr/bin/env python3
"""Build a focused review report for replay errors and extra detections."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from bible_parser_core.verse_text_search import load_bible_index, normalize_quote_text, score_quote_match


DEFAULT_REPORT = Path(".cache/live_case_replay/replay_holdout_clean_v1.json")
DEFAULT_OUTPUT_JSON = Path(".cache/live_case_replay/replay_holdout_error_analysis.json")
DEFAULT_OUTPUT_MD = Path(".cache/live_case_replay/replay_holdout_error_analysis.md")
DEFAULT_BIBLE = (
    Path(__file__).resolve().parents[3]
    / "packages"
    / "bible_parser_core"
    / "src"
    / "bible_parser_core"
    / "data"
    / "rst.json"
)

REF_RE = re.compile(r"^\s*(.+?)\s+(\d+):(\d+)(?:-(\d+))?\s*$")


@dataclass(frozen=True)
class RefParts:
    book: str
    chapter: int
    start_verse: int
    end_verse: int


ORDINAL_NUMBERS = {
    "первый": "1",
    "первая": "1",
    "первую": "1",
    "первого": "1",
    "первой": "1",
    "второй": "2",
    "вторая": "2",
    "вторую": "2",
    "второго": "2",
    "третья": "3",
    "третью": "3",
    "третьей": "3",
    "третьего": "3",
    "четвертая": "4",
    "четвертую": "4",
    "четвертой": "4",
    "пятая": "5",
    "пятую": "5",
    "пятой": "5",
    "шестая": "6",
    "шестую": "6",
    "шестой": "6",
    "седьмая": "7",
    "седьмую": "7",
    "седьмой": "7",
    "восьмая": "8",
    "восьмую": "8",
    "восьмой": "8",
    "девятая": "9",
    "девятую": "9",
    "девятой": "9",
    "десятая": "10",
    "десятую": "10",
    "десятой": "10",
}


def load_report(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("results"), list):
        raise ValueError(f"Expected replay report with results list: {path}")
    return data


def normalize_text(value: object) -> str:
    if not isinstance(value, str):
        return ""
    value = value.casefold().replace("ё", "е")
    value = re.sub(r"[^0-9a-zа-я]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def normalized_tokens(value: object) -> set[str]:
    tokens = set(normalize_text(value).split())
    tokens.update(number for token, number in ORDINAL_NUMBERS.items() if token in tokens)
    return tokens


def normalize_ref(value: object) -> str | None:
    parts = parse_ref_parts(value)
    if parts is None:
        return None
    return f"{parts.book} {parts.chapter}:{parts.start_verse}-{parts.end_verse}"


def parse_ref_parts(value: object) -> RefParts | None:
    if not isinstance(value, str):
        return None
    match = REF_RE.match(value.strip())
    if not match:
        return None
    return RefParts(
        book=re.sub(r"\s+", " ", match.group(1).casefold().replace("ё", "е")).strip(),
        chapter=int(match.group(2)),
        start_verse=int(match.group(3)),
        end_verse=int(match.group(4) or match.group(3)),
    )


def ref_covers(candidate: RefParts, expected: RefParts) -> bool:
    return (
        candidate.book == expected.book
        and candidate.chapter == expected.chapter
        and candidate.start_verse <= expected.start_verse
        and candidate.end_verse >= expected.end_verse
    )


def normalized_ref_set(values: object) -> set[str]:
    if not isinstance(values, list):
        return set()
    return {ref for value in values if (ref := normalize_ref(value))}


def display_refs(values: object) -> list[str]:
    if not isinstance(values, list):
        return []
    refs = []
    for value in values:
        if isinstance(value, str) and value not in refs:
            refs.append(value)
    return refs


def compact(value: object, limit: int = 260) -> str:
    if not isinstance(value, str):
        return ""
    text = re.sub(r"\s+", " ", value).strip()
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def expected_tokens(expected_refs: list[str]) -> set[str]:
    tokens: set[str] = set()
    for ref in expected_refs:
        match = REF_RE.match(ref.strip())
        if not match:
            continue
        book = normalize_text(match.group(1))
        chapter = match.group(2)
        start_verse = match.group(3)
        end_verse = match.group(4)
        tokens.update(token for token in book.split() if token)
        tokens.add(chapter)
        tokens.add(start_verse)
        if end_verse:
            tokens.add(end_verse)
    return tokens


def expected_number_tokens(expected_refs: list[str]) -> set[str]:
    numbers: set[str] = set()
    for ref in expected_refs:
        match = REF_RE.match(ref.strip())
        if not match:
            continue
        numbers.add(match.group(2))
        numbers.add(match.group(3))
        if match.group(4):
            numbers.add(match.group(4))
    return numbers


def asr_expected_clues(result: dict[str, Any], expected_refs: list[str]) -> tuple[bool, bool]:
    tokens_in_text = normalized_tokens(result.get("asr_text"))
    if not tokens_in_text:
        return (False, False)
    book_tokens = expected_tokens(expected_refs) - expected_number_tokens(expected_refs)
    number_tokens = expected_number_tokens(expected_refs)
    book_hit = any(token in tokens_in_text for token in book_tokens)
    number_hits = {token for token in number_tokens if token in tokens_in_text}
    numbers_hit = len(number_hits) >= max(1, min(2, len(number_tokens)))
    return (book_hit, numbers_hit)


def asr_has_expected_clues(result: dict[str, Any], expected_refs: list[str]) -> bool:
    book_hit, numbers_hit = asr_expected_clues(result, expected_refs)
    if book_hit and numbers_hit:
        return True
    tokens = expected_tokens(expected_refs)
    if not tokens:
        return False
    hits = {token for token in tokens if token in normalized_tokens(result.get("asr_text"))}
    return len(hits) >= max(2, min(3, len(tokens)))


def extra_refs(result: dict[str, Any]) -> list[str]:
    expected = [ref for value in display_refs(result.get("expected_refs")) if (ref := parse_ref_parts(value))]
    extras = []
    for ref in display_refs(result.get("detected_refs")):
        detected = parse_ref_parts(ref)
        if detected and not any(ref_covers(detected, expected_ref) for expected_ref in expected):
            extras.append(ref)
    return extras


def missing_refs(result: dict[str, Any]) -> list[str]:
    detected = [ref for value in display_refs(result.get("detected_refs")) if (ref := parse_ref_parts(value))]
    missing = []
    for ref in display_refs(result.get("expected_refs")):
        expected = parse_ref_parts(ref)
        if expected and not any(ref_covers(candidate, expected) for candidate in detected):
            missing.append(ref)
    return missing


def verse_text_candidate_refs(result: dict[str, Any]) -> list[str]:
    candidates = result.get("verse_text_candidates")
    if not isinstance(candidates, list):
        return []
    refs = []
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        ref = candidate.get("ref")
        if isinstance(ref, str) and ref not in refs:
            refs.append(ref)
    return refs


def recoverable_by_verse_text(result: dict[str, Any], expected_refs: list[str]) -> bool:
    missing = normalized_ref_set(missing_refs(result))
    expected = missing or normalized_ref_set(expected_refs)
    candidates = normalized_ref_set(verse_text_candidate_refs(result))
    return bool(expected and candidates and expected & candidates)


def expected_quote_text_hits(
    result: dict[str, Any],
    bible_path: Path,
    max_window: int,
    min_score: float,
    min_quote_chars: int,
) -> list[dict[str, Any]]:
    asr_text = result.get("asr_text")
    if not isinstance(asr_text, str) or not asr_text.strip():
        return []
    expected_refs = display_refs(result.get("expected_refs"))
    if not expected_refs:
        return []

    asr_normalized = normalize_quote_text(asr_text)
    expected_normalized = {normalize_ref(ref): ref for ref in expected_refs if normalize_ref(ref)}
    hits: list[dict[str, Any]] = []
    for item in load_bible_index(bible_path, max_window=max_window):
        normalized_ref = normalize_ref(item.get("ref"))
        if normalized_ref not in expected_normalized:
            continue
        quote_normalized = item.get("norm") if isinstance(item.get("norm"), str) else ""
        if not quote_normalized:
            continue
        if len(quote_normalized) < min_quote_chars:
            continue
        score = 100.0 if quote_normalized in asr_normalized else score_quote_match(asr_normalized, quote_normalized)
        if score >= min_score:
            hits.append(
                {
                    "ref": expected_normalized[normalized_ref],
                    "score": round(score, 1),
                    "text": item.get("text"),
                }
            )
    hits.sort(key=lambda item: -item["score"])
    return hits


def classify_result(result: dict[str, Any]) -> str | None:
    status = result.get("status")
    expected = display_refs(result.get("expected_refs"))
    detected = display_refs(result.get("detected_refs"))
    missing = missing_refs(result)
    extras = extra_refs(result)

    if not missing and extras:
        return "matched_with_extra_refs"
    if not missing:
        return None
    if status != "mismatched":
        return None
    if recoverable_by_verse_text(result, expected):
        return "recoverable_by_verse_text"
    book_hit, numbers_hit = asr_expected_clues(result, expected)
    if not detected:
        return "ner_miss_or_parser_miss" if book_hit and numbers_hit else "asr_miss_or_bad_audio_window"
    if not result.get("detections") and detected:
        return "fallback_wrong_ref"
    if asr_has_expected_clues(result, expected):
        return "ner_or_parser_wrong_ref"
    if numbers_hit:
        return "context_resolver_or_asr_wrong_book"
    return "asr_miss_or_wrong_context"


def analyze_result(
    result: dict[str, Any],
    bible_path: Path,
    quote_search_window: int,
    quote_search_min_score: float,
    quote_search_min_quote_chars: int,
) -> dict[str, Any] | None:
    category = classify_result(result)
    if not category:
        return None
    detections = result.get("detections") if isinstance(result.get("detections"), list) else []
    return {
        "category": category,
        "status": result.get("status"),
        "expected_refs": display_refs(result.get("expected_refs")),
        "detected_refs": display_refs(result.get("detected_refs")),
        "missing_refs": missing_refs(result),
        "extra_refs": extra_refs(result),
        "source": result.get("source"),
        "line": result.get("line"),
        "video_id": result.get("video_id"),
        "start": result.get("start"),
        "segment": result.get("segment"),
        "asr_text": result.get("asr_text"),
        "verse_text_candidates": [
            {
                "ref": candidate.get("ref"),
                "score": candidate.get("score"),
                "text": candidate.get("text"),
                "window_text": candidate.get("window_text"),
            }
            for candidate in result.get("verse_text_candidates", [])
            if isinstance(candidate, dict)
        ],
        "expected_quote_text_hits": expected_quote_text_hits(
            result,
            bible_path=bible_path,
            max_window=quote_search_window,
            min_score=quote_search_min_score,
            min_quote_chars=quote_search_min_quote_chars,
        ),
        "detections": [
            {
                "text": detection.get("text"),
                "context": detection.get("context"),
                "normalized": detection.get("normalized"),
            }
            for detection in detections
            if isinstance(detection, dict)
        ],
    }


def markdown_report(payload: dict[str, Any]) -> str:
    lines = ["# Replay Error Analysis", "", "## Summary", ""]
    summary = payload["summary"]
    for name in ("cases_total", "items_to_review"):
        lines.append(f"- `{name}`: {summary[name]}")
    lines.extend(["", "## Categories", ""])
    for category, count in payload["categories"].items():
        lines.append(f"- `{category}`: {count}")

    lines.extend(["", "## Review Items", ""])
    for index, item in enumerate(payload["items"], start=1):
        expected = ", ".join(item["expected_refs"]) or "-"
        detected = ", ".join(item["detected_refs"]) or "-"
        missing = ", ".join(item["missing_refs"]) or "-"
        location = f"{item.get('source')}:{item.get('line')}"
        lines.extend(
            [
                f"### {index}. {item['category']}",
                "",
                f"- `location`: {location}",
                f"- `video`: {item.get('video_id')} start={item.get('start')}",
                f"- `segment`: {item.get('segment')}",
                f"- `expected`: {expected}",
                f"- `detected`: {detected}",
                f"- `missing_refs`: {missing}",
                f"- `extra_refs`: {', '.join(item['extra_refs']) or '-'}",
                f"- `asr`: {compact(item.get('asr_text'))}",
            ]
        )
        if item["detections"]:
            lines.append("- `detections`:")
            for detection in item["detections"][:3]:
                lines.append(f"  - {compact(detection.get('text'), 180)}")
        if item["expected_quote_text_hits"]:
            lines.append("- `expected_quote_text_hits`:")
            for hit in item["expected_quote_text_hits"][:3]:
                lines.append(f"  - {hit['ref']} score={hit['score']}: {compact(hit.get('text'), 180)}")
        if item["verse_text_candidates"]:
            lines.append("- `verse_text_candidates`:")
            for candidate in item["verse_text_candidates"][:3]:
                lines.append(
                    f"  - {candidate['ref']} score={candidate['score']}: "
                    f"{compact(candidate.get('window_text'), 180)}"
                )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze replay errors and matched results with extra refs.")
    parser.add_argument("--report", default=str(DEFAULT_REPORT), help="Replay report JSON to analyze.")
    parser.add_argument("--output-json", default=str(DEFAULT_OUTPUT_JSON), help="Path for machine-readable analysis.")
    parser.add_argument("--output-md", default=str(DEFAULT_OUTPUT_MD), help="Path for markdown analysis.")
    parser.add_argument("--quote-search-bible", default=str(DEFAULT_BIBLE), help="Bible JSON used for quote text search.")
    parser.add_argument("--quote-search-window", type=int, default=3, help="Search verse ranges up to this length.")
    parser.add_argument("--quote-search-min-score", type=float, default=50.0, help="Minimum quote-text hit score.")
    parser.add_argument(
        "--quote-search-min-quote-chars",
        type=int,
        default=30,
        help="Ignore very short verse texts in quote-text diagnostics.",
    )
    args = parser.parse_args()

    report = load_report(Path(args.report))
    bible_path = Path(args.quote_search_bible)
    items = [
        item
        for result in report["results"]
        if isinstance(result, dict)
        if (
            item := analyze_result(
                result,
                bible_path=bible_path,
                quote_search_window=args.quote_search_window,
                quote_search_min_score=args.quote_search_min_score,
                quote_search_min_quote_chars=args.quote_search_min_quote_chars,
            )
        )
    ]
    categories = dict(Counter(item["category"] for item in items))
    payload = {
        "summary": {
            "cases_total": len(report["results"]),
            "items_to_review": len(items),
        },
        "categories": categories,
        "items": items,
    }

    output_json = Path(args.output_json)
    output_md = Path(args.output_md)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    output_md.write_text(markdown_report(payload), encoding="utf-8")
    print(f"items_to_review={len(items)}")
    for category, count in categories.items():
        print(f"{category}={count}")
    print(f"output_json={output_json}")
    print(f"output_md={output_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
