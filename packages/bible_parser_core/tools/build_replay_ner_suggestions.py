#!/usr/bin/env python3
"""Build NER annotation suggestions from replay misses."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from bible_parser_core.parser import parse_live_reference


CORE_ROOT = Path(__file__).resolve().parents[1]
EVAL_DATA_DIR = CORE_ROOT / "data" / "eval"
DEFAULT_ANALYSIS = Path(".cache") / "live_case_replay" / "replay_holdout_error_analysis.json"
DEFAULT_OUTPUT = EVAL_DATA_DIR / "spacy_train_replay_suggestions.json"
DEFAULT_EXISTING = EVAL_DATA_DIR / "spacy_train_suggestions.json"

TOKEN_RE = re.compile(r"\S+")
REF_RE = re.compile(r"^\s*(.+?)\s+(\d+):(\d+)(?:-(\d+))?\s*$")
REVIEW_CATEGORIES = {"ner_miss_or_parser_miss", "ner_or_parser_wrong_ref"}
REF_TRAILING_WORDS = {"стих", "стиха", "стихе", "стихи", "стихов"}


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def normalize_ref(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    match = REF_RE.match(value)
    if not match:
        return None
    book = re.sub(r"\s+", " ", match.group(1).casefold().replace("ё", "е")).strip()
    chapter = int(match.group(2))
    start_verse = int(match.group(3))
    end_verse = int(match.group(4) or match.group(3))
    return f"{book} {chapter}:{start_verse}-{end_verse}"


def token_spans(text: str) -> list[tuple[int, int]]:
    return [(match.start(), match.end()) for match in TOKEN_RE.finditer(text)]


def normalized_token(text: str) -> str:
    text = text.casefold().replace("ё", "е")
    text = re.sub(r"[^0-9a-zа-я]+", "", text)
    return text


def expand_ref_span(text: str, spans: list[tuple[int, int]], end_index: int) -> int:
    if end_index >= len(spans):
        end = spans[end_index - 1][1]
        return trim_trailing_punctuation(text, end)
    next_start, next_end = spans[end_index]
    next_token = normalized_token(text[next_start:next_end])
    if next_token in REF_TRAILING_WORDS:
        return trim_trailing_punctuation(text, next_end)
    return trim_trailing_punctuation(text, spans[end_index - 1][1])


def trim_trailing_punctuation(text: str, end: int) -> int:
    while end > 0 and text[end - 1] in ".,;:!?…":
        end -= 1
    return end


def existing_keys(paths: list[Path]) -> set[tuple[str, int | None, str]]:
    keys: set[tuple[str, int | None, str]] = set()
    for path in paths:
        if not path.exists():
            continue
        data = load_json(path)
        if not isinstance(data, list):
            continue
        for item in data:
            if not isinstance(item, dict):
                continue
            text = str(item.get("text") or "")
            source = str(item.get("source") or "")
            line = item.get("line") if isinstance(item.get("line"), int) else None
            for span in item.get("span_refs") or []:
                if isinstance(span, dict) and span.get("text"):
                    keys.add((source, line, str(span["text"]).casefold()))
            for entity in item.get("entities") or []:
                if not isinstance(entity, list) or len(entity) != 3:
                    continue
                start, end, _label = entity
                if isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= len(text):
                    keys.add((source, line, text[start:end].casefold()))
    return keys


def find_missing_spans(text: str, missing_refs: list[str], min_tokens: int, max_tokens: int) -> list[dict[str, Any]]:
    spans = token_spans(text)
    missing_by_ref = {normalize_ref(ref): ref for ref in missing_refs if normalize_ref(ref)}
    found: dict[str, dict[str, Any]] = {}
    for start_index in range(len(spans)):
        for end_index in range(start_index + min_tokens, min(len(spans), start_index + max_tokens) + 1):
            start = spans[start_index][0]
            end = spans[end_index - 1][1]
            candidate_text = text[start:end].strip()
            parsed = parse_live_reference(candidate_text)
            if parsed is None:
                continue
            normalized = normalize_ref(parsed.ref)
            if normalized not in missing_by_ref:
                continue
            end = expand_ref_span(text, spans, end_index)
            candidate_text = text[start:end].strip()
            old = found.get(normalized)
            candidate = {
                "start": start,
                "end": end,
                "label": "BIBLE_REF",
                "ref": parsed.ref,
                "text": candidate_text,
                "tokens": end_index - start_index,
            }
            if old is None or (candidate["tokens"], len(candidate["text"])) < (old["tokens"], len(old["text"])):
                found[normalized] = candidate
    return [
        {key: value for key, value in item.items() if key != "tokens"}
        for item in sorted(found.values(), key=lambda span: (span["start"], span["end"]))
    ]


def build_suggestion(item: dict[str, Any], spans: list[dict[str, Any]]) -> dict[str, Any]:
    text = str(item.get("asr_text") or "")
    return {
        "text": text,
        "entities": [[span["start"], span["end"], "BIBLE_REF"] for span in spans],
        "ref": spans[0]["ref"] if spans else None,
        "span_refs": spans,
        "source": item.get("source"),
        "line": item.get("line"),
        "video_id": item.get("video_id"),
        "start": item.get("start"),
        "confidence": 0.95,
        "needs_review": True,
        "reason": "replay_missing_ner_span",
        "suggested_by": "build_replay_ner_suggestions.py",
        "replay_category": item.get("category"),
        "replay_expected_refs": item.get("expected_refs") or [],
        "replay_detected_refs": item.get("detected_refs") or [],
        "replay_segment": item.get("segment"),
    }


def build_suggestions(args: argparse.Namespace) -> list[dict[str, Any]]:
    analysis = load_json(Path(args.analysis))
    if not isinstance(analysis, dict) or not isinstance(analysis.get("items"), list):
        raise ValueError(f"Expected replay error analysis with items list: {args.analysis}")

    existing = existing_keys([Path(args.output), Path(args.existing), Path(args.manual)])
    suggestions = []
    seen = set(existing)
    categories = {item.strip() for item in args.categories.split(",") if item.strip()}
    if not categories:
        categories = REVIEW_CATEGORIES
    for item in analysis["items"]:
        if not isinstance(item, dict):
            continue
        if str(item.get("category") or "") not in categories:
            continue
        text = str(item.get("asr_text") or "")
        missing_refs = [str(ref) for ref in item.get("missing_refs") or []]
        if not text.strip() or not missing_refs:
            continue
        spans = find_missing_spans(text, missing_refs, args.min_tokens, args.max_tokens)
        if not spans:
            continue
        source = str(item.get("source") or "")
        line = item.get("line") if isinstance(item.get("line"), int) else None
        new_spans = [span for span in spans if (source, line, span["text"].casefold()) not in seen]
        if not new_spans:
            continue
        for span in new_spans:
            seen.add((source, line, span["text"].casefold()))
        suggestions.append(build_suggestion(item, new_spans))
    return suggestions


def main() -> int:
    parser = argparse.ArgumentParser(description="Build NER suggestions from replay error analysis.")
    parser.add_argument("--analysis", default=str(DEFAULT_ANALYSIS))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--existing", default=str(DEFAULT_EXISTING))
    parser.add_argument("--manual", default=str(EVAL_DATA_DIR / "spacy_train_manual.json"))
    parser.add_argument("--categories", default=",".join(sorted(REVIEW_CATEGORIES)))
    parser.add_argument("--min-tokens", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=10)
    args = parser.parse_args()

    suggestions = build_suggestions(args)
    write_json(Path(args.output), suggestions)
    print(f"suggestions={len(suggestions)}")
    print(f"output={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
