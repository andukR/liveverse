#!/usr/bin/env python3
"""Analyze live ASR logs for likely Bible-book name distortions."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from bible_parser_core.book_aliases import books_data


DEFAULT_LOG_DIR = Path(".cache") / "live_scripture_presenter"
DEFAULT_JSON = Path(".cache") / "live_scripture_presenter" / "asr_book_error_report.json"
DEFAULT_MD = Path(".cache") / "live_scripture_presenter" / "asr_book_error_report.md"

TOKEN_RE = re.compile(r"[а-яёА-ЯЁ]+")
CUE_PREFIXES = (
    "глав",
    "стих",
    "псал",
    "посл",
    "евангел",
    "книг",
    "пророк",
)
STOPWORDS = {
    "если",
    "или",
    "мы",
    "вы",
    "они",
    "она",
    "оно",
    "это",
    "там",
    "тут",
    "вот",
    "как",
    "что",
    "чтобы",
    "который",
    "которые",
    "когда",
    "будем",
    "будет",
    "давайте",
    "прочитаем",
    "откроем",
    "сейчас",
    "сегодня",
    "написано",
    "сказано",
    "итак",
    "время",
    "рука",
}


@dataclass(frozen=True)
class Token:
    text: str
    index: int


def normalize(value: str) -> str:
    return value.lower().replace("ё", "е").strip()


def tokenize(text: str) -> list[Token]:
    return [Token(normalize(match.group(0)), index) for index, match in enumerate(TOKEN_RE.finditer(text))]


def load_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def live_log_paths(log_dir: Path) -> list[Path]:
    paths = sorted((log_dir / "runs").glob("*/last_run.json"))
    if not paths and (log_dir / "last_run.json").exists():
        paths = [log_dir / "last_run.json"]
    return paths


def book_variants() -> tuple[dict[str, str], set[str]]:
    variant_to_book: dict[str, str] = {}
    exact_tokens: set[str] = set()
    for book, aliases in books_data:
        values = [book, *aliases]
        for value in values:
            words = [normalize(token) for token in TOKEN_RE.findall(value)]
            if not words:
                continue
            normalized_value = " ".join(words)
            variant_to_book[normalized_value] = book
            for word in words:
                exact_tokens.add(word)
    return variant_to_book, exact_tokens


def has_nearby_reference_cue(tokens: list[Token], index: int, window: int) -> bool:
    start = max(0, index - window)
    end = min(len(tokens), index + window + 1)
    for token in tokens[start:end]:
        if token.text.isdigit():
            return True
        if any(token.text.startswith(prefix) for prefix in CUE_PREFIXES):
            return True
    return False


def best_book_match(token: str, variants: dict[str, str], exact_tokens: set[str], min_score: float) -> tuple[str, str, float] | None:
    if len(token) < 4 or token in STOPWORDS or token in exact_tokens:
        return None
    best_variant = ""
    best_book = ""
    best_score = 0.0
    for variant, book in variants.items():
        if " " in variant:
            continue
        if abs(len(token) - len(variant)) > 5:
            continue
        score = SequenceMatcher(None, token, variant).ratio()
        if score > best_score:
            best_variant = variant
            best_book = book
            best_score = score
    if best_score < min_score:
        return None
    return best_book, best_variant, best_score


def analyze_logs(log_dir: Path, min_score: float, cue_window: int) -> dict[str, Any]:
    variants, exact_tokens = book_variants()
    counts: Counter[tuple[str, str, str]] = Counter()
    examples: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    overlap_summary: dict[str, dict[str, int]] = defaultdict(lambda: {"logs": 0, "chunks": 0, "detections": 0, "dedup_chunks": 0})
    log_count = 0
    chunk_count = 0

    for path in live_log_paths(log_dir):
        data = load_json(path)
        if not data:
            continue
        log_count += 1
        args = data.get("args") if isinstance(data.get("args"), dict) else {}
        overlap_key = str(args.get("asr_overlap_seconds", "?"))
        overlap_summary[overlap_key]["logs"] += 1
        overlap_summary[overlap_key]["detections"] += len(data.get("detections") or [])
        for chunk in data.get("chunks") or []:
            if not isinstance(chunk, dict):
                continue
            text = str(chunk.get("raw_text") or chunk.get("text") or "")
            tokens = tokenize(text)
            if not tokens:
                continue
            chunk_count += 1
            overlap_summary[overlap_key]["chunks"] += 1
            if int(chunk.get("dedup_overlap_words") or 0) > 0:
                overlap_summary[overlap_key]["dedup_chunks"] += 1
            for token in tokens:
                if not has_nearby_reference_cue(tokens, token.index, cue_window):
                    continue
                match = best_book_match(token.text, variants, exact_tokens, min_score)
                if not match:
                    continue
                book, matched_variant, score = match
                key = (token.text, book, matched_variant)
                counts[key] += 1
                if len(examples[key]) < 5:
                    examples[key].append(
                        {
                            "log": str(path),
                            "chunk": chunk.get("index"),
                            "score": round(score, 3),
                            "text_preview": re.sub(r"\s+", " ", text).strip()[:260],
                        }
                    )

    items = [
        {
            "asr_token": token,
            "likely_book": book,
            "matched_variant": matched_variant,
            "count": count,
            "examples": examples[(token, book, matched_variant)],
        }
        for (token, book, matched_variant), count in counts.most_common()
    ]
    by_book = Counter()
    for item in items:
        by_book[item["likely_book"]] += int(item["count"])

    return {
        "log_dir": str(log_dir),
        "logs_analyzed": log_count,
        "chunks_analyzed": chunk_count,
        "min_score": min_score,
        "cue_window": cue_window,
        "overlap_summary": dict(sorted(overlap_summary.items())),
        "likely_distortions": items,
        "by_book": dict(by_book.most_common()),
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Live ASR Book Error Report",
        "",
        f"- logs_analyzed: {report['logs_analyzed']}",
        f"- chunks_analyzed: {report['chunks_analyzed']}",
        f"- min_score: {report['min_score']}",
        "",
        "## Overlap Summary",
        "",
        "| overlap_seconds | logs | chunks | detections | dedup_chunks |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for overlap, item in report["overlap_summary"].items():
        lines.append(
            f"| {overlap} | {item['logs']} | {item['chunks']} | "
            f"{item['detections']} | {item['dedup_chunks']} |"
        )

    lines.extend([
        "",
        "## Books",
        "",
    ])
    for book, count in report["by_book"].items():
        lines.append(f"- {book}: {count}")

    lines.extend(["", "## Likely Distortions", ""])
    for item in report["likely_distortions"][:80]:
        lines.append(
            f"### `{item['asr_token']}` -> {item['likely_book']} "
            f"(variant `{item['matched_variant']}`, count={item['count']})"
        )
        lines.append("")
        for example in item["examples"]:
            lines.append(f"- log: `{example['log']}` chunk={example['chunk']} score={example['score']}")
            lines.append(f"  text: {example['text_preview']}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze live logs for likely ASR distortions of Bible book names.")
    parser.add_argument("--log-dir", default=str(DEFAULT_LOG_DIR))
    parser.add_argument("--output-json", default=str(DEFAULT_JSON))
    parser.add_argument("--output-md", default=str(DEFAULT_MD))
    parser.add_argument("--min-score", type=float, default=0.72)
    parser.add_argument("--cue-window", type=int, default=5)
    args = parser.parse_args()

    report = analyze_logs(Path(args.log_dir), args.min_score, args.cue_window)
    output_json = Path(args.output_json)
    output_md = Path(args.output_md)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    output_md.write_text(render_markdown(report), encoding="utf-8")

    print(f"logs_analyzed={report['logs_analyzed']}")
    print(f"chunks_analyzed={report['chunks_analyzed']}")
    for book, count in list(report["by_book"].items())[:12]:
        print(f"{book}={count}")
    print(f"output_json={output_json}")
    print(f"output_md={output_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
