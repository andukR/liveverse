#!/usr/bin/env python3
"""Build a non-destructive sample of annotated cases for live audio replay."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


CORE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = CORE_ROOT.parents[1]
EVAL_DATA_DIR = CORE_ROOT / "data" / "eval"
TOOLS_DIR = Path(__file__).resolve().parent
LEGACY_TRANSCRIPTS_DIR = PROJECT_ROOT.parent / "bible_parser_cli" / "transcripts" / "2024-2025"
DEFAULT_TRANSCRIPTS_DIR = LEGACY_TRANSCRIPTS_DIR if LEGACY_TRANSCRIPTS_DIR.exists() else Path("transcripts/2024-2025")

DEFAULT_INPUT = EVAL_DATA_DIR / "spacy_train_manual.json"
DEFAULT_OUTPUT = Path(".cache") / "live_case_replay" / "suspicious_cases.json"
DEFAULT_MARKDOWN = Path(".cache") / "live_case_replay" / "suspicious_cases.md"


REF_RE = re.compile(r"^\s*(.+?)\s+(\d+):(\d+)(?:-(\d+))?\s*$")


def load_json_list(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a JSON list")
    return data


def normalize_source_path(value: object) -> str:
    if not isinstance(value, str) or not value:
        return ""
    return Path(value).name


def is_ref_like(value: object) -> bool:
    if not isinstance(value, str):
        return False
    return bool(REF_RE.match(value.strip()))


def span_texts(item: dict[str, Any]) -> list[str]:
    text = str(item.get("text") or "")
    spans = []
    for entity in item.get("entities") or []:
        if not isinstance(entity, list) or len(entity) < 3:
            continue
        start, end, label = entity[:3]
        if label != "BIBLE_REF":
            continue
        if isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= len(text):
            spans.append(text[start:end])
    return spans


def transcript_path_for_item(item: dict[str, Any], transcripts_dir: Path) -> Path | None:
    source_file = normalize_source_path(item.get("source"))
    if not source_file:
        return None
    direct = transcripts_dir / source_file
    if direct.exists():
        return direct
    matches = sorted(transcripts_dir.rglob(source_file)) if transcripts_dir.exists() else []
    return matches[0] if matches else None


def timestamp_status(item: dict[str, Any], transcripts_dir: Path) -> str:
    if isinstance(item.get("start"), int | float):
        return "has_start"
    transcript_path = transcript_path_for_item(item, transcripts_dir)
    if transcript_path and transcript_path.with_suffix(".srt").exists():
        return "has_srt_sidecar"
    video_id = item.get("video_id")
    if isinstance(video_id, str) and (Path(".cache") / "whisper_runs" / video_id).exists():
        return "has_whisper_cache"
    return "missing"


def expected_refs(item: dict[str, Any]) -> list[str]:
    refs = []
    for span in item.get("span_refs") or []:
        if isinstance(span, dict) and is_ref_like(span.get("ref")):
            refs.append(str(span["ref"]).strip())
    if not refs and is_ref_like(item.get("ref")):
        refs.append(str(item["ref"]).strip())
    return sorted(set(refs))


def is_negative(item: dict[str, Any]) -> bool:
    if item.get("kind") == "negative":
        return True
    has_ref = bool(str(item.get("ref") or "").strip())
    has_entities = bool(item.get("entities"))
    return not has_ref and not has_entities


def classify_item(item: dict[str, Any]) -> tuple[str, list[str]]:
    reasons = []
    if is_negative(item):
        return "negative", ["negative_or_empty_ref_no_entities"]

    refs = expected_refs(item)
    if not refs:
        reasons.append("missing_expected_ref")
    if not item.get("entities"):
        reasons.append("no_entities")
    if item.get("video_id") is None:
        reasons.append("missing_video_id")
    if item.get("start") is None:
        reasons.append("missing_start")

    if reasons:
        return "suspicious", reasons
    return "usable", ["complete_positive_case"]


def case_record(index: int, item: dict[str, Any], category: str, reasons: list[str], transcripts_dir: Path) -> dict[str, Any]:
    text = re.sub(r"\s+", " ", str(item.get("text") or "")).strip()
    return {
        "index": index,
        "category": category,
        "reasons": reasons,
        "expected_refs": expected_refs(item),
        "ref": item.get("ref"),
        "source": item.get("source"),
        "source_file": normalize_source_path(item.get("source")),
        "line": item.get("line"),
        "cluster_lines": item.get("cluster_lines"),
        "video_id": item.get("video_id"),
        "start": item.get("start"),
        "timestamp_status": timestamp_status(item, transcripts_dir),
        "entities": item.get("entities") or [],
        "span_refs": item.get("span_refs") or [],
        "spans": span_texts(item),
        "text": text,
    }


def select_replay_cases(cases: list[dict[str, Any]], limit: int, require_start: bool) -> list[dict[str, Any]]:
    candidates = [
        case
        for case in cases
        if case["category"] in {"usable", "suspicious"}
        and case["expected_refs"]
        and case.get("video_id")
        and (not require_start or case.get("start") is not None)
    ]
    candidates = sorted(
        candidates,
        key=lambda case: (
            case["category"] != "suspicious",
            case.get("timestamp_status") == "missing",
            "missing_start" not in case["reasons"],
            normalize_source_path(case.get("source")),
            int(case.get("line") or 0),
        ),
    )
    return candidates[:limit] if limit else candidates


def build_report(items: list[dict[str, Any]], replay_limit: int, require_start: bool, transcripts_dir: Path) -> dict[str, Any]:
    cases = []
    counts = Counter()
    reasons = Counter()
    by_source: dict[str, Counter[str]] = defaultdict(Counter)

    for index, item in enumerate(items):
        category, item_reasons = classify_item(item)
        record = case_record(index, item, category, item_reasons, transcripts_dir)
        cases.append(record)
        counts[category] += 1
        reasons.update(item_reasons)
        by_source[record["source_file"]][category] += 1

    replay_cases = select_replay_cases(cases, replay_limit, require_start)
    return {
        "summary": {
            "records_total": len(items),
            "negative": counts["negative"],
            "usable": counts["usable"],
            "suspicious": counts["suspicious"],
            "replay_cases": len(replay_cases),
        },
        "reason_counts": dict(reasons.most_common()),
        "source_counts": {
            source: dict(counter)
            for source, counter in sorted(by_source.items())
            if source
        },
        "replay_cases": replay_cases,
        "cases": cases,
    }


def render_markdown(report: dict[str, Any], max_examples: int) -> str:
    summary = report["summary"]
    lines = [
        "# Live Replay Case Sample",
        "",
        f"- records_total: {summary['records_total']}",
        f"- negative_excluded: {summary['negative']}",
        f"- usable_complete_positive: {summary['usable']}",
        f"- suspicious_positive_or_incomplete: {summary['suspicious']}",
        f"- replay_cases_selected: {summary['replay_cases']}",
        "",
        "## Reasons",
        "",
    ]
    for reason, count in report["reason_counts"].items():
        lines.append(f"- {reason}: {count}")

    lines.extend(["", "## Replay Cases", ""])
    for case in report["replay_cases"][:max_examples]:
        expected = ", ".join(case["expected_refs"]) or "-"
        start = case.get("start")
        start_text = f"{float(start):.3f}" if isinstance(start, int | float) else "no-ts"
        lines.append(
            f"- index={case['index']} expected={expected} "
            f"source={case.get('source')}:{case.get('line')} video={case.get('video_id')} start={start_text}"
        )
        lines.append(
            f"  - category={case['category']} reasons={', '.join(case['reasons'])} "
            f"timestamp={case.get('timestamp_status')}"
        )
        if case.get("spans"):
            lines.append(f"  - spans: {' | '.join(case['spans'])}")
        lines.append(f"  - text: {case['text'][:260]}")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a replay sample from manual annotations.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--markdown", default=str(DEFAULT_MARKDOWN))
    parser.add_argument("--transcripts-dir", default=str(DEFAULT_TRANSCRIPTS_DIR))
    parser.add_argument("--replay-limit", type=int, default=200)
    parser.add_argument(
        "--require-start",
        action="store_true",
        help="Only include cases that already have start timestamps. By default, replay can try to infer them.",
    )
    parser.add_argument("--max-markdown-examples", type=int, default=60)
    args = parser.parse_args()

    report = build_report(
        load_json_list(Path(args.input)),
        args.replay_limit,
        args.require_start,
        Path(args.transcripts_dir),
    )
    output = Path(args.output)
    markdown = Path(args.markdown)
    output.parent.mkdir(parents=True, exist_ok=True)
    markdown.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    markdown.write_text(render_markdown(report, args.max_markdown_examples), encoding="utf-8")

    for key, value in report["summary"].items():
        print(f"{key}={value}")
    print(f"json={output}")
    print(f"markdown={markdown}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
