#!/usr/bin/env python3
"""Build holdout replay candidates from transcripts not used in NER training."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any


CORE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = CORE_ROOT.parents[1]
TOOLS_DIR = Path(__file__).resolve().parent
LEGACY_TRANSCRIPTS_DIR = PROJECT_ROOT.parent / "bible_parser_cli" / "transcripts" / "2024-2025"
DEFAULT_TRANSCRIPTS_DIR = LEGACY_TRANSCRIPTS_DIR if LEGACY_TRANSCRIPTS_DIR.exists() else Path("transcripts/2024-2025")
DEFAULT_TRAINING_DATA = CORE_ROOT / "data" / "eval" / "spacy_train_manual.json"
DEFAULT_HOLDOUT = CORE_ROOT / "data" / "eval" / "live_replay_holdout.json"
DEFAULT_REVIEW_STATE = Path(".cache") / "live_case_replay" / "holdout_review_state.json"
DEFAULT_OUTPUT_JSON = Path(".cache") / "live_case_replay" / "holdout_candidates.json"
DEFAULT_OUTPUT_MD = Path(".cache") / "live_case_replay" / "holdout_candidates.md"

if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from annotate_training_unified import (  # noqa: E402
    DEFAULT_KEYWORDS,
    build_cluster_fragment,
    cluster_candidate_indexes,
    extract_video_id,
    is_candidate,
    load_utterances,
)
from bible_parser_core.parser import parse_live_reference  # noqa: E402


def compact_text(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def load_json_list(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a JSON list")
    return data


def load_json_dict(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return data


def case_key(case: dict[str, Any]) -> tuple[str, str, str, str]:
    return (
        str(case.get("source") or ""),
        str(case.get("line") or ""),
        str(case.get("video_id") or ""),
        str(case.get("start") or ""),
    )


def case_key_id(case: dict[str, Any]) -> str:
    return "|".join(case_key(case))


def training_sources(path: Path) -> set[str]:
    sources = set()
    for item in load_json_list(path):
        source = item.get("source")
        if isinstance(source, str) and source:
            sources.add(Path(source).name)
    return sources


def existing_holdout_keys(path: Path) -> set[tuple[str, str, str, str]]:
    data = load_json_dict(path)
    cases = data.get("replay_cases")
    if not isinstance(cases, list):
        return set()
    return {case_key(case) for case in cases if isinstance(case, dict)}


def skipped_candidate_keys(path: Path) -> set[str]:
    data = load_json_dict(path)
    decisions = data.get("decisions")
    if not isinstance(decisions, list):
        return set()
    return {
        str(decision.get("key"))
        for decision in decisions
        if isinstance(decision, dict) and decision.get("action") == "skipped"
    }


def find_candidate_ref(text: str) -> str | None:
    parsed = parse_live_reference(text)
    return parsed.ref if parsed else None


def source_files(transcripts_dir: Path, used_sources: set[str]) -> list[Path]:
    files = []
    for path in sorted(transcripts_dir.glob("*.txt")):
        if path.name in used_sources:
            continue
        if not path.with_suffix(".srt").exists():
            continue
        if extract_video_id(path) is None:
            continue
        files.append(path)
    return files


def build_candidates_for_file(path: Path, before: int, after: int, gap: int) -> list[dict[str, Any]]:
    utterances = load_utterances(path, prefer_srt=True)
    indexes = [
        index
        for index, utterance in enumerate(utterances)
        if utterance.start is not None and is_candidate(utterance.text, DEFAULT_KEYWORDS)
    ]
    clusters = cluster_candidate_indexes(indexes, gap=gap)
    video_id = extract_video_id(path)
    candidates: list[dict[str, Any]] = []
    for cluster in clusters:
        start_index, end_index, fragment = build_cluster_fragment(utterances, cluster, before=before, after=after)
        suggested_ref = find_candidate_ref(fragment)
        if not suggested_ref:
            continue
        starts = [utterances[index].start for index in cluster.indexes if utterances[index].start is not None]
        if not starts:
            continue
        start_sec = min(starts)
        line_numbers = [utterances[index].source_line for index in cluster.indexes]
        candidates.append(
            {
                "source": f"transcripts/2024-2025/{path.name}",
                "source_file": path.name,
                "video_id": video_id,
                "line": min(line_numbers) if line_numbers else None,
                "cluster_lines": line_numbers,
                "start": round(float(start_sec), 3),
                "suggested_refs": [suggested_ref],
                "needs_manual_review": True,
                "text": compact_text(fragment),
            }
        )
    return candidates


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    transcripts_dir = Path(args.transcripts_dir)
    used_sources = training_sources(Path(args.training_data))
    files = source_files(transcripts_dir, used_sources)
    candidates: list[dict[str, Any]] = []
    per_source = Counter()
    for path in files:
        source_candidates = build_candidates_for_file(path, before=args.before, after=args.after, gap=args.gap)
        per_source[path.name] = len(source_candidates)
        candidates.extend(source_candidates)
    raw_candidates = len(candidates)
    existing_keys = existing_holdout_keys(Path(args.holdout)) if args.exclude_existing else set()
    skipped_keys = skipped_candidate_keys(Path(args.state)) if args.exclude_skipped else set()
    if existing_keys or skipped_keys:
        candidates = [
            candidate
            for candidate in candidates
            if case_key(candidate) not in existing_keys and case_key_id(candidate) not in skipped_keys
        ]
    reviewable_candidates = len(candidates)
    if args.limit:
        candidates = candidates[: args.limit]
    return {
        "summary": {
            "training_sources": len(used_sources),
            "eligible_holdout_sources": len(files),
            "raw_candidates": raw_candidates,
            "existing_excluded": len(existing_keys),
            "skipped_excluded": len(skipped_keys),
            "reviewable_candidates": reviewable_candidates,
            "candidates": len(candidates),
            "limit": args.limit,
        },
        "source_counts": dict(per_source),
        "candidates": candidates,
    }


def render_markdown(report: dict[str, Any], max_examples: int) -> str:
    summary = report["summary"]
    lines = [
        "# Holdout Replay Candidates",
        "",
        "These are candidates only. Move a case into `live_replay_holdout.json`",
        "only after manually verifying the expected reference.",
        "",
        "## Summary",
        "",
        f"- training_sources_excluded: {summary['training_sources']}",
        f"- eligible_holdout_sources: {summary['eligible_holdout_sources']}",
        f"- raw_candidates: {summary['raw_candidates']}",
        f"- reviewable_candidates: {summary['reviewable_candidates']}",
        f"- candidates: {summary['candidates']}",
        "",
        "## Source Counts",
        "",
    ]
    for source, count in report["source_counts"].items():
        if count:
            lines.append(f"- {source}: {count}")

    lines.extend(["", "## Examples", ""])
    for index, candidate in enumerate(report["candidates"][:max_examples], start=1):
        lines.append(
            f"- #{index} source={candidate['source']}:{candidate.get('line')} "
            f"video={candidate.get('video_id')} start={candidate.get('start')} "
            f"suggested={', '.join(candidate.get('suggested_refs') or [])}"
        )
        lines.append(f"  - text: {candidate.get('text')}")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Build holdout candidates from non-training transcripts.")
    parser.add_argument("--transcripts-dir", default=str(DEFAULT_TRANSCRIPTS_DIR))
    parser.add_argument("--training-data", default=str(DEFAULT_TRAINING_DATA))
    parser.add_argument("--holdout", default=str(DEFAULT_HOLDOUT))
    parser.add_argument("--state", default=str(DEFAULT_REVIEW_STATE))
    parser.add_argument("--output-json", default=str(DEFAULT_OUTPUT_JSON))
    parser.add_argument("--output-md", default=str(DEFAULT_OUTPUT_MD))
    parser.add_argument("--before", type=int, default=1)
    parser.add_argument("--after", type=int, default=2)
    parser.add_argument("--gap", type=int, default=1)
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--max-examples", type=int, default=30)
    parser.add_argument("--exclude-existing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--exclude-skipped", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    report = build_report(args)
    output_json = Path(args.output_json)
    output_md = Path(args.output_md)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    output_md.write_text(render_markdown(report, args.max_examples), encoding="utf-8")

    for key, value in report["summary"].items():
        print(f"{key}={value}")
    print(f"output_json={output_json}")
    print(f"output_md={output_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
