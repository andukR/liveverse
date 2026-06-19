#!/usr/bin/env python3
"""Compare replay reports from two NER model runs."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any


DEFAULT_CLEAN = Path(".cache/live_case_replay/replay_clean_v1_limit20.json")
DEFAULT_OLD = Path(".cache/live_case_replay/replay_old_baseline_limit20.json")
DEFAULT_OUTPUT_JSON = Path(".cache/live_case_replay/replay_model_comparison.json")
DEFAULT_OUTPUT_MD = Path(".cache/live_case_replay/replay_model_comparison.md")

REF_RE = re.compile(r"^\s*(.+?)\s+(\d+):(\d+)(?:-(\d+))?\s*$")


def load_report(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("results"), list):
        raise ValueError(f"Expected replay report with results list: {path}")
    return data


def case_key(result: dict[str, Any]) -> str:
    index = result.get("index")
    if index is not None:
        return str(index)
    return "|".join(
        str(result.get(name) or "")
        for name in ("source", "line", "video_id", "start")
    )


def sort_key(value: str) -> tuple[int, int | str]:
    if value.isdigit():
        return (0, int(value))
    return (1, value)


def normalize_ref(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    match = REF_RE.match(value.strip())
    if not match:
        return None
    book = re.sub(r"\s+", " ", match.group(1).casefold().replace("ё", "е")).strip()
    chapter = int(match.group(2))
    start_verse = int(match.group(3))
    end_verse = int(match.group(4) or match.group(3))
    return f"{book} {chapter}:{start_verse}-{end_verse}"


def normalized_ref_set(values: object) -> list[str]:
    if not isinstance(values, list):
        return []
    refs = {ref for value in values if (ref := normalize_ref(value))}
    return sorted(refs)


def display_refs(values: object) -> list[str]:
    if not isinstance(values, list):
        return []
    refs = []
    for value in values:
        if isinstance(value, str) and value not in refs:
            refs.append(value)
    return refs


def extra_refs(result: dict[str, Any] | None) -> list[str]:
    if not result:
        return []
    expected = set(normalized_ref_set(result.get("expected_refs")))
    extras = []
    for ref in display_refs(result.get("detected_refs")):
        normalized = normalize_ref(ref)
        if normalized and normalized not in expected:
            extras.append(ref)
    return extras


def compare_case(clean: dict[str, Any] | None, old: dict[str, Any] | None) -> dict[str, Any]:
    base = clean or old or {}
    clean_status = str(clean.get("status") if clean else "missing")
    old_status = str(old.get("status") if old else "missing")
    clean_refs = normalized_ref_set(clean.get("detected_refs") if clean else [])
    old_refs = normalized_ref_set(old.get("detected_refs") if old else [])
    clean_extras = extra_refs(clean)
    old_extras = extra_refs(old)
    expected_refs = display_refs(base.get("expected_refs"))

    if clean_status == "matched" and old_status != "matched":
        outcome = "clean_better"
    elif old_status == "matched" and clean_status != "matched":
        outcome = "old_better"
    elif clean_status == "matched" and old_status == "matched" and clean_extras != old_extras:
        outcome = "both_matched_different_extras"
    elif clean_status == "matched" and old_status == "matched":
        outcome = "both_matched"
    elif clean_status == "skipped" and old_status == "skipped":
        outcome = "both_skipped"
    elif clean_status == old_status and clean_refs == old_refs:
        outcome = "same_failure"
    elif clean_status == old_status:
        outcome = "same_status_different_refs"
    else:
        outcome = "status_changed"

    return {
        "index": base.get("index"),
        "source": base.get("source"),
        "line": base.get("line"),
        "video_id": base.get("video_id"),
        "expected_refs": expected_refs,
        "outcome": outcome,
        "clean": {
            "status": clean_status,
            "reason": clean.get("reason") if clean else None,
            "detected_refs": display_refs(clean.get("detected_refs") if clean else []),
            "normalized_refs": clean_refs,
            "extra_refs": clean_extras,
            "asr_text": clean.get("asr_text") if clean else None,
        },
        "old": {
            "status": old_status,
            "reason": old.get("reason") if old else None,
            "detected_refs": display_refs(old.get("detected_refs") if old else []),
            "normalized_refs": old_refs,
            "extra_refs": old_extras,
            "asr_text": old.get("asr_text") if old else None,
        },
    }


def markdown_report(payload: dict[str, Any]) -> str:
    lines = [
        "# Replay Model Comparison",
        "",
        "## Summary",
        "",
    ]
    clean_summary = payload["summary"]["clean"]
    old_summary = payload["summary"]["old"]
    lines.append(f"- `cases_compared`: {payload['summary']['cases_compared']}")
    lines.append(f"- `clean`: {format_counts(clean_summary)}")
    lines.append(f"- `old`: {format_counts(old_summary)}")
    lines.append(f"- `clean_matched_with_extra_refs`: {payload['summary']['clean_matched_with_extra_refs']}")
    lines.append(f"- `old_matched_with_extra_refs`: {payload['summary']['old_matched_with_extra_refs']}")

    lines.extend(["", "## Outcomes", ""])
    for name, count in payload["outcomes"].items():
        lines.append(f"- `{name}`: {count}")

    lines.extend(["", "## Differences To Review", ""])
    review_outcomes = {
        "clean_better",
        "old_better",
        "both_matched_different_extras",
        "same_status_different_refs",
        "status_changed",
    }
    rows = [case for case in payload["cases"] if case["outcome"] in review_outcomes]
    if not rows:
        lines.append("No model differences require review.")
        return "\n".join(lines) + "\n"

    lines.append("| index | outcome | expected | clean | old |")
    lines.append("| --- | --- | --- | --- | --- |")
    for case in rows:
        expected = ", ".join(case["expected_refs"]) or "-"
        clean = "; ".join(case["clean"]["detected_refs"]) or case["clean"].get("reason") or "-"
        old = "; ".join(case["old"]["detected_refs"]) or case["old"].get("reason") or "-"
        lines.append(
            "| {index} | `{outcome}` | {expected} | {clean_status}: {clean} | {old_status}: {old} |".format(
                index=case.get("index"),
                outcome=case["outcome"],
                expected=expected,
                clean_status=case["clean"]["status"],
                clean=clean,
                old_status=case["old"]["status"],
                old=old,
            )
        )
    return "\n".join(lines) + "\n"


def format_counts(counts: object) -> str:
    if not isinstance(counts, dict):
        return "{}"
    parts = [f"{key}={counts[key]}" for key in sorted(counts)]
    return ", ".join(parts)


def matched_with_extra_refs(report: dict[str, Any]) -> int:
    total = 0
    for result in report.get("results") or []:
        if isinstance(result, dict) and result.get("status") == "matched" and extra_refs(result):
            total += 1
    return total


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare two live replay reports.")
    parser.add_argument("--clean", default=str(DEFAULT_CLEAN), help="Replay report from the clean NER model.")
    parser.add_argument("--old", default=str(DEFAULT_OLD), help="Replay report from the old baseline NER model.")
    parser.add_argument("--output-json", default=str(DEFAULT_OUTPUT_JSON))
    parser.add_argument("--output-md", default=str(DEFAULT_OUTPUT_MD))
    args = parser.parse_args()

    clean_report = load_report(Path(args.clean))
    old_report = load_report(Path(args.old))
    clean_by_key = {case_key(result): result for result in clean_report["results"]}
    old_by_key = {case_key(result): result for result in old_report["results"]}

    cases = [
        compare_case(clean_by_key.get(key), old_by_key.get(key))
        for key in sorted(clean_by_key.keys() | old_by_key.keys(), key=sort_key)
    ]
    summary = {
        "clean": clean_report.get("summary", {}),
        "old": old_report.get("summary", {}),
        "cases_compared": len(cases),
        "clean_matched_with_extra_refs": matched_with_extra_refs(clean_report),
        "old_matched_with_extra_refs": matched_with_extra_refs(old_report),
    }
    outcomes = dict(Counter(case["outcome"] for case in cases))
    payload = {"summary": summary, "outcomes": outcomes, "cases": cases}

    output_json = Path(args.output_json)
    output_md = Path(args.output_md)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    output_md.write_text(markdown_report(payload), encoding="utf-8")

    print(f"cases_compared={len(cases)}")
    for name, count in outcomes.items():
        print(f"{name}={count}")
    print(f"output_json={output_json}")
    print(f"output_md={output_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
