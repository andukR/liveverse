#!/usr/bin/env python3
"""Diagnose replay failures by trying shifted audio windows around a case."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

APP_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = APP_ROOT.parents[1]
DEFAULT_CASES = PROJECT_ROOT / "packages" / "bible_parser_core" / "data" / "eval" / "live_replay_holdout.json"
DEFAULT_ERROR_ANALYSIS = Path(".cache") / "live_case_replay" / "replay_holdout_error_analysis.json"
DEFAULT_OUTPUT_JSON = Path(".cache") / "live_case_replay" / "replay_holdout_window_diagnostics.json"
DEFAULT_OUTPUT_MD = Path(".cache") / "live_case_replay" / "replay_holdout_window_diagnostics.md"
DEFAULT_STATE = Path(".cache") / "live_case_replay" / "replay_holdout_window_diagnostics_state.json"
DEFAULT_DIAG_SEGMENT_DIR = Path(".cache") / "live_case_replay" / "window_diagnostics"

if str(APP_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(APP_ROOT.parent))

from live_scripture_presenter.tools.replay_audio_cases import (  # noqa: E402
    DEFAULT_AUDIO_DIR,
    DEFAULT_NER_MODEL,
    DEFAULT_TRANSCRIPTS_DIR,
    DEFAULT_WHISPER_PYTHON,
    AudioWindow,
    build_transcriber_args,
    detect_refs_for_wav,
    download_stream_segment,
    ensure_audio,
    extract_segment,
    extraction_duration,
    find_local_audio,
    infer_audio_window,
    load_spacy_model,
    missing_refs,
    parse_ref,
)
from live_scripture_presenter.live_runner import close_transcriber_safely, build_whisper_transcriber  # noqa: E402


def case_location_key(case: dict[str, Any]) -> tuple[str, str, str]:
    return (
        str(case.get("source") or ""),
        str(case.get("line") or ""),
        str(case.get("video_id") or ""),
    )


def case_key_id(case: dict[str, Any]) -> str:
    return "|".join(case_location_key(case))


def load_state(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"diagnosed": []}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return {"diagnosed": []}
    data.setdefault("diagnosed", [])
    return data


def write_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_case_data(path: Path) -> tuple[Any, list[dict[str, Any]]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and isinstance(data.get("replay_cases"), list):
        return data, data["replay_cases"]
    if isinstance(data, list):
        return data, data
    raise ValueError(f"Expected replay case report or JSON list: {path}")


def write_case_data(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def audio_offset_value(case: dict[str, Any]) -> float:
    value = case.get("audio_offset")
    if isinstance(value, int | float):
        return float(value)
    return 0.0


def apply_audio_offset_delta(case: dict[str, Any], delta: float | None) -> dict[str, Any] | None:
    if delta is None or delta == 0.0:
        return None
    old_offset = audio_offset_value(case)
    new_offset = round(old_offset + delta, 3)
    if new_offset == 0.0:
        case.pop("audio_offset", None)
        stored_offset: float | None = None
    else:
        case["audio_offset"] = new_offset
        stored_offset = new_offset
    manual_review = case.setdefault("manual_review", {})
    if isinstance(manual_review, dict):
        manual_review["audio_offset_corrected_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        manual_review["audio_offset_source"] = "window_diagnose"
        manual_review["audio_offset_delta"] = round(delta, 3)
    return {
        "old_audio_offset": old_offset if old_offset != 0.0 else None,
        "audio_offset_delta": round(delta, 3),
        "audio_offset": stored_offset,
    }


def diagnosed_items_from_report(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("cases"), list):
        return []
    items = []
    for case in data["cases"]:
        if not isinstance(case, dict):
            continue
        matched_offsets = [
            str(attempt.get("offset"))
            for attempt in case.get("attempts") or []
            if isinstance(attempt, dict) and attempt.get("status") == "matched"
        ]
        matched_offset = first_matched_offset(case)
        items.append(
            {
                "key": case_key_id(case),
                "source": case.get("source"),
                "line": case.get("line"),
                "video_id": case.get("video_id"),
                "expected_refs": case.get("expected_refs") or [],
                "matched_offsets": matched_offsets,
                "suggested_audio_offset": matched_offset if matched_offset != 0.0 else None,
                "diagnosed_at": "imported_from_report",
            }
        )
    return items


def first_matched_offset(result: dict[str, Any]) -> float | None:
    for attempt in result.get("attempts") or []:
        if attempt.get("status") == "matched":
            offset = attempt.get("offset")
            if isinstance(offset, int | float):
                return float(offset)
    return None


def load_error_keys(path: Path, categories: set[str] | None) -> set[tuple[str, str, str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        raise ValueError(f"Expected error analysis JSON with items list: {path}")
    keys = set()
    for item in data["items"]:
        if not isinstance(item, dict):
            continue
        if categories and str(item.get("category") or "") not in categories:
            continue
        keys.add(case_location_key(item))
    return keys


def parse_offsets(value: str) -> list[float]:
    offsets = []
    for raw in value.split(","):
        raw = raw.strip()
        if raw:
            offset = float(raw)
            if offset not in offsets:
                offsets.append(offset)
    if 0.0 not in offsets:
        offsets.append(0.0)
    return offsets


def segment_path_for_attempt(case: dict[str, Any], segment_dir: Path, video_id: str, start: float, duration: float) -> Path:
    case_id = case.get("index")
    if case_id is None:
        case_id = case.get("line")
    return segment_dir / f"case_{case_id}_{video_id}_{int(start)}_{int(round(duration))}s.wav"


def ensure_window_wav(case: dict[str, Any], window: AudioWindow, args: argparse.Namespace) -> Path:
    video_id = str(case.get("video_id") or "")
    audio_duration = extraction_duration(window, args.preroll)
    segment_path = segment_path_for_attempt(case, Path(args.segment_dir), video_id, window.start, audio_duration)
    if segment_path.exists() and segment_path.stat().st_size > 0:
        return segment_path
    if audio := find_local_audio(video_id, Path(args.audio_dir)):
        return extract_segment(audio, segment_path, window.start, audio_duration, args.preroll)
    if args.download_full_audio:
        audio = ensure_audio(video_id, Path(args.audio_dir), args.download)
        return extract_segment(audio, segment_path, window.start, audio_duration, args.preroll)
    if args.download:
        return download_stream_segment(video_id, segment_path, window.start, audio_duration, args.preroll)
    raise RuntimeError("audio_missing")


def compact(value: object, limit: int = 220) -> str:
    text = " ".join(str(value or "").split())
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def diagnose_case(case: dict[str, Any], nlp: Any, transcriber: Any, args: argparse.Namespace) -> dict[str, Any]:
    expected_refs = [str(ref) for ref in case.get("expected_refs") or [] if parse_ref(ref)]
    base_window = infer_audio_window(case, args)
    if base_window is None:
        return {
            "source": case.get("source"),
            "line": case.get("line"),
            "video_id": case.get("video_id"),
            "expected_refs": expected_refs,
            "attempts": [],
            "error": "missing_start",
        }

    attempts = []
    base_end = base_window.start + base_window.duration
    for offset in parse_offsets(args.offsets):
        shifted_start = max(0.0, base_window.start + offset)
        if args.search_duration:
            duration = args.search_duration
        elif args.keep_end_fixed:
            duration = max(1.0, base_end - shifted_start)
        else:
            duration = base_window.duration
        window_source = f"{base_window.source}+offset"
        if args.keep_end_fixed:
            window_source += "+fixed_end"
        window = AudioWindow(start=shifted_start, duration=duration, source=window_source)
        print(
            f"  offset={offset} start={window.start:.3f} duration={window.duration:.3f}: prepare audio",
            flush=True,
        )
        attempt_started = time.monotonic()
        try:
            wav = ensure_window_wav(case, window, args)
            print(f"  offset={offset}: transcribe {wav}", flush=True)
            result = detect_refs_for_wav(wav, transcriber, nlp, args)
            detected_refs = result["detected_refs"]
            missing = missing_refs(expected_refs, detected_refs)
            status = "matched" if not missing else "mismatched"
            attempts.append(
                {
                    "offset": offset,
                    "start": round(window.start, 3),
                    "duration": round(window.duration, 3),
                    "audio_duration": round(extraction_duration(window, args.preroll), 3),
                    "status": status,
                    "detected_refs": detected_refs,
                    "missing_refs": missing,
                    "asr_text": result["asr_text"],
                    "segment": str(wav),
                }
            )
            print(
                f"  offset={offset}: {status} detected={detected_refs or '-'} elapsed={time.monotonic() - attempt_started:.1f}s",
                flush=True,
            )
            if status == "matched" and args.stop_on_match:
                break
        except Exception as exc:
            attempts.append(
                {
                    "offset": offset,
                    "start": round(window.start, 3),
                    "duration": round(window.duration, 3),
                    "status": "error",
                    "reason": str(exc),
                }
            )
            print(f"  offset={offset}: error={exc} elapsed={time.monotonic() - attempt_started:.1f}s", flush=True)
    return {
        "source": case.get("source"),
        "line": case.get("line"),
        "video_id": case.get("video_id"),
        "expected_refs": expected_refs,
        "base_start": round(base_window.start, 3),
        "base_duration": round(base_window.duration, 3),
        "base_window_source": base_window.source,
        "attempts": attempts,
    }


def markdown_report(payload: dict[str, Any]) -> str:
    lines = [
        "# Replay Window Diagnostics",
        "",
        "## Summary",
        "",
        f"- `cases`: {payload['summary']['cases']}",
        f"- `offsets`: {', '.join(str(item) for item in payload['summary']['offsets'])}",
        f"- `start`: {payload['summary'].get('start', '-')}",
        f"- `remaining_after_batch`: {payload['summary'].get('remaining_after_batch', '-')}",
        f"- `state`: {payload['summary'].get('state', '-')}",
        "",
        "## Cases",
        "",
    ]
    for case in payload["cases"]:
        matched_offsets = [
            attempt.get("offset")
            for attempt in case.get("attempts") or []
            if attempt.get("status") == "matched" and attempt.get("offset") != 0.0
        ]
        lines.extend(
            [
                f"### {case.get('source')}:{case.get('line')}",
                "",
                f"- `video`: {case.get('video_id')}",
                f"- `expected`: {', '.join(case.get('expected_refs') or []) or '-'}",
                f"- `base`: start={case.get('base_start')} duration={case.get('base_duration')} source={case.get('base_window_source')}",
            ]
        )
        if matched_offsets:
            lines.append(f"- `review command`: о {matched_offsets[0]}")
        lines.extend(
            [
                "",
                "| offset | status | detected | missing | asr |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for attempt in case.get("attempts") or []:
            detected = ", ".join(attempt.get("detected_refs") or []) or "-"
            missing = ", ".join(attempt.get("missing_refs") or []) or "-"
            asr = compact(attempt.get("asr_text") or attempt.get("reason") or "")
            lines.append(f"| {attempt.get('offset')} | {attempt.get('status')} | {detected} | {missing} | {asr} |")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Try shifted replay windows for current holdout errors.")
    parser.add_argument("--cases", default=str(DEFAULT_CASES))
    parser.add_argument("--error-analysis", default=str(DEFAULT_ERROR_ANALYSIS))
    parser.add_argument("--only-error-analysis", action="store_true", default=True)
    parser.add_argument("--error-category", default="")
    parser.add_argument("--source", default="", help="Select one case by source path.")
    parser.add_argument("--line", default="", help="Select one case by transcript line.")
    parser.add_argument("--video-id", default="", help="Select one case by YouTube video id.")
    parser.add_argument("--output-json", default=str(DEFAULT_OUTPUT_JSON))
    parser.add_argument("--output-md", default=str(DEFAULT_OUTPUT_MD))
    parser.add_argument("--state", default=str(DEFAULT_STATE))
    parser.add_argument(
        "--apply-audio-offset",
        action="store_true",
        help="Write the first non-zero matched offset back into the cases JSON as audio_offset.",
    )
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--rerun-diagnosed", action="store_true")
    parser.add_argument("--audio-dir", default=str(DEFAULT_AUDIO_DIR))
    parser.add_argument("--segment-dir", default=str(DEFAULT_DIAG_SEGMENT_DIR))
    parser.add_argument("--transcripts-dir", default=str(DEFAULT_TRANSCRIPTS_DIR))
    parser.add_argument("--start", type=int, default=1, help="1-based case position after error-analysis filtering.")
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument("--offsets", default="-8,0,8")
    parser.add_argument("--search-duration", type=float, default=0.0, help="Override each shifted window duration.")
    parser.add_argument(
        "--keep-end-fixed",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Shift only the start of each attempt while preserving the original window end.",
    )
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument("--preroll", type=float, default=4.0)
    parser.add_argument("--postroll", type=float, default=2.0)
    parser.add_argument("--cluster-before", type=int, default=1)
    parser.add_argument("--cluster-after", type=int, default=2)
    parser.add_argument("--use-cluster-duration", action="store_true", default=True)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--download-full-audio", action="store_true")
    parser.add_argument("--ner-model", default=str(DEFAULT_NER_MODEL))
    parser.add_argument("--whisper-python", default=str(DEFAULT_WHISPER_PYTHON) if DEFAULT_WHISPER_PYTHON.exists() else "")
    parser.add_argument("--whisper-model", default="small")
    parser.add_argument("--language", default="ru")
    parser.add_argument("--whisper-device", default="cpu")
    parser.add_argument("--compute-type", default="int8")
    parser.add_argument("--beam-size", type=int, default=1)
    parser.add_argument("--no-vad", action="store_true")
    parser.add_argument("--context-chunks", type=int, default=4)
    parser.add_argument("--no-asr-normalize", action="store_true")
    parser.add_argument("--stop-on-match", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    cases_path = Path(args.cases)
    case_data, cases = load_case_data(cases_path)
    categories = {item.strip() for item in args.error_category.split(",") if item.strip()}
    if args.only_error_analysis:
        error_keys = load_error_keys(Path(args.error_analysis), categories or None)
        cases = [case for case in cases if case_location_key(case) in error_keys]
    if args.source or args.line or args.video_id:
        cases = [
            case
            for case in cases
            if (not args.source or str(case.get("source") or "") == args.source)
            and (not args.line or str(case.get("line") or "") == args.line)
            and (not args.video_id or str(case.get("video_id") or "") == args.video_id)
        ]
    total_candidates = len(cases)
    start_index = max(0, args.start - 1)
    cases = cases[start_index:]
    state_path = Path(args.state)
    state = load_state(state_path)
    if args.resume and not state.get("diagnosed"):
        imported = diagnosed_items_from_report(Path(args.output_json))
        if imported:
            state["diagnosed"] = imported
            write_state(state_path, state)
            print(f"imported_diagnosed_from_report={len(imported)}", flush=True)
    diagnosed_keys = {str(item.get("key")) for item in state.get("diagnosed") or [] if isinstance(item, dict)}
    if args.resume and not args.rerun_diagnosed:
        cases = [case for case in cases if case_key_id(case) not in diagnosed_keys]
    if args.limit:
        cases = cases[: args.limit]

    if not cases:
        payload = {
            "summary": {
                "cases": 0,
                "offsets": parse_offsets(args.offsets),
                "total_candidates": total_candidates,
                "start": args.start,
                "remaining_after_batch": 0,
                "state": str(state_path),
            },
            "cases": [],
        }
        output_json = Path(args.output_json)
        output_md = Path(args.output_md)
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        output_md.write_text(markdown_report(payload), encoding="utf-8")
        print("no_cases_to_diagnose=1")
        print(f"output_json={output_json}")
        print(f"output_md={output_md}")
        print(f"state={state_path}")
        print("remaining_after_batch=0")
        return 0

    nlp = load_spacy_model(Path(args.ner_model))
    transcriber = build_whisper_transcriber(build_transcriber_args(args))
    results = []
    try:
        for index, case in enumerate(cases, start=1):
            print(f"[{index}/{len(cases)}] {case.get('source')}:{case.get('line')} expected={case.get('expected_refs')}", flush=True)
            result = diagnose_case(case, nlp, transcriber, args)
            results.append(result)
            matched_offset = first_matched_offset(result)
            matched_offsets = [
                str(attempt.get("offset"))
                for attempt in result.get("attempts") or []
                if attempt.get("status") == "matched"
            ]
            print(f"  matched_offsets={', '.join(matched_offsets) or '-'}", flush=True)
            applied_audio_offset = (
                apply_audio_offset_delta(case, matched_offset)
                if args.apply_audio_offset and matched_offset is not None and matched_offset != 0.0
                else None
            )
            if applied_audio_offset is not None:
                write_case_data(cases_path, case_data)
                print(
                    f"  applied_audio_offset={applied_audio_offset.get('audio_offset') if applied_audio_offset.get('audio_offset') is not None else '-'} "
                    f"delta={applied_audio_offset.get('audio_offset_delta')}",
                    flush=True,
                )
            diagnosed_keys.add(case_key_id(case))
            state["diagnosed"] = [
                item
                for item in state.get("diagnosed") or []
                if isinstance(item, dict) and str(item.get("key")) != case_key_id(case)
            ]
            state["diagnosed"].append(
                {
                    "key": case_key_id(case),
                    "source": case.get("source"),
                    "line": case.get("line"),
                    "video_id": case.get("video_id"),
                    "expected_refs": result.get("expected_refs") or [],
                    "matched_offsets": matched_offsets,
                    "suggested_audio_offset": matched_offset if matched_offset != 0.0 else None,
                    "applied_audio_offset": applied_audio_offset,
                    "diagnosed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                }
            )
            write_state(state_path, state)
    finally:
        close_transcriber_safely(transcriber)

    payload = {
        "summary": {
            "cases": len(results),
            "offsets": parse_offsets(args.offsets),
            "total_candidates": total_candidates,
            "start": args.start,
            "remaining_after_batch": max(0, total_candidates - len(diagnosed_keys)),
            "state": str(state_path),
        },
        "cases": results,
    }
    output_json = Path(args.output_json)
    output_md = Path(args.output_md)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    output_md.write_text(markdown_report(payload), encoding="utf-8")
    print(f"output_json={output_json}")
    print(f"output_md={output_md}")
    print(f"state={state_path}")
    print(f"remaining_after_batch={payload['summary']['remaining_after_batch']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
