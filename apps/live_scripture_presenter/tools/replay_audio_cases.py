#!/usr/bin/env python3
"""Replay annotated sermon audio snippets through the live recognition pipeline."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


APP_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = APP_ROOT.parents[1]
CORE_TOOLS = PROJECT_ROOT / "packages" / "bible_parser_core" / "tools"
DEFAULT_CASES = Path(".cache") / "live_case_replay" / "suspicious_cases.json"
DEFAULT_OUTPUT = Path(".cache") / "live_case_replay" / "replay_results.json"
DEFAULT_AUDIO_DIR = Path(".cache") / "live_case_replay" / "audio"
DEFAULT_SEGMENT_DIR = Path(".cache") / "live_case_replay" / "segments"
DEFAULT_NER_MODEL = PROJECT_ROOT / "artifacts" / "models" / "bible_ner_model_clean_v1" / "model-best"
DEFAULT_WHISPER_PYTHON = PROJECT_ROOT.parent / "transcriber" / ".tber" / "bin" / "python"
DEFAULT_BIBLE = PROJECT_ROOT / "packages" / "bible_parser_core" / "src" / "bible_parser_core" / "data" / "rst.json"
LEGACY_TRANSCRIPTS_DIR = PROJECT_ROOT.parent / "bible_parser_cli" / "transcripts" / "2024-2025"
DEFAULT_TRANSCRIPTS_DIR = LEGACY_TRANSCRIPTS_DIR if LEGACY_TRANSCRIPTS_DIR.exists() else Path("transcripts/2024-2025")


if str(APP_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(APP_ROOT.parent))
if str(CORE_TOOLS) not in sys.path:
    sys.path.insert(0, str(CORE_TOOLS))

from annotate_training_unified import load_utterances, normalize_source_path  # noqa: E402
from bible_parser_core.verse_text_search import load_bible_index, normalize_quote_text, score_quote_match  # noqa: E402
from live_scripture_presenter.live_runner import (  # noqa: E402
    TranscriptChunk,
    build_whisper_transcriber,
    close_transcriber_safely,
    detect_refs,
    fallback_slide_payloads_from_chunks,
    load_spacy_model,
    resolve_detection_to_slide,
)


REF_RE = re.compile(r"^\s*(.+?)\s+(\d+):(\d+)(?:-(\d+))?\s*$")
VERSE_TEXT_INTRO_PHRASES = (
    "здесь написано",
    "написано очень просто",
    "давайте прочитаем",
    "давай прочитаем",
    "прочитаем",
    "прочитайте",
    "там сказано",
    "там написано",
    "сказано",
    "написано",
)
_VERSE_TEXT_TOKEN_INDEX_CACHE: dict[tuple[str, int, int], list[dict[str, Any]]] = {}
JOHN_EPISTLES = {"1 Иоанна", "2 Иоанна", "3 Иоанна"}


@dataclass(frozen=True)
class RefParts:
    book: str
    chapter: int
    start_verse: int
    end_verse: int


@dataclass(frozen=True)
class AudioWindow:
    start: float
    duration: float
    source: str


def audio_offset_for_case(case: dict[str, Any]) -> float:
    value = case.get("audio_offset")
    if isinstance(value, int | float):
        return float(value)
    return 0.0


def apply_audio_offset(window: AudioWindow, case: dict[str, Any]) -> AudioWindow:
    offset = audio_offset_for_case(case)
    if offset == 0.0:
        return window
    start = max(0.0, window.start + offset)
    return AudioWindow(start=start, duration=window.duration, source=f"{window.source}+audio_offset")


def compact_text(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def token_windows(
    text: str,
    min_words: int,
    max_words: int,
    stride: int,
    max_windows: int,
) -> list[tuple[int, int, str]]:
    normalized_text = normalize_quote_text(text)
    tokens = normalized_text.split()
    if len(tokens) < min_words:
        return []

    starts = {0}
    for phrase in VERSE_TEXT_INTRO_PHRASES:
        phrase_tokens = normalize_quote_text(phrase).split()
        if not phrase_tokens:
            continue
        width = len(phrase_tokens)
        for index in range(0, max(0, len(tokens) - width + 1)):
            if tokens[index : index + width] == phrase_tokens:
                starts.add(index + width)

    for index in range(0, len(tokens), max(1, stride)):
        starts.add(index)

    windows: list[tuple[int, int, str]] = []
    seen: set[str] = set()
    for start in sorted(starts):
        end = min(len(tokens), start + max_words)
        if end - start < min_words:
            continue
        window = " ".join(tokens[start:end])
        if window in seen:
            continue
        seen.add(window)
        windows.append((start, end, window))
        if len(windows) >= max_windows:
            break
    return windows


def load_verse_text_token_index(bible_path: Path, max_window: int, min_quote_chars: int) -> list[dict[str, Any]]:
    cache_key = (str(bible_path.resolve()), max_window, min_quote_chars)
    if cache_key in _VERSE_TEXT_TOKEN_INDEX_CACHE:
        return _VERSE_TEXT_TOKEN_INDEX_CACHE[cache_key]

    index = []
    for item in load_bible_index(bible_path, max_window=max_window):
        quote_norm = item.get("norm") if isinstance(item.get("norm"), str) else ""
        if len(quote_norm) < min_quote_chars:
            continue
        quote_tokens = set(quote_norm.split())
        if not quote_tokens:
            continue
        index.append(
            {
                "ref": item["ref"],
                "text": item["text"],
                "norm": quote_norm,
                "tokens": quote_tokens,
            }
        )
    _VERSE_TEXT_TOKEN_INDEX_CACHE[cache_key] = index
    return index


def verse_text_candidates(asr_text: str, args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.no_verse_text_candidates:
        return []
    bible_path = Path(args.verse_text_bible)
    if not bible_path.exists():
        return []

    windows = token_windows(
        asr_text,
        min_words=args.verse_text_min_words,
        max_words=args.verse_text_max_words,
        stride=args.verse_text_stride,
        max_windows=args.verse_text_max_windows,
    )
    window_data = [
        {
            "index": index,
            "start": start,
            "end": end,
            "text": text,
            "tokens": set(text.split()),
        }
        for index, (start, end, text) in enumerate(windows)
    ]
    if not window_data:
        return []

    shortlist: dict[int, list[tuple[float, dict[str, Any]]]] = {item["index"]: [] for item in window_data}
    index = load_verse_text_token_index(bible_path, args.verse_text_bible_window, args.verse_text_min_quote_chars)
    for item in index:
        quote_norm = item["norm"]
        quote_tokens = item["tokens"]
        for window in window_data:
            common = len(window["tokens"] & quote_tokens)
            min_common = max(4, min(8, len(window["tokens"]) // 3))
            if common < min_common and quote_norm not in window["text"] and window["text"] not in quote_norm:
                continue
            overlap_score = common / max(1, min(len(window["tokens"]), len(quote_tokens)))
            if overlap_score < args.verse_text_min_token_overlap and quote_norm not in window["text"]:
                if score_quote_match(window["text"], quote_norm) < args.verse_text_min_score:
                    continue
            shortlist[window["index"]].append((overlap_score, item))

    per_window_hits: dict[int, list[dict[str, Any]]] = {item["index"]: [] for item in window_data}
    windows_by_index = {item["index"]: item for item in window_data}
    for window_index, items in shortlist.items():
        window = windows_by_index[window_index]
        for _overlap_score, item in sorted(items, key=lambda value: value[0], reverse=True)[
            : args.verse_text_fuzzy_candidates
        ]:
            quote_norm = item["norm"]
            score = 100.0 if quote_norm in window["text"] else score_quote_match(window["text"], quote_norm)
            if score >= args.verse_text_min_score:
                per_window_hits[window_index].append(
                    {
                        "ref": item["ref"],
                        "score": round(score, 1),
                        "text": item["text"],
                        "window_text": window["text"],
                        "window_start_token": window["start"],
                        "window_end_token": window["end"],
                        "context_hint": verse_text_context_hint(item["ref"], window["text"]),
                    }
                )

    by_ref: dict[str, dict[str, Any]] = {}
    for hits in per_window_hits.values():
        for candidate in sorted(hits, key=lambda item: (-item["score"], -item["context_hint"], item["ref"]))[
            : args.verse_text_top_per_window
        ]:
            current = by_ref.get(candidate["ref"])
            if current is None or candidate["score"] > current["score"]:
                by_ref[candidate["ref"]] = candidate
    candidates = sorted(by_ref.values(), key=lambda item: (-item["score"], item["ref"]))
    return candidates[: args.verse_text_top]


def verse_text_context_hint(ref: str, window_text: str) -> float:
    parts = parse_ref(ref)
    if parts is None:
        return 0.0
    normalized = normalize_quote_text(window_text)
    if parts.book == "Псалтирь" and re.search(rf"\b{parts.chapter}\b", normalized):
        if re.search(r"\b(?:псалом|псалма|стих)\b", normalized):
            return 15.0
    return 0.0


def parse_ref(value: object) -> RefParts | None:
    if not isinstance(value, str):
        return None
    match = REF_RE.match(value.strip())
    if not match:
        return None
    return RefParts(
        book=match.group(1).strip(),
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


def refs_match(expected_refs: list[str], detected_refs: list[str]) -> bool:
    expected = [ref for value in expected_refs if (ref := parse_ref(value))]
    detected = [ref for value in detected_refs if (ref := parse_ref(value))]
    return bool(expected and all(any(ref_covers(candidate, ref) for candidate in detected) for ref in expected))


def missing_refs(expected_refs: list[str], detected_refs: list[str]) -> list[str]:
    detected = [ref for value in detected_refs if (ref := parse_ref(value))]
    missing = []
    for ref in expected_refs:
        parsed = parse_ref(ref)
        if parsed is not None and not any(ref_covers(candidate, parsed) for candidate in detected):
            missing.append(ref)
    return missing


def numbered_book_slot(ref: str) -> tuple[str, int, int, int] | None:
    parsed = parse_ref(ref)
    if parsed is None:
        return None
    match = re.match(r"([1234])\s+(.+)", parsed.book)
    if not match:
        return None
    base_book = match.group(2)
    return (base_book, parsed.chapter, parsed.start_verse, parsed.end_verse)


def numbered_book_parts(ref: str) -> tuple[str, str, int, int, int, int] | None:
    parsed = parse_ref(ref)
    if parsed is None:
        return None
    match = re.match(r"([1234])\s+(.+)", parsed.book)
    if not match:
        return None
    number = match.group(1)
    base_book = match.group(2)
    return (number, base_book, parsed.chapter, parsed.start_verse, parsed.end_verse, parsed.end_verse - parsed.start_verse)


def john_epistle_slot(ref: str) -> tuple[int, int, int] | None:
    parsed = parse_ref(ref)
    if parsed is None or parsed.book not in JOHN_EPISTLES:
        return None
    return parsed.chapter, parsed.start_verse, parsed.end_verse


def suppress_ner_numbered_book_conflicts(ner_refs: list[str], fallback_refs: list[str]) -> list[str]:
    fallback_slots = {
        slot
        for ref in fallback_refs
        if (slot := numbered_book_slot(ref)) is not None
    }
    fallback_parts = [
        parts
        for ref in fallback_refs
        if (parts := numbered_book_parts(ref)) is not None
    ]
    result = []
    for ref in ner_refs:
        slot = numbered_book_slot(ref)
        if slot is not None and slot in fallback_slots and ref not in fallback_refs:
            continue
        parts = numbered_book_parts(ref)
        if parts is not None:
            number, base_book, chapter, start_verse, end_verse, _width = parts
            if any(
                fallback_number != number
                and fallback_base_book == base_book
                and fallback_chapter == chapter
                and fallback_start <= start_verse
                and fallback_end >= end_verse
                and (fallback_start, fallback_end) != (start_verse, end_verse)
                for fallback_number, fallback_base_book, fallback_chapter, fallback_start, fallback_end, _fallback_width in fallback_parts
            ):
                continue
        result.append(ref)
    return result


def suppress_ner_john_epistle_conflicts(ner_refs: list[str], fallback_refs: list[str]) -> list[str]:
    fallback_slots = {
        slot
        for ref in fallback_refs
        if (slot := john_epistle_slot(ref)) is not None
    }
    result = []
    for ref in ner_refs:
        parsed = parse_ref(ref)
        if parsed is not None and parsed.book == "Иоанн":
            slot = (parsed.chapter, parsed.start_verse, parsed.end_verse)
            if slot in fallback_slots:
                continue
        result.append(ref)
    return result


def looks_like_range_parsed_as_chapter_verse(ner_ref: RefParts, fallback_ref: RefParts) -> bool:
    return (
        ner_ref.book == fallback_ref.book
        and fallback_ref.start_verse < fallback_ref.end_verse
        and ner_ref.start_verse == ner_ref.end_verse
        and ner_ref.chapter == fallback_ref.start_verse
        and ner_ref.start_verse == fallback_ref.end_verse
    )


def suppress_ner_range_chapter_conflicts(ner_refs: list[str], fallback_refs: list[str]) -> list[str]:
    fallback_parts = [ref for value in fallback_refs if (ref := parse_ref(value)) is not None]
    result = []
    for ref in ner_refs:
        parsed = parse_ref(ref)
        if parsed is not None and any(
            looks_like_range_parsed_as_chapter_verse(parsed, fallback_ref) for fallback_ref in fallback_parts
        ):
            continue
        result.append(ref)
    return result


def suppress_ner_refs_covered_by_fallback(ner_refs: list[str], fallback_refs: list[str]) -> list[str]:
    fallback_parts = [ref for value in fallback_refs if (ref := parse_ref(value)) is not None]
    result = []
    for ref in ner_refs:
        parsed = parse_ref(ref)
        if parsed is not None and any(
            ref_covers(fallback_ref, parsed)
            and (fallback_ref.start_verse, fallback_ref.end_verse) != (parsed.start_verse, parsed.end_verse)
            for fallback_ref in fallback_parts
        ):
            continue
        result.append(ref)
    return result


def load_cases(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and isinstance(data.get("replay_cases"), list):
        return data["replay_cases"]
    if isinstance(data, list):
        return data
    raise ValueError(f"Expected replay case report or JSON list: {path}")


def transcript_path_for_case(case: dict[str, Any], transcripts_dir: Path) -> Path | None:
    source_file = normalize_source_path(case.get("source") or case.get("source_file"))
    if not source_file:
        return None
    direct = transcripts_dir / source_file
    if direct.exists():
        return direct
    matches = sorted(transcripts_dir.rglob(source_file))
    return matches[0] if matches else None


def normalized(value: str) -> str:
    value = value.casefold().replace("ё", "е")
    value = re.sub(r"[^0-9a-zа-я]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def infer_start(case: dict[str, Any], transcripts_dir: Path) -> float | None:
    start = case.get("start")
    if isinstance(start, int | float):
        return float(start)
    path = transcript_path_for_case(case, transcripts_dir)
    if path is None:
        return None
    utterances = load_utterances(path, prefer_srt=True)
    if not utterances:
        return None

    target_lines = []
    if isinstance(case.get("line"), int):
        target_lines.append(int(case["line"]))
    for line in case.get("cluster_lines") or []:
        if isinstance(line, int):
            target_lines.append(line)
    timed_utterances = [utterance for utterance in utterances if utterance.start is not None]
    if target_lines and timed_utterances:
        nearest = min(
            timed_utterances,
            key=lambda utterance: min(abs(utterance.source_line - line) for line in target_lines),
        )
        distance = min(abs(nearest.source_line - line) for line in target_lines)
        if distance <= 5:
            return nearest.start

    needles = []
    for span in case.get("span_refs") or []:
        if isinstance(span, dict) and span.get("text"):
            needles.append(normalized(str(span["text"])))
    for span in case.get("spans") or []:
        if span:
            needles.append(normalized(str(span)))
    item_text = normalized(str(case.get("text") or ""))
    if item_text:
        words = item_text.split()
        needles.extend(" ".join(words[i : i + 7]) for i in range(0, max(1, len(words) - 6), 5))

    needles = [needle for needle in needles if needle]
    target_line = case.get("line")
    matches = []
    for utterance in utterances:
        if utterance.start is None:
            continue
        haystack = normalized(utterance.text)
        if any(needle in haystack for needle in needles):
            matches.append(utterance)
    if not matches:
        return None
    if isinstance(target_line, int):
        return min(matches, key=lambda utterance: abs(utterance.source_line - target_line)).start
    return matches[0].start


def infer_cluster_audio_window(
    case: dict[str, Any],
    transcripts_dir: Path,
    fallback_duration: float,
    postroll: float,
    before: int,
    after: int,
) -> AudioWindow | None:
    path = transcript_path_for_case(case, transcripts_dir)
    if path is None:
        return None
    utterances = load_utterances(path, prefer_srt=True)
    if not utterances:
        return None

    target_lines = []
    if isinstance(case.get("line"), int):
        target_lines.append(int(case["line"]))
    for line in case.get("cluster_lines") or []:
        if isinstance(line, int):
            target_lines.append(line)
    if not target_lines:
        return None

    matching_indexes = [
        index
        for index, utterance in enumerate(utterances)
        if utterance.start is not None and utterance.source_line in set(target_lines)
    ]
    if not matching_indexes:
        return None

    first = max(0, min(matching_indexes) - before)
    last = min(len(utterances) - 1, max(matching_indexes) + after)
    start = utterances[first].start
    if start is None:
        previous_starts = [
            utterances[index].start
            for index in range(first + 1, len(utterances))
            if utterances[index].start is not None
        ]
        if not previous_starts:
            return None
        start = previous_starts[0]

    next_starts = [
        utterances[index].start
        for index in range(last + 1, len(utterances))
        if utterances[index].start is not None
    ]
    if not next_starts:
        return AudioWindow(start=float(start), duration=float(fallback_duration), source="fallback_duration")

    end = float(next_starts[0]) + postroll
    duration = max(1.0, end - float(start))
    duration = min(duration, float(fallback_duration))
    return AudioWindow(start=float(start), duration=duration, source="cluster_lines")


def infer_audio_window(case: dict[str, Any], args: argparse.Namespace) -> AudioWindow | None:
    if not args.use_cluster_duration:
        start = infer_start(case, Path(args.transcripts_dir))
        if start is None:
            return None
        return apply_audio_offset(
            AudioWindow(start=start, duration=float(args.duration), source="fixed_duration"),
            case,
        )

    window = infer_cluster_audio_window(
        case,
        Path(args.transcripts_dir),
        args.duration,
        args.postroll,
        args.cluster_before,
        args.cluster_after,
    )
    if window is not None:
        return apply_audio_offset(window, case)
    start = infer_start(case, Path(args.transcripts_dir))
    if start is None:
        return None
    return apply_audio_offset(
        AudioWindow(start=start, duration=float(args.duration), source="fixed_duration_fallback"),
        case,
    )


def extraction_duration(window: AudioWindow, preroll: float) -> float:
    return max(1.0, window.duration + min(float(preroll), window.start))


def find_local_audio(video_id: str, audio_dir: Path) -> Path | None:
    local_candidates = [
        audio_dir / f"{video_id}.wav",
        audio_dir / f"{video_id}.m4a",
        audio_dir / f"{video_id}.webm",
        audio_dir / f"{video_id}.opus",
        Path(".cache") / "whisper_runs" / video_id / "work" / f"{video_id}_16k_mono.wav",
    ]
    for candidate in local_candidates:
        if candidate.exists():
            return candidate

    work_dir = Path(".cache") / "whisper_runs" / video_id / "work"
    if work_dir.exists():
        audio_exts = {".mp3", ".m4a", ".webm", ".opus", ".wav", ".aac", ".flac", ".ogg"}
        files = sorted(
            [path for path in work_dir.iterdir() if path.suffix.lower() in audio_exts],
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        if files:
            return files[0]
    return None


def segment_path_for_case(case: dict[str, Any], segment_dir: Path, video_id: str, start: float, duration: float) -> Path:
    case_id = case.get("index")
    if case_id is None:
        case_id = case.get("line")
    return segment_dir / f"case_{case_id}_{video_id}_{int(start)}_{int(round(duration))}s.wav"


def is_usable_segment(path: Path) -> bool:
    return path.exists() and path.stat().st_size > 0


def yt_dlp_command() -> list[str]:
    if path := shutil.which("yt-dlp"):
        return [path]
    return [sys.executable, "-m", "yt_dlp"]


def download_audio(video_id: str, audio_dir: Path) -> Path:
    audio_dir.mkdir(parents=True, exist_ok=True)
    output_template = str(audio_dir / f"{video_id}.%(ext)s")
    command = [
        *yt_dlp_command(),
        "-f",
        "bestaudio/best",
        "-o",
        output_template,
        f"https://www.youtube.com/watch?v={video_id}",
    ]
    subprocess.run(command, check=True)
    downloaded = find_local_audio(video_id, audio_dir)
    if downloaded is None:
        raise RuntimeError(f"yt-dlp completed, but audio was not found for {video_id}")
    return downloaded


def ensure_audio(video_id: str, audio_dir: Path, allow_download: bool) -> Path:
    local = find_local_audio(video_id, audio_dir)
    if local:
        return local
    if not allow_download:
        raise RuntimeError("audio_missing")
    return download_audio(video_id, audio_dir)


def yt_dlp_audio_url(video_id: str) -> str:
    command = [
        *yt_dlp_command(),
        "-f",
        "bestaudio/best",
        "-g",
        f"https://www.youtube.com/watch?v={video_id}",
    ]
    output = subprocess.check_output(command, text=True).strip()
    urls = [line.strip() for line in output.splitlines() if line.strip()]
    if not urls:
        raise RuntimeError(f"yt-dlp did not return an audio URL for {video_id}")
    return urls[0]


def extract_segment(audio: Path, output: Path, start: float, duration: float, preroll: float) -> Path:
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is not installed")
    output.parent.mkdir(parents=True, exist_ok=True)
    start_arg = max(0.0, start - preroll)
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{start_arg:.3f}",
        "-t",
        f"{duration:.3f}",
        "-i",
        str(audio),
        "-ar",
        "16000",
        "-ac",
        "1",
        str(output),
    ]
    subprocess.run(command, check=True)
    return output


def download_stream_segment(video_id: str, output: Path, start: float, duration: float, preroll: float) -> Path:
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is not installed")
    output.parent.mkdir(parents=True, exist_ok=True)
    media_url = yt_dlp_audio_url(video_id)
    start_arg = max(0.0, start - preroll)
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{start_arg:.3f}",
        "-t",
        f"{duration:.3f}",
        "-i",
        media_url,
        "-ar",
        "16000",
        "-ac",
        "1",
        str(output),
    ]
    subprocess.run(command, check=True)
    return output


def detect_refs_for_wav(wav: Path, transcriber: Any, nlp: Any, args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    segments, info = transcriber.transcribe(wav)
    elapsed = time.monotonic() - started
    text = " ".join(segment["text"] for segment in segments).strip()
    chunk = TranscriptChunk(
        index=1,
        started_at=datetime.now().isoformat(timespec="seconds"),
        wav=str(wav),
        text=text,
        transcribed_at=datetime.now().isoformat(timespec="seconds"),
        asr_seconds=round(elapsed, 3),
        segments=segments,
    )
    chunks = [chunk]

    ner_refs = []
    detections = detect_refs(nlp, chunks, args.context_chunks, normalize_asr=not args.no_asr_normalize)
    for detection in detections:
        payload = resolve_detection_to_slide(detection)
        ref = str(payload.get("ref") or "").strip()
        if ref:
            ner_refs.append(ref)

    fallback_refs = []
    fallback_payloads = fallback_slide_payloads_from_chunks(
        chunks,
        args.context_chunks,
        normalize_asr=not args.no_asr_normalize,
    )
    for payload in fallback_payloads:
        ref = str(payload.get("ref") or "").strip()
        if ref:
            fallback_refs.append(ref)

    filtered_ner_refs = suppress_ner_numbered_book_conflicts(ner_refs, fallback_refs)
    filtered_ner_refs = suppress_ner_john_epistle_conflicts(filtered_ner_refs, fallback_refs)
    filtered_ner_refs = suppress_ner_range_chapter_conflicts(filtered_ner_refs, fallback_refs)
    filtered_ner_refs = suppress_ner_refs_covered_by_fallback(filtered_ner_refs, fallback_refs)

    detected_refs = []
    for ref in filtered_ner_refs + fallback_refs:
        if ref and ref not in detected_refs:
            detected_refs.append(ref)

    return {
        "asr_text": text,
        "asr_seconds": round(elapsed, 3),
        "whisper_info": info,
        "detections": detections,
        "detected_refs": detected_refs,
    }


def build_transcriber_args(args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(
        whisper_python=str(args.whisper_python) if args.whisper_python else None,
        whisper_model=args.whisper_model,
        language=args.language,
        whisper_device=args.whisper_device,
        compute_type=args.compute_type,
        beam_size=args.beam_size,
        no_vad=args.no_vad,
        whisper_initial_prompt=getattr(args, "whisper_initial_prompt", ""),
        bible_whisper_prompt=getattr(args, "bible_whisper_prompt", False),
        no_whisper_prompt=getattr(args, "no_whisper_prompt", False),
    )


def replay_case(case: dict[str, Any], nlp: Any, transcriber: Any, args: argparse.Namespace) -> dict[str, Any]:
    video_id = str(case.get("video_id") or "")
    expected_refs = [str(ref) for ref in case.get("expected_refs") or [] if parse_ref(ref)]
    audio_offset = audio_offset_for_case(case)
    if not video_id:
        return {"index": case.get("index"), "status": "skipped", "reason": "missing_video_id", "expected_refs": expected_refs}
    if not expected_refs:
        return {"index": case.get("index"), "status": "skipped", "reason": "missing_expected_refs", "video_id": video_id}

    window = infer_audio_window(case, args)
    if window is None:
        return {
            "index": case.get("index"),
            "status": "skipped",
            "reason": "missing_start",
            "video_id": video_id,
            "expected_refs": expected_refs,
            "audio_offset": audio_offset,
            "source": case.get("source"),
            "line": case.get("line"),
        }

    try:
        audio_duration = extraction_duration(window, args.preroll)
        segment_path = segment_path_for_case(case, Path(args.segment_dir), video_id, window.start, audio_duration)
        if is_usable_segment(segment_path):
            wav = segment_path
        elif audio := find_local_audio(video_id, Path(args.audio_dir)):
            wav = extract_segment(audio, segment_path, window.start, audio_duration, args.preroll)
        elif args.download_full_audio:
            audio = ensure_audio(video_id, Path(args.audio_dir), args.download)
            wav = extract_segment(audio, segment_path, window.start, audio_duration, args.preroll)
        elif args.download:
            wav = download_stream_segment(video_id, segment_path, window.start, audio_duration, args.preroll)
        else:
            raise RuntimeError("audio_missing")
        result = detect_refs_for_wav(wav, transcriber, nlp, args)
    except Exception as exc:
        return {
            "index": case.get("index"),
            "status": "error",
            "reason": str(exc),
            "video_id": video_id,
            "start": window.start,
            "duration": round(window.duration, 3),
            "audio_duration": round(audio_duration, 3),
            "audio_offset": audio_offset,
            "window_source": window.source,
            "expected_refs": expected_refs,
            "source": case.get("source"),
            "line": case.get("line"),
        }

    detected_refs = result["detected_refs"]
    missing = missing_refs(expected_refs, detected_refs)
    candidates = verse_text_candidates(result["asr_text"], args)
    return {
        "index": case.get("index"),
        "status": "matched" if not missing else "mismatched",
        "expected_refs": expected_refs,
        "detected_refs": detected_refs,
        "missing_refs": missing,
        "video_id": video_id,
        "start": round(window.start, 3),
        "duration": round(window.duration, 3),
        "audio_duration": round(audio_duration, 3),
        "audio_offset": audio_offset,
        "window_source": window.source,
        "source": case.get("source"),
        "line": case.get("line"),
        "segment": str(wav),
        "asr_text": result["asr_text"],
        "asr_seconds": result["asr_seconds"],
        "detections": result["detections"],
        "verse_text_candidates": candidates,
    }


def preflight_case(case: dict[str, Any], args: argparse.Namespace) -> tuple[dict[str, Any] | None, float | None]:
    video_id = str(case.get("video_id") or "")
    expected_refs = [str(ref) for ref in case.get("expected_refs") or [] if parse_ref(ref)]
    audio_offset = audio_offset_for_case(case)
    if not video_id:
        return {"index": case.get("index"), "status": "skipped", "reason": "missing_video_id", "expected_refs": expected_refs}, None
    if not expected_refs:
        return {"index": case.get("index"), "status": "skipped", "reason": "missing_expected_refs", "video_id": video_id}, None

    window = infer_audio_window(case, args)
    if window is None:
        return {
            "index": case.get("index"),
            "status": "skipped",
            "reason": "missing_start",
            "video_id": video_id,
            "expected_refs": expected_refs,
            "audio_offset": audio_offset,
            "source": case.get("source"),
            "line": case.get("line"),
        }, None

    audio_duration = extraction_duration(window, args.preroll)
    segment_path = segment_path_for_case(case, Path(args.segment_dir), video_id, window.start, audio_duration)
    if segment_path.exists() and not is_usable_segment(segment_path):
        return {
            "index": case.get("index"),
            "status": "skipped",
            "reason": "audio_segment_empty",
            "video_id": video_id,
            "start": round(window.start, 3),
            "duration": round(window.duration, 3),
            "audio_duration": round(audio_duration, 3),
            "audio_offset": audio_offset,
            "window_source": window.source,
            "expected_refs": expected_refs,
            "source": case.get("source"),
            "line": case.get("line"),
            "segment": str(segment_path),
        }, None

    if not args.download and find_local_audio(video_id, Path(args.audio_dir)) is None and not is_usable_segment(segment_path):
        return {
            "index": case.get("index"),
            "status": "skipped",
            "reason": "audio_missing",
            "video_id": video_id,
            "start": round(window.start, 3),
            "duration": round(window.duration, 3),
            "audio_duration": round(audio_duration, 3),
            "audio_offset": audio_offset,
            "window_source": window.source,
            "expected_refs": expected_refs,
            "source": case.get("source"),
            "line": case.get("line"),
        }, None

    return None, window.start


def summarize(results: list[dict[str, Any]]) -> dict[str, int]:
    counts = {}
    for result in results:
        status = str(result.get("status") or "unknown")
        counts[status] = counts.get(status, 0) + 1
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description="Replay annotated audio snippets through live Scripture recognition.")
    parser.add_argument("--cases", default=str(DEFAULT_CASES))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--transcripts-dir", default=str(DEFAULT_TRANSCRIPTS_DIR))
    parser.add_argument("--audio-dir", default=str(DEFAULT_AUDIO_DIR))
    parser.add_argument("--segment-dir", default=str(DEFAULT_SEGMENT_DIR))
    parser.add_argument("--start", type=int, default=1, help="1-based case position to start replay from.")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument("--preroll", type=float, default=4.0)
    parser.add_argument("--postroll", type=float, default=2.0)
    parser.add_argument("--cluster-before", type=int, default=1)
    parser.add_argument("--cluster-after", type=int, default=2)
    parser.add_argument(
        "--use-cluster-duration",
        action="store_true",
        help="Use subtitle cluster timing instead of a fixed --duration window when cluster lines are available.",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download only missing audio snippets by streaming direct YouTube audio URLs through ffmpeg.",
    )
    parser.add_argument(
        "--download-full-audio",
        action="store_true",
        help="With --download, cache full video audio before slicing. Uses much more traffic.",
    )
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
    parser.add_argument("--no-verse-text-candidates", action="store_true")
    parser.add_argument("--verse-text-bible", default=str(DEFAULT_BIBLE))
    parser.add_argument("--verse-text-top", type=int, default=5)
    parser.add_argument("--verse-text-top-per-window", type=int, default=2)
    parser.add_argument("--verse-text-min-score", type=float, default=82.0)
    parser.add_argument("--verse-text-min-words", type=int, default=7)
    parser.add_argument("--verse-text-max-words", type=int, default=28)
    parser.add_argument("--verse-text-stride", type=int, default=10)
    parser.add_argument("--verse-text-max-windows", type=int, default=8)
    parser.add_argument("--verse-text-bible-window", type=int, default=3)
    parser.add_argument("--verse-text-min-quote-chars", type=int, default=30)
    parser.add_argument("--verse-text-min-token-overlap", type=float, default=0.38)
    parser.add_argument("--verse-text-fuzzy-candidates", type=int, default=25)
    args = parser.parse_args()

    all_cases = load_cases(Path(args.cases))
    start = max(0, args.start - 1)
    cases = all_cases
    if start:
        cases = cases[start:]
    if args.limit:
        cases = cases[: args.limit]

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    nlp = None
    transcriber = None
    results: list[dict[str, Any]] = []
    stopped_by_user = False
    try:
        total_cases = len(all_cases)
        selected_total = len(cases)
        for selected_position, case in enumerate(cases, start=1):
            holdout_position = start + selected_position
            print(
                f"[{holdout_position}/{total_cases}] selected={selected_position}/{selected_total} index={case.get('index')} "
                f"expected={case.get('expected_refs')} video={case.get('video_id')}",
                flush=True,
            )
            preflight_result, _start = preflight_case(case, args)
            if preflight_result is not None:
                results.append(preflight_result)
                print(f"  {preflight_result.get('status')}: {preflight_result.get('reason')}", flush=True)
                output.write_text(
                    json.dumps({"summary": summarize(results), "results": results}, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                continue
            if nlp is None:
                nlp = load_spacy_model(Path(args.ner_model))
            if transcriber is None:
                transcriber = build_whisper_transcriber(build_transcriber_args(args))
            result = replay_case(case, nlp, transcriber, args)
            results.append(result)
            print(f"  {result.get('status')}: {result.get('detected_refs') or result.get('reason')}", flush=True)
            output.write_text(
                json.dumps({"summary": summarize(results), "results": results}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
    except KeyboardInterrupt:
        stopped_by_user = True
        print("\nОстановлено пользователем.", flush=True)
    finally:
        close_transcriber_safely(transcriber)

    payload = {"summary": summarize(results), "results": results}
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    for status, count in payload["summary"].items():
        print(f"{status}={count}")
    print(f"output={output}")
    return 130 if stopped_by_user else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nОстановлено пользователем.", flush=True)
        raise SystemExit(130)
