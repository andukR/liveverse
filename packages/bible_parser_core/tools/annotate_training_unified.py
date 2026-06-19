#!/usr/bin/env python3
"""Unified CLI annotator for Bible reference NER training data.

This combines the useful parts of the older annotators:
- candidate discovery from transcript text;
- interactive spaCy ``BIBLE_REF`` span annotation;
- reference/context shortcuts from ``annotate_training_data_cli.py``;
- optional audio playback by timestamp from Whisper cache or YouTube.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from bible_parser_core.verse_text_search import QuoteHit, search_quote

try:
    from autocompletion import book_completer
    from prompt_toolkit import prompt
except Exception:  # pragma: no cover - interactive convenience only
    book_completer = None
    prompt = input


CORE_ROOT = Path(__file__).resolve().parents[1]
EVAL_DATA_DIR = CORE_ROOT / "data" / "eval"

DEFAULT_TRANSCRIPTS_DIR = Path("transcripts/2024-2025")
DEFAULT_OUTPUT = EVAL_DATA_DIR / "spacy_train_manual.json"
DEFAULT_CANDIDATES = EVAL_DATA_DIR / "fragment_candidates.json"
DEFAULT_STATE = EVAL_DATA_DIR / ".annotate_training_unified_state.json"
DEFAULT_COUNTER_STATE = EVAL_DATA_DIR / ".annotate_training_counter.json"
DEFAULT_NER_MODEL = Path("bible_ner_model/model-best")
MAX_DISPLAY_NER_SPAN_CHARS = 320
MAX_DISPLAY_NER_SPAN_LINES = 6
DEFAULT_KEYWORDS = (
    "стих",
    "стихи",
    "глав",
    "книг",
    "псалом",
    "евангелие",
    "послание",
    "написано",
    "сказано",
    "пророк",
)
VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
TIMECODE_RE = re.compile(r"^(?:(\d{1,2}):)?(\d{1,2}):(\d{2})(?:[,.](\d{1,3}))?$")
SRT_INDEX_RE = re.compile(r"^\d+$")
SRT_RANGE_RE = re.compile(r"(.+?)\s+-->\s+(.+)")
ANSI_YELLOW = "\033[33;1m"
ANSI_CYAN = "\033[36;1m"
ANSI_RESET = "\033[0m"
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
STATUS_PAUSE_SECONDS = 7.5
SPOKEN_TIME_LABEL_RE = re.compile(
    r"^\s*(?:\d+\s+"
    r"(?:секунд[аы]?|минут[аы]?|час(?:а|ов)?|second|seconds|minute|minutes|hour|hours)\s*)+$",
    re.IGNORECASE,
)


@dataclass
class Utterance:
    text: str
    start: float | None = None
    source_line: int = 0


@dataclass(frozen=True)
class CandidateCluster:
    first: int
    last: int
    indexes: tuple[int, ...]


@dataclass(frozen=True)
class FragmentView:
    cluster: CandidateCluster
    start: int
    end: int


@dataclass(frozen=True)
class NerSpan:
    start: int
    end: int
    label: str
    text: str


def normalize_source_path(path: str | Path | None) -> str:
    return Path(path or "").name


def resolve_redo_filename(transcripts_dir: Path, redo: str | None) -> str | None:
    if not redo:
        return None
    requested = Path(redo).name
    if requested.endswith(".txt"):
        return requested
    matches = [
        path.name
        for path in transcripts_dir.rglob("*.txt")
        if path.name == requested or path.stem == requested
    ]
    if len(matches) == 1:
        return matches[0]
    return requested


def clear_screen() -> None:
    os.system("cls" if os.name == "nt" else "clear")


def is_cancel(value: str) -> bool:
    return value.lower() in {"c", "с", "о", "cancel", "отмена"}


def extract_video_id(path: Path) -> str | None:
    stem = path.stem
    if VIDEO_ID_RE.fullmatch(stem):
        return stem
    candidate = stem[-11:]
    return candidate if VIDEO_ID_RE.fullmatch(candidate) else None


def parse_timecode(value: str) -> float | None:
    match = TIMECODE_RE.match(value.strip())
    if not match:
        return None
    h_raw, m_raw, s_raw, ms_raw = match.groups()
    hours = int(h_raw or 0)
    minutes = int(m_raw)
    seconds = int(s_raw)
    millis = int((ms_raw or "0").ljust(3, "0")[:3])
    return hours * 3600 + minutes * 60 + seconds + millis / 1000


def format_time(seconds: float | None) -> str:
    if seconds is None:
        return "no-ts"
    seconds = max(0, float(seconds))
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def parse_txt_transcript(path: Path) -> list[Utterance]:
    lines = path.read_text(encoding="utf-8").splitlines()
    utterances: list[Utterance] = []
    current_time: float | None = None

    for line_no, raw_line in enumerate(lines):
        line = raw_line.strip()
        if not line:
            continue
        parsed_time = parse_timecode(line)
        if parsed_time is not None:
            current_time = parsed_time
            continue
        if SPOKEN_TIME_LABEL_RE.match(line):
            continue
        utterances.append(Utterance(text=line, start=current_time, source_line=line_no))
        current_time = None

    return utterances


def parse_srt(path: Path) -> list[Utterance]:
    lines = path.read_text(encoding="utf-8").splitlines()
    utterances: list[Utterance] = []
    index = 0

    while index < len(lines):
        line = lines[index].strip()
        if not line:
            index += 1
            continue
        if SRT_INDEX_RE.match(line):
            index += 1
            if index >= len(lines):
                break
            line = lines[index].strip()

        range_match = SRT_RANGE_RE.match(line)
        if not range_match:
            index += 1
            continue

        start = parse_timecode(range_match.group(1))
        index += 1
        text_lines = []
        while index < len(lines) and lines[index].strip():
            text_lines.append(lines[index].strip())
            index += 1
        text = " ".join(text_lines).strip()
        if text:
            utterances.append(Utterance(text=text, start=start, source_line=len(utterances)))

    return utterances


def normalize_alignment_text(text: str) -> str:
    words = re.findall(r"[0-9A-Za-zА-Яа-яЁё]+", text.lower().replace("ё", "е"))
    return " ".join(words)


def attach_timestamps_from_sidecar(utterances: list[Utterance], timed_utterances: list[Utterance]) -> list[Utterance]:
    """Attach SRT/Whisper start times to stable TXT lines without changing line numbering."""
    if not utterances or not timed_utterances:
        return utterances

    timed_norms = [normalize_alignment_text(item.text) for item in timed_utterances]
    cursor = 0

    for utterance in utterances:
        if utterance.start is not None:
            continue
        text_norm = normalize_alignment_text(utterance.text)
        if not text_norm:
            continue

        best_index: int | None = None
        best_score = 0.0
        for index in range(cursor, min(len(timed_utterances), cursor + 60)):
            timed_norm = timed_norms[index]
            if not timed_norm:
                continue
            if text_norm.startswith(timed_norm) or timed_norm in text_norm:
                best_index = index
                best_score = 1.0
                break

            text_probe = text_norm[: max(80, min(len(text_norm), len(timed_norm) * 2))]
            timed_probe = timed_norm[: max(40, min(len(timed_norm), len(text_probe)))]
            common_words = set(text_probe.split()).intersection(timed_probe.split())
            word_score = len(common_words) / max(1, len(timed_probe.split()))
            if word_score > best_score:
                best_index = index
                best_score = word_score

        if best_index is not None and best_score >= 0.45:
            utterance.start = timed_utterances[best_index].start
            cursor = best_index + 1

    return utterances


def looks_like_spoken_time_labels(utterances: list[Utterance]) -> bool:
    if not utterances:
        return False
    matches = sum(1 for item in utterances if SPOKEN_TIME_LABEL_RE.match(item.text))
    return matches / len(utterances) >= 0.8


def find_sidecar_srt(path: Path) -> Path | None:
    sidecar = path.with_suffix(".srt")
    return sidecar if sidecar.exists() else None


def find_whisper_srt(video_id: str | None) -> Path | None:
    if not video_id:
        return None
    root = Path(".cache") / "whisper_runs" / video_id
    if not root.exists():
        return None
    files = sorted(
        root.glob("*_transcript.srt"),
        key=lambda path: ("_16k_mono_transcript" in path.name, -path.stat().st_mtime),
    )
    return files[0] if files else None


def load_utterances(path: Path, prefer_srt: bool = True) -> list[Utterance]:
    video_id = extract_video_id(path)
    utterances = parse_txt_transcript(path)
    if prefer_srt:
        sidecar_srt = find_sidecar_srt(path)
        if sidecar_srt:
            timed_utterances = parse_srt(sidecar_srt)
            if timed_utterances and not looks_like_spoken_time_labels(timed_utterances):
                return attach_timestamps_from_sidecar(utterances, timed_utterances)
        srt_path = find_whisper_srt(video_id)
        if srt_path:
            timed_utterances = parse_srt(srt_path)
            if timed_utterances and not looks_like_spoken_time_labels(timed_utterances):
                return attach_timestamps_from_sidecar(utterances, timed_utterances)
    return utterances


def is_candidate(text: str, keywords: tuple[str, ...] = DEFAULT_KEYWORDS) -> bool:
    lower = text.lower()
    return any(keyword in lower for keyword in keywords)


def highlight_keywords(text: str, keywords: tuple[str, ...], use_color: bool = True) -> str:
    if not use_color:
        return text
    pattern = re.compile("(" + "|".join(re.escape(keyword) for keyword in keywords) + ")", re.IGNORECASE)
    return pattern.sub(f"{ANSI_YELLOW}\\1{ANSI_RESET}", text)


def highlight_ranges(text: str, ranges: list[tuple[int, int]], color: str, use_color: bool = True) -> str:
    if not use_color or not ranges:
        return text
    normalized: list[tuple[int, int]] = []
    for start, end in sorted(ranges):
        start = max(0, start)
        end = min(len(text), end)
        if start >= end:
            continue
        if normalized and start <= normalized[-1][1]:
            prev_start, prev_end = normalized[-1]
            normalized[-1] = (prev_start, max(prev_end, end))
        else:
            normalized.append((start, end))
    if not normalized:
        return text

    parts = []
    cursor = 0
    for start, end in normalized:
        parts.append(text[cursor:start])
        parts.append(f"{color}{text[start:end]}{ANSI_RESET}")
        cursor = end
    parts.append(text[cursor:])
    return "".join(parts)


def fragment_line_offsets(utterances: list[Utterance], start: int, end: int) -> dict[int, tuple[int, int]]:
    offsets = {}
    cursor = 0
    for index in range(start, end):
        text = utterances[index].text
        offsets[index] = (cursor, cursor + len(text))
        cursor += len(text) + 1
    return offsets


def predict_ner_spans(nlp: object | None, text: str) -> list[NerSpan]:
    if nlp is None or not text:
        return []
    doc = nlp(text)
    return [
        NerSpan(start=ent.start_char, end=ent.end_char, label=ent.label_, text=ent.text)
        for ent in doc.ents
        if ent.label_ == "BIBLE_REF"
    ]


def predict_line_ner_spans_as_fragment_spans(
    nlp: object | None,
    utterances: list[Utterance],
    start: int,
    end: int,
    indexes: set[int],
) -> list[NerSpan]:
    if nlp is None or not indexes:
        return []
    offsets = fragment_line_offsets(utterances, start, end)
    spans: list[NerSpan] = []
    for index in sorted(indexes.intersection(range(start, end))):
        line_start, _line_end = offsets[index]
        for span in predict_ner_spans(nlp, utterances[index].text):
            spans.append(
                NerSpan(
                    start=line_start + span.start,
                    end=line_start + span.end,
                    label=span.label,
                    text=span.text,
                )
            )
    return spans


def merge_ner_spans(spans: list[NerSpan]) -> list[NerSpan]:
    merged: list[NerSpan] = []
    seen = set()
    for span in spans:
        key = (span.start, span.end, span.label, span.text)
        if key in seen:
            continue
        seen.add(key)
        merged.append(span)
    return merged


def filter_display_ner_spans(
    utterances: list[Utterance],
    start: int,
    end: int,
    spans: list[NerSpan],
    max_chars: int = MAX_DISPLAY_NER_SPAN_CHARS,
    max_lines: int = MAX_DISPLAY_NER_SPAN_LINES,
) -> list[NerSpan]:
    if not spans:
        return []
    offsets = fragment_line_offsets(utterances, start, end)
    filtered: list[NerSpan] = []
    for span in spans:
        if len(span.text) > max_chars:
            continue
        touched_lines = 0
        for line_start, line_end in offsets.values():
            if span.start < line_end and span.end > line_start:
                touched_lines += 1
        if touched_lines <= max_lines:
            filtered.append(span)
    return filtered


def map_ner_spans_to_lines(
    utterances: list[Utterance],
    start: int,
    end: int,
    spans: list[NerSpan],
) -> tuple[dict[int, list[tuple[int, int]]], dict[int, list[NerSpan]]]:
    offsets = fragment_line_offsets(utterances, start, end)
    ranges_by_line: dict[int, list[tuple[int, int]]] = {}
    spans_by_line: dict[int, list[NerSpan]] = {}
    for span in spans:
        for index, (line_start, line_end) in offsets.items():
            if span.start >= line_end or span.end <= line_start:
                continue
            local_start = max(0, span.start - line_start)
            local_end = min(len(utterances[index].text), span.end - line_start)
            if local_start < local_end:
                ranges_by_line.setdefault(index, []).append((local_start, local_end))
                spans_by_line.setdefault(index, []).append(span)
    return ranges_by_line, spans_by_line


def format_ner_spans(
    utterances: list[Utterance],
    spans_by_line: dict[int, list[NerSpan]],
    use_color: bool = True,
) -> str:
    grouped: dict[tuple[int, int, str], tuple[NerSpan, set[int]]] = {}
    for index, spans in spans_by_line.items():
        for span in spans:
            key = (span.start, span.end, span.text)
            if key not in grouped:
                grouped[key] = (span, set())
            grouped[key][1].add(utterances[index].source_line)

    lines = []
    color_start = ANSI_CYAN if use_color else ""
    color_end = ANSI_RESET if use_color else ""
    for span, source_lines in sorted(grouped.values(), key=lambda item: (min(item[1]), item[0].start)):
        sorted_lines = sorted(source_lines)
        if len(sorted_lines) == 1:
            line_label = str(sorted_lines[0])
        else:
            line_label = f"{sorted_lines[0]}-{sorted_lines[-1]}"
        lines.append(f"модель {line_label}: {color_start}{span.text!r}{color_end}")
    return "\n".join(lines)


def render_fragment_lines(
    utterances: list[Utterance],
    start: int,
    end: int,
    key_indexes: tuple[int, ...],
    model_indexes: tuple[int, ...] = (),
    model_ranges_by_line: dict[int, list[tuple[int, int]]] | None = None,
    keywords: tuple[str, ...] = DEFAULT_KEYWORDS,
    use_color: bool = True,
) -> str:
    key_set = set(key_indexes)
    model_set = set(model_indexes)
    model_ranges_by_line = model_ranges_by_line or {}
    width = max(4, max((len(str(item.source_line)) for item in utterances[start:end]), default=1))
    lines = []
    for index in range(start, end):
        if index in key_set and index in model_set:
            marker = "!"
        elif index in model_set:
            marker = "м"
        elif index in key_set:
            marker = "*"
        else:
            marker = " "
        item = utterances[index]
        if index in model_ranges_by_line:
            text = highlight_ranges(item.text, model_ranges_by_line[index], ANSI_CYAN, use_color=use_color)
        else:
            text = highlight_keywords(item.text, keywords, use_color=use_color)
        lines.append(f"{marker} {item.source_line:>{width}} | {text}")
    return "\n".join(lines)


def clean_pasted_span(value: str) -> str:
    value = ANSI_RE.sub("", value)
    cleaned_lines = []
    for line in value.splitlines():
        line = re.sub(r"^\s*[*!мm]?\s*\d+\s*\|\s?", "", line)
        if line.strip():
            cleaned_lines.append(line.strip())
    return re.sub(r"\s+", " ", " ".join(cleaned_lines)).strip()


def find_next_unused_span(text: str, selected: str, entities: list[list]) -> int:
    search_from = 0
    while True:
        start = text.find(selected, search_from)
        if start == -1:
            return -1
        end = start + len(selected)
        overlaps = any(start < entity[1] and end > entity[0] for entity in entities)
        if not overlaps:
            return start
        search_from = start + 1


def print_quote_hits(hits: list[QuoteHit]) -> None:
    if not hits:
        print("Похожих мест не найдено.")
        return
    for index, hit in enumerate(hits, start=1):
        text = re.sub(r"\s+", " ", hit.text).strip()
        if len(text) > 260:
            text = text[:257].rstrip() + "..."
        print(f"{index}. {hit.ref}  score={hit.score:.1f}")
        print(f"   {text}")


def build_fragment(utterances: list[Utterance], index: int, before: int, after: int) -> tuple[int, int, str]:
    start = max(0, index - before)
    end = min(len(utterances), index + after + 1)
    text = " ".join(item.text for item in utterances[start:end]).strip()
    return start, end, text


def build_cluster_fragment(
    utterances: list[Utterance],
    cluster: CandidateCluster,
    before: int,
    after: int,
) -> tuple[int, int, str]:
    start = max(0, cluster.first - before)
    end = min(len(utterances), cluster.last + after + 1)
    text = " ".join(item.text for item in utterances[start:end]).strip()
    return start, end, text


def line_range_to_indexes(
    utterances: list[Utterance],
    line_start: int,
    line_end: int,
    current_start: int,
    current_end: int,
) -> tuple[int, int] | None:
    if line_end < line_start:
        line_start, line_end = line_end, line_start
    indexes = [
        index
        for index in range(current_start, current_end)
        if line_start <= utterances[index].source_line <= line_end
    ]
    if not indexes:
        return None
    return min(indexes), max(indexes) + 1


def cluster_candidate_indexes(indexes: list[int], gap: int) -> list[CandidateCluster]:
    if not indexes:
        return []

    clusters: list[CandidateCluster] = []
    current = [indexes[0]]
    for index in indexes[1:]:
        if index - current[-1] <= gap + 1:
            current.append(index)
        else:
            clusters.append(CandidateCluster(first=current[0], last=current[-1], indexes=tuple(current)))
            current = [index]
    clusters.append(CandidateCluster(first=current[0], last=current[-1], indexes=tuple(current)))
    return clusters


def build_fragment_views(
    utterances: list[Utterance],
    clusters: list[CandidateCluster],
    before: int,
    after: int,
) -> list[FragmentView]:
    views: list[FragmentView] = []
    for cluster in clusters:
        start = max(0, cluster.first - before)
        end = min(len(utterances), cluster.last + after + 1)
        views.append(FragmentView(cluster=cluster, start=start, end=end))
    return views


def first_fragment_position_after(views: list[FragmentView], utterances: list[Utterance], source_line: int | None) -> int:
    if source_line is None:
        return 0
    for position, view in enumerate(views):
        if utterances[view.cluster.first].source_line > source_line:
            return position
    return len(views)


def nearest_fragment_position(views: list[FragmentView], utterances: list[Utterance], source_line: int) -> int:
    best_position = 0
    best_distance: int | None = None
    for position, view in enumerate(views):
        distance = abs(utterances[view.cluster.first].source_line - source_line)
        if best_distance is None or distance < best_distance:
            best_position = position
            best_distance = distance
    return best_position


def find_local_audio(video_id: str | None) -> Path | None:
    if not video_id:
        return None
    work_dir = Path(".cache") / "whisper_runs" / video_id / "work"
    if not work_dir.exists():
        return None
    preferred = sorted(
        work_dir.glob("*_16k_mono.wav"),
        key=lambda path: ("_16k_mono_16k_mono" in path.name, -path.stat().st_mtime),
    )
    if preferred:
        return preferred[0]
    audio_exts = (".mp3", ".m4a", ".webm", ".opus", ".wav", ".aac", ".flac", ".ogg")
    files = sorted(
        [path for path in work_dir.iterdir() if path.suffix.lower() in audio_exts],
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    return files[0] if files else None


def play_audio(video_id: str | None, start: float | None, duration: int, preroll: float = 0.0) -> str:
    if start is None:
        print(
            "Нет таймкода для этого фрагмента. Команда зв работает, когда для видео "
            "есть Whisper SRT-кэш или исходный transcript содержит таймкоды."
        )
        return "no_timestamp"
    local_audio = find_local_audio(video_id)
    start_arg = f"{max(0.0, float(start) - float(preroll)):.3f}"

    if local_audio and shutil.which("ffplay"):
        subprocess.Popen(
            ["ffplay", "-nodisp", "-autoexit", "-ss", start_arg, "-t", str(duration), str(local_audio)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        print(f"звук из локального аудио: {local_audio}")
        return "played"

    if video_id and shutil.which("mpv"):
        url = f"https://www.youtube.com/watch?v={video_id}"
        subprocess.Popen(
            ["mpv", url, "--no-video", f"--start={start_arg}", f"--length={duration}", "--quiet"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        print(f"звук с YouTube: https://youtu.be/{video_id}?t={start_arg}")
        return "played"

    print("Не найден ffplay/mpv или audio/video_id.")
    return "missing_player"


def load_json_list(path: Path) -> list[dict]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        backup = path.with_suffix(path.suffix + ".bad")
        shutil.copy2(path, backup)
        raise RuntimeError(f"JSON повреждён: {path}. Backup: {backup}")
    if not isinstance(data, list):
        raise RuntimeError(f"Ожидался JSON-list: {path}")
    return data


def save_json_list(path: Path, data: list[dict]) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_path.replace(path)


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def make_session_id() -> str:
    return datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")


def stamp_annotation(item: dict, session_id: str) -> dict:
    stamped = dict(item)
    stamped.setdefault("created_at", now_iso())
    stamped.setdefault("session_id", session_id)
    return stamped


def load_video_metadata_for_transcript(transcript_path: Path, video_id: str | None) -> dict:
    metadata_paths = [transcript_path.with_suffix(".json")]
    if video_id:
        metadata_paths.append(Path(".cache") / "rodnik_uploads_playlist.json")

    for path in metadata_paths:
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            if not video_id or data.get("video_id") == video_id:
                return data
        if isinstance(data, list) and video_id:
            for item in data:
                if isinstance(item, dict) and item.get("video_id") == video_id:
                    return item
    return {}


def format_video_published_date(metadata: dict) -> str:
    published_at = metadata.get("published_at")
    if not isinstance(published_at, str) or not published_at:
        return "no-date"
    date_part = published_at.split("T", 1)[0].strip()
    return date_part or "no-date"


def add_video_metadata(item: dict, transcript_path: Path, video_id: str | None) -> dict:
    metadata = load_video_metadata_for_transcript(transcript_path, video_id)
    enriched = dict(item)
    published_at = metadata.get("published_at")
    title = metadata.get("title")
    if isinstance(published_at, str) and published_at:
        enriched.setdefault("published_at", published_at)
    if isinstance(title, str) and title:
        enriched.setdefault("video_title", title)
    return enriched


def parse_iso_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.astimezone()
    return parsed


def load_counter_state(path: Path) -> dict:
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            data = {}
        if isinstance(data, dict) and data.get("reset_at"):
            return data
    data = {"reset_at": now_iso()}
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return data


def reset_annotation_counter(path: Path) -> dict:
    data = {"reset_at": now_iso()}
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return data


def counter_records(annotated: list[dict], reset_at: str | None) -> list[dict]:
    reset_dt = parse_iso_datetime(reset_at)
    if reset_dt is None:
        return []
    records = []
    for item in annotated:
        created_at = parse_iso_datetime(item.get("created_at") if isinstance(item.get("created_at"), str) else None)
        if created_at and created_at.astimezone() >= reset_dt.astimezone():
            records.append(item)
    return records


def print_annotation_counter(annotated: list[dict], counter_state: dict) -> None:
    records = counter_records(annotated, counter_state.get("reset_at"))
    positive = sum(1 for item in records if item.get("entities"))
    negative = len(records) - positive
    entities = sum(len(item.get("entities") or []) for item in records)
    print(f"Счётчик с {counter_state.get('reset_at')}:")
    print(f"разметок={len(records)} positive={positive} negative={negative} entities={entities}")
    by_source: dict[str, int] = {}
    for item in records:
        source = normalize_source_path(item.get("source")) or "(no source)"
        by_source[source] = by_source.get(source, 0) + 1
    if by_source:
        print("по файлам:")
        for source, count in by_source.items():
            print(f"- {source}: {count}")


def annotation_counter_summary(annotated: list[dict], counter_state: dict) -> str:
    records = counter_records(annotated, counter_state.get("reset_at"))
    positive = sum(1 for item in records if item.get("entities"))
    negative = len(records) - positive
    entities = sum(len(item.get("entities") or []) for item in records)
    return f"счётчик: разметок={len(records)} positive={positive} negative={negative} entities={entities}"


def remove_items_for_source(path: Path, filename: str) -> int:
    data = load_json_list(path)
    kept = [item for item in data if normalize_source_path(item.get("source")) != filename]
    removed = len(data) - len(kept)
    if removed:
        save_json_list(path, kept)
    return removed


def remove_items_for_source_from_line(path: Path, filename: str, line: int, inclusive: bool) -> int:
    data = load_json_list(path)

    def should_remove(item: dict) -> bool:
        if normalize_source_path(item.get("source")) != filename:
            return False
        item_line = item.get("line")
        if not isinstance(item_line, int):
            return False
        return item_line >= line if inclusive else item_line > line

    kept = [item for item in data if not should_remove(item)]
    removed = len(data) - len(kept)
    if removed:
        save_json_list(path, kept)
    return removed


def replace_annotation_for_line(annotated: list[dict], basename: str, line: int, item: dict) -> list[dict]:
    return [
        old
        for old in annotated
        if not (normalize_source_path(old.get("source")) == basename and old.get("line") == line)
    ] + [item]


def pop_last_annotation_for_source(annotated: list[dict], filename: str) -> tuple[list[dict], dict | None]:
    for index in range(len(annotated) - 1, -1, -1):
        if normalize_source_path(annotated[index].get("source")) == filename:
            removed = annotated[index]
            return annotated[:index] + annotated[index + 1 :], removed
    return annotated, None


def annotation_entity_texts(item: dict) -> list[dict]:
    text = item.get("text") or ""
    span_refs = item.get("span_refs") or []
    span_ref_by_range = {
        (span.get("start"), span.get("end"), span.get("label")): span
        for span in span_refs
        if isinstance(span, dict)
    }
    entities = []
    for entity in item.get("entities") or []:
        if not (isinstance(entity, list) and len(entity) == 3):
            entities.append({"error": f"bad entity shape: {entity!r}"})
            continue
        start, end, label = entity
        if not (isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= len(text)):
            entities.append({"error": f"bad entity bounds: {entity!r}"})
            continue
        span_ref = span_ref_by_range.get((start, end, label), {})
        entities.append(
            {
                "label": label,
                "text": text[start:end],
                "ref": span_ref.get("ref"),
                "start": start,
                "end": end,
            }
        )
    return entities


def print_last_annotations(annotated: list[dict], filename: str, count: int = 2) -> None:
    matching = [
        item
        for item in annotated
        if normalize_source_path(item.get("source")) == filename
    ][-count:]
    if not matching:
        print(f"Для {filename} ещё нет сохранённых разметок.")
        return

    print(f"Последние разметки {filename}:")
    for offset, item in enumerate(matching, start=1):
        ref = item.get("ref")
        passage_ref = item.get("passage_ref")
        kind = item.get("kind")
        cluster_lines = item.get("cluster_lines")
        header = f"{offset}. line={item.get('line')}"
        if isinstance(cluster_lines, list) and cluster_lines:
            header += f" cluster_lines={cluster_lines}"
        if kind:
            header += f" kind={kind}"
        if ref:
            header += f" ref={ref}"
        if passage_ref:
            header += f" passage_ref={passage_ref}"
        print(header)

        entities = annotation_entity_texts(item)
        if not entities:
            print("   entities: []")
            text = str(item.get("text") or "").strip()
            if text:
                preview = " ".join(text.split())
                if len(preview) > 220:
                    preview = preview[:217].rstrip() + "..."
                print(f"   text: {preview!r}")
        for entity_index, entity in enumerate(entities, start=1):
            if "error" in entity:
                print(f"   {entity_index}. ERROR {entity['error']}")
                continue
            ref_part = f" -> {entity['ref']}" if entity.get("ref") else ""
            print(f"   {entity_index}. {entity['label']}: {entity['text']!r}{ref_part}")


def annotation_matches_fragment(item: dict, filename: str, key_lines: set[int]) -> bool:
    if normalize_source_path(item.get("source")) != filename:
        return False
    cluster_lines = item.get("cluster_lines")
    if isinstance(cluster_lines, list):
        return any(isinstance(line, int) and line in key_lines for line in cluster_lines)
    item_line = item.get("line")
    return isinstance(item_line, int) and item_line in key_lines


def find_last_completed_fragment_annotation(
    annotated: list[dict],
    filename: str,
    utterances: list[Utterance],
    fragment_views: list[FragmentView],
) -> tuple[int | None, dict | None, int | None, str]:
    if not fragment_views:
        return None, None, None, "no_fragments"

    matched_indexes: list[int] = []
    last_match: tuple[int, dict] | None = None
    for fragment_index, view in enumerate(fragment_views):
        key_lines = {utterances[index].source_line for index in view.cluster.indexes}
        fragment_matches = [
            (annotation_index, item)
            for annotation_index, item in enumerate(annotated)
            if annotation_matches_fragment(item, filename, key_lines)
        ]
        if not fragment_matches:
            continue
        matched_indexes.append(fragment_index)
        last_match = fragment_matches[-1]

    if len(matched_indexes) != len(fragment_views):
        return None, None, None, f"not_complete:{len(matched_indexes)}/{len(fragment_views)}"
    if matched_indexes[-1] != len(fragment_views) - 1 or last_match is None:
        return None, None, None, "last_fragment_not_annotated"
    last_fragment_line = utterances[fragment_views[-1].cluster.first].source_line
    return last_match[0], last_match[1], last_fragment_line, "complete"


def save_state(
    path: Path,
    source: Path,
    line: int,
    ref: str | None = None,
    passage_ref: str | None = None,
) -> None:
    payload = {
        "source": str(source),
        "filename": source.name,
        "line": line,
        "ref": ref,
        "passage_ref": passage_ref,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def last_annotation_position(annotated: list[dict]) -> tuple[str, int] | None:
    for item in reversed(annotated):
        source = item.get("source")
        line = item.get("line")
        if source and isinstance(line, int):
            return normalize_source_path(source), line
    return None


def last_ref_before(annotated: list[dict], filename: str, line: int | None) -> str | None:
    best_line = -1
    best_ref = None
    for item in annotated:
        if normalize_source_path(item.get("source")) != filename:
            continue
        item_line = item.get("line")
        item_ref = item.get("ref")
        if not isinstance(item_line, int) or not item_ref:
            continue
        if line is not None and item_line > line:
            continue
        if item_line >= best_line:
            best_line = item_line
            best_ref = item_ref
    return best_ref


def last_passage_ref_before(annotated: list[dict], filename: str, line: int | None) -> str | None:
    best_line = -1
    best_ref = None
    for item in annotated:
        if normalize_source_path(item.get("source")) != filename:
            continue
        item_line = item.get("line")
        item_ref = item.get("passage_ref")
        if not isinstance(item_line, int) or not item_ref:
            continue
        if line is not None and item_line > line:
            continue
        if item_line >= best_line:
            best_line = item_line
            best_ref = item_ref
    return best_ref


def state_ref_for_file(path: Path, filename: str) -> str | None:
    if not path.exists():
        return None
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    if state.get("filename") != filename:
        return None
    ref = state.get("ref")
    return ref if isinstance(ref, str) and ref.strip() else None


def state_passage_ref_for_file(path: Path, filename: str) -> str | None:
    if not path.exists():
        return None
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    if state.get("filename") != filename:
        return None
    ref = state.get("passage_ref")
    return ref if isinstance(ref, str) and ref.strip() else None


def parse_set_ref_command(raw: str) -> str | None:
    prefixes = ("сс ", "ссылка ", "ref ")
    ref_raw = None
    for prefix in prefixes:
        if raw.startswith(prefix):
            ref_raw = raw[len(prefix) :].strip()
            break
    if ref_raw is None:
        return None
    ref_raw = re.sub(r"\s+set\s+active\s*$", "", ref_raw, flags=re.IGNORECASE).strip()
    ref_raw = re.sub(r"\s+установить\s+active\s*$", "", ref_raw, flags=re.IGNORECASE).strip()
    return ref_raw or None


def parse_set_passage_command(raw: str) -> str | None:
    prefixes = ("passage ", "отр ", "отрывок ")
    for prefix in prefixes:
        if raw.startswith(prefix):
            ref_raw = raw[len(prefix) :].strip()
            return ref_raw or None
    return None


def parse_same_ref(value: str) -> bool:
    return value.strip().lower() in {"", "=", "same", "такой же", "тот же", "та", "тж"}


def is_range_ref(ref: str | None) -> bool:
    return bool(ref and re.search(r"\d+:\d+\s*-\s*\d+", ref))


def resolve_verse_only_in_passage(passage_ref: str | None, verse_part: str) -> tuple[bool, str | None]:
    if not passage_ref:
        return False, None
    passage_match = re.match(
        r"^(.+?)\s+(\d+):(\d+)\s*-\s*(?:(\d+):)?(\d+)$",
        passage_ref.strip(),
    )
    if not passage_match:
        return False, None

    book, start_chapter, start_verse, end_chapter, end_verse = passage_match.groups()
    end_chapter = end_chapter or start_chapter
    if start_chapter == end_chapter:
        return True, f"{book.strip()} {start_chapter}:{verse_part}"

    verse_match = re.match(r"^(\d+)(?:-(\d+))?$", verse_part.strip())
    if not verse_match:
        return True, None
    verse_start = int(verse_match.group(1))
    verse_end = int(verse_match.group(2) or verse_match.group(1))
    passage_start_verse = int(start_verse)
    passage_end_verse = int(end_verse)

    if verse_end <= passage_end_verse:
        return True, f"{book.strip()} {end_chapter}:{verse_part}"
    if verse_start >= passage_start_verse:
        return True, f"{book.strip()} {start_chapter}:{verse_part}"
    return True, None


def add_fragment_candidate(path: Path, text: str, source: Path, line: int, reason: str, ref: str | None = None) -> None:
    data = load_json_list(path)
    item = {"text": text, "source": str(source), "line": line, "reason": reason}
    if ref:
        item["ref"] = ref
    if item not in data:
        data.append(item)
        save_json_list(path, data)
        print(f"кандидат сохранён: {reason}")


def resolve_ref(
    raw: str,
    last_book: str | None,
    last_chapter: str | None,
    today_ref: str | None,
    passage_ref: str | None = None,
) -> tuple[str | None, str | None]:
    match_verse_word = re.match(r"^(?:стих|стихи|ст\.?|v)\s+(\d+(?:-\d+)?)$", raw, re.IGNORECASE)
    match_word_verse = re.match(r"^(\d+(?:-\d+)?)\s+(?:стих|стихи|ст\.?)$", raw, re.IGNORECASE)
    verse_match = match_verse_word or match_word_verse
    if verse_match and passage_ref:
        passage_handled, passage_resolved = resolve_verse_only_in_passage(passage_ref, verse_match.group(1))
        if passage_resolved:
            return passage_resolved, today_ref
        if passage_handled:
            return None, today_ref
        passage_book, passage_chapter = update_last_context(passage_ref, None, None)
        if passage_book and passage_chapter:
            return f"{passage_book} {passage_chapter}:{verse_match.group(1)}", today_ref
    if verse_match and last_book and last_chapter:
        return f"{last_book} {last_chapter}:{verse_match.group(1)}", today_ref

    if raw.lower().startswith("сегодняшний"):
        match = re.match(r"^сегодняшний(?:\s+([А-Яа-яЁё\d ]+?)\s+)?(\d+:\d+(?:-\d+)?)$", raw)
        if match:
            book_part, verses_part = match.groups()
            if book_part:
                return f"{book_part.strip()} {verses_part}", f"{book_part.strip()} {verses_part}"
            if last_book:
                return f"{last_book} {verses_part}", f"{last_book} {verses_part}"
            if today_ref:
                return today_ref, today_ref
        return None, today_ref

    match_book_chapter = re.match(r"^к\s+г:(.+)$", raw)
    match_book = re.match(r"^к\s+(\d+:.+)$", raw)
    match_chapter = re.match(r"^(.+?)\s+г:(.+)$", raw)

    if match_book_chapter and last_book and last_chapter:
        return f"{last_book} {last_chapter}:{match_book_chapter.group(1)}", today_ref
    if match_book and last_book:
        return f"{last_book} {match_book.group(1)}", today_ref
    if match_chapter and last_chapter:
        return f"{match_chapter.group(1)} {last_chapter}:{match_chapter.group(2)}", today_ref
    return raw, today_ref


def update_last_context(ref: str | None, last_book: str | None, last_chapter: str | None) -> tuple[str | None, str | None]:
    if not ref:
        return last_book, last_chapter
    match = re.match(r"^([А-Яа-яЁё\d ]+?)\s+(\d+):", ref)
    if match:
        return match.group(1).strip(), match.group(2).strip()
    match = re.match(r"^([А-Яа-яЁё\d ]+?)\s+(\d+)(?:\s*$|\s*-)", ref)
    if match:
        return match.group(1).strip(), match.group(2).strip()
    return last_book, last_chapter


def prompt_input(message: str, use_completer: bool = False) -> str:
    if use_completer and book_completer is not None:
        return prompt(message, completer=book_completer).strip()
    return prompt(message).strip()


def download_timestamps_for_video(video_id: str | None, transcripts_dir: Path) -> bool:
    if not video_id:
        print("Нельзя скачать таймкоды: video_id не найден.")
        return False
    script = Path("sync_rodnik_transcripts.py")
    if not script.exists():
        print(f"Скрипт синхронизации не найден: {script}")
        return False

    choice = prompt_input(
        f"Скачать таймкоды для {video_id}? Ввод да / н нет: "
    ).strip().lower()
    if choice in {"н", "нет", "n", "no", "о", "отмена"}:
        print("Скачивание таймкодов отменено.")
        return False

    command = [
        sys.executable,
        str(script),
        "--outdir",
        str(transcripts_dir),
        "--fill-timestamps",
        "--video-id",
        video_id,
        "--retry-skipped",
    ]
    print("Запускаю: " + " ".join(command))
    result = subprocess.run(command, check=False)
    if result.returncode != 0:
        print(f"Скачивание таймкодов завершилось с ошибкой: код {result.returncode}")
        return False
    return True


def refresh_transcript_text_for_video(video_id: str | None, transcripts_dir: Path) -> bool:
    if not video_id:
        print("Нельзя обновить субтитры: video_id не найден.")
        return False
    script = Path("sync_rodnik_transcripts.py")
    if not script.exists():
        print(f"Скрипт синхронизации не найден: {script}")
        return False

    command = [
        sys.executable,
        str(script),
        "--outdir",
        str(transcripts_dir),
        "--refresh-text",
        "--video-id",
        video_id,
        "--retry-skipped",
    ]
    print("Обновляю неразмеченный transcript: " + " ".join(command))
    result = subprocess.run(command, check=False)
    if result.returncode != 0:
        print(f"Обновление transcript завершилось с ошибкой: код {result.returncode}")
        return False
    return True


def sync_missing_transcripts(args: argparse.Namespace, transcripts_dir: Path) -> bool:
    script = Path("sync_rodnik_transcripts.py")
    if not script.exists():
        print(f"Скрипт синхронизации не найден: {script}")
        return False

    before_files = {path.resolve() for path in transcripts_dir.rglob("*.txt")}
    command = [
        sys.executable,
        str(script),
        "--outdir",
        str(transcripts_dir),
        "--methods",
        args.sync_methods,
        "--delay",
        str(args.sync_delay),
    ]
    if args.sync_max_videos:
        command.extend(["--max-videos", str(args.sync_max_videos)])
    if args.sync_retry_skipped:
        command.append("--retry-skipped")
    if args.sync_keep_going_on_ip_blocked:
        command.append("--keep-going-on-ip-blocked")

    print("Локальные файлы закончились. Запускаю синхронизацию: " + " ".join(command))
    result = subprocess.run(command, check=False)
    if result.returncode != 0:
        print(f"Синхронизация завершилась с ошибкой: код {result.returncode}")
        return False

    after_files = {path.resolve() for path in transcripts_dir.rglob("*.txt")}
    new_files = sorted(after_files - before_files)
    if not new_files:
        print("Синхронизация не добавила новых .txt файлов.")
        return False

    print("Добавлены новые файлы субтитров:")
    for path in new_files:
        print(f"  {path.relative_to(Path.cwd())}")
    return True


def argv_for_restart(filename: str, start_after_line: int) -> list[str]:
    argv = [sys.argv[0]]
    skip_next = False
    for arg in sys.argv[1:]:
        if skip_next:
            skip_next = False
            continue
        if arg in {"--redo", "--start-after-line", "--resume-last"}:
            skip_next = arg in {"--redo", "--start-after-line"}
            continue
        if arg.startswith("--redo=") or arg.startswith("--start-after-line="):
            continue
        argv.append(arg)
    argv.extend(["--redo", filename, "--start-after-line", str(start_after_line)])
    return argv


def load_ner_pipeline(args: argparse.Namespace) -> object | None:
    if args.no_ner:
        return None
    model_path = Path(args.ner_model)
    if not model_path.exists():
        print(f"NER-модель не найдена, подсветка отключена: {model_path}")
        return None
    try:
        import spacy
    except ImportError:
        print("spaCy не установлен, NER-подсветка отключена.")
        return None
    print(f"Загрузка NER-модели: {model_path}")
    return spacy.load(model_path)


def ner_candidate_indexes(nlp: object | None, utterances: list[Utterance]) -> set[int]:
    if nlp is None:
        return set()
    indexes = set()
    for index, utterance in enumerate(utterances):
        if predict_ner_spans(nlp, utterance.text):
            indexes.add(index)
    return indexes


def candidate_indexes_for_utterances(nlp: object | None, utterances: list[Utterance]) -> tuple[list[int], set[int], set[int]]:
    keyword_indexes = {index for index, item in enumerate(utterances) if is_candidate(item.text)}
    model_indexes = ner_candidate_indexes(nlp, utterances)
    return sorted(keyword_indexes | model_indexes), keyword_indexes, model_indexes


def maybe_seed_passage_ref(passage_ref: str | None, ref: str | None) -> str | None:
    if passage_ref or not ref:
        return passage_ref
    return ref


def annotate(args: argparse.Namespace) -> None:
    transcripts_dir = Path(args.transcripts_dir)
    output = Path(args.output)
    candidates_path = Path(args.candidates)
    annotated = load_json_list(output)
    counter_state = load_counter_state(DEFAULT_COUNTER_STATE)
    files = sorted(transcripts_dir.rglob("*.txt"))
    redo_filename = resolve_redo_filename(transcripts_dir, args.redo)
    ner_nlp = load_ner_pipeline(args)

    if args.force and redo_filename:
        before = len(annotated)
        annotated = [item for item in annotated if normalize_source_path(item.get("source")) != redo_filename]
        save_json_list(output, annotated)
        print(f"Removed {before - len(annotated)} existing annotations for {redo_filename}")

    if args.delete_from_line is not None or args.delete_after_line is not None:
        if not redo_filename:
            raise SystemExit("--delete-from-line/--delete-after-line require --redo")
        if args.delete_from_line is not None and args.delete_after_line is not None:
            raise SystemExit("Use either --delete-from-line or --delete-after-line, not both.")
        delete_line = args.delete_from_line if args.delete_from_line is not None else args.delete_after_line
        if delete_line is None:
            raise SystemExit("Internal error: delete line is missing.")
        inclusive = args.delete_from_line is not None
        before = len(annotated)
        annotated = [
            item
            for item in annotated
            if not (
                normalize_source_path(item.get("source")) == redo_filename
                and isinstance(item.get("line"), int)
                and (item["line"] >= delete_line if inclusive else item["line"] > delete_line)
            )
        ]
        save_json_list(output, annotated)
        removed_candidates = remove_items_for_source_from_line(candidates_path, redo_filename, delete_line, inclusive)
        mode = "from" if inclusive else "after"
        print(
            f"Removed {before - len(annotated)} annotations and {removed_candidates} candidates "
            f"for {redo_filename} {mode} line {delete_line}"
        )

    deleted_last_fragment_line: int | None = None
    if args.delete_last_fragment:
        if not redo_filename:
            raise SystemExit("--delete-last-fragment requires --redo")
        transcript_path = next((path for path in files if path.name == redo_filename), None)
        if transcript_path is None:
            raise SystemExit(f"Transcript not found for --redo: {redo_filename}")
        utterances_for_delete = load_utterances(transcript_path, prefer_srt=not args.no_srt)
        indexes_for_delete, _, _ = candidate_indexes_for_utterances(ner_nlp, utterances_for_delete)
        clusters_for_delete = cluster_candidate_indexes(indexes_for_delete, args.cluster_gap)
        fragment_views_for_delete = build_fragment_views(
            utterances_for_delete,
            clusters_for_delete,
            args.before,
            args.after,
        )
        remove_index, removed, fragment_line, status = find_last_completed_fragment_annotation(
            annotated,
            redo_filename,
            utterances_for_delete,
            fragment_views_for_delete,
        )
        if removed is None or remove_index is None:
            if status.startswith("not_complete:"):
                progress = status.split(":", 1)[1]
                print(f"Not deleting: {redo_filename} is not fully annotated ({progress} fragments).")
            elif status == "no_fragments":
                print(f"Not deleting: {redo_filename} has no candidate fragments.")
            else:
                print(f"Not deleting: last stable fragment is not annotated ({status}).")
        else:
            annotated = annotated[:remove_index] + annotated[remove_index + 1 :]
            save_json_list(output, annotated)
            removed_line = removed.get("line")
            if fragment_line is not None:
                deleted_last_fragment_line = fragment_line
            print(
                f"Removed last stable fragment annotation for {redo_filename}: "
                f"fragment_line={fragment_line} annotation_line={removed_line} ref={removed.get('ref')}"
            )

    single_file_mode = redo_filename is not None
    resume_filename = redo_filename
    start_after_line = args.start_after_line
    if deleted_last_fragment_line is not None and start_after_line is None:
        start_after_line = deleted_last_fragment_line - 1
    if args.resume_last:
        position = last_annotation_position(annotated)
        if not position:
            print("Предыдущая разметка не найдена; начинаем обычно.")
        else:
            resume_filename, start_after_line = position
            print(f"Продолжение: файл={resume_filename} после строки={start_after_line}")

    already_annotated_files = {normalize_source_path(item.get("source")) for item in annotated if item.get("source")}
    print(f"Output: {output} entries={len(annotated)}")
    print(f"Annotated source files={len(already_annotated_files)}")

    last_book: str | None = None
    last_chapter: str | None = None
    today_ref: str | None = None
    active_ref: str | None = None
    passage_ref: str | None = None
    session_count = 0
    session_id = make_session_id()
    print(f"Session id: {session_id}")

    if args.scan:
        total_candidates = 0
        total_clusters = 0
        files_with_srt = 0
        scanned_files = 0
        for transcript_path in files:
            if args.scan_limit > 0 and scanned_files >= args.scan_limit:
                break
            scanned_files += 1
            video_id = extract_video_id(transcript_path)
            utterances = load_utterances(transcript_path, prefer_srt=not args.no_srt)
            indexes, keyword_indexes, model_indexes = candidate_indexes_for_utterances(ner_nlp, utterances)
            clusters = cluster_candidate_indexes(indexes, args.cluster_gap)
            candidate_count = len(indexes)
            cluster_count = len(clusters)
            total_candidates += candidate_count
            total_clusters += cluster_count
            if find_whisper_srt(video_id):
                files_with_srt += 1
            if candidate_count:
                print(
                    f"{transcript_path.name}: utterances={len(utterances)} "
                    f"candidates={candidate_count} keyword={len(keyword_indexes)} model={len(model_indexes)} "
                    f"clusters={cluster_count} "
                    f"srt={'yes' if find_whisper_srt(video_id) else 'no'}"
                )
        print(
            f"scan: scanned_files={scanned_files}/{len(files)} "
            f"files_with_srt={files_with_srt} candidates={total_candidates} clusters={total_clusters}"
        )
        return

    for transcript_path in files:
        basename = transcript_path.name
        if resume_filename and basename != resume_filename:
            continue
        if not resume_filename and not args.include_annotated and basename in already_annotated_files:
            print(f"skip annotated file: {basename}")
            continue

        active_ref = last_ref_before(annotated, basename, start_after_line) or state_ref_for_file(DEFAULT_STATE, basename)
        passage_ref = (
            last_passage_ref_before(annotated, basename, start_after_line)
            or state_passage_ref_for_file(DEFAULT_STATE, basename)
        )
        if active_ref:
            last_book, last_chapter = update_last_context(active_ref, last_book, last_chapter)

        video_id = extract_video_id(transcript_path)
        video_metadata = load_video_metadata_for_transcript(transcript_path, video_id)
        published_date = format_video_published_date(video_metadata)
        if args.refresh_unannotated_text and basename not in already_annotated_files:
            refresh_transcript_text_for_video(video_id, transcripts_dir)
        utterances = load_utterances(transcript_path, prefer_srt=not args.no_srt)
        indexes, keyword_indexes, model_indexes = candidate_indexes_for_utterances(ner_nlp, utterances)
        clusters = cluster_candidate_indexes(indexes, args.cluster_gap)
        fragment_views = build_fragment_views(utterances, clusters, args.before, args.after)
        print(
            f"\nFile: {basename} utterances={len(utterances)} "
            f"candidates={len(indexes)} keyword={len(keyword_indexes)} model={len(model_indexes)} "
            f"fragments={len(fragment_views)} video_id={video_id or '-'}"
        )

        fragment_position = first_fragment_position_after(fragment_views, utterances, start_after_line)
        while fragment_position < len(fragment_views):
            view = fragment_views[fragment_position]
            cluster = view.cluster
            before = cluster.first - view.start
            after = view.end - cluster.last - 1
            anchor = cluster.first
            restart_file = False
            jump_to_position: int | None = None
            manual_slice: tuple[int, int] | None = None
            merge_prev_count = 0
            merge_next_count = 0
            advance_fragments = 1
            while True:
                base_start_index, base_end_index, _base_fragment = build_cluster_fragment(utterances, cluster, before, after)
                merged_start_index = base_start_index
                merged_end_index = base_end_index
                merged_key_indexes = set(cluster.indexes)
                for merge_position in range(fragment_position - merge_prev_count, fragment_position):
                    merge_view = fragment_views[merge_position]
                    merged_start_index = min(merged_start_index, merge_view.start)
                    merged_end_index = max(merged_end_index, merge_view.end)
                    merged_key_indexes.update(merge_view.cluster.indexes)
                for merge_position in range(fragment_position + 1, fragment_position + merge_next_count + 1):
                    merge_view = fragment_views[merge_position]
                    merged_start_index = min(merged_start_index, merge_view.start)
                    merged_end_index = max(merged_end_index, merge_view.end)
                    merged_key_indexes.update(merge_view.cluster.indexes)
                if manual_slice:
                    start_index, end_index = manual_slice
                    fragment = " ".join(item.text for item in utterances[start_index:end_index]).strip()
                else:
                    start_index, end_index = merged_start_index, merged_end_index
                    fragment = " ".join(item.text for item in utterances[start_index:end_index]).strip()
                start_time = utterances[start_index].start
                record_line = utterances[start_index].source_line if manual_slice else utterances[anchor].source_line
                record_cluster_lines = [
                    utterances[index].source_line
                    for index in range(start_index, end_index)
                    if index in merged_key_indexes or manual_slice
                ]
                line_model_indexes = set(model_indexes).intersection(range(start_index, end_index))
                fragment_ner_spans = predict_ner_spans(ner_nlp, fragment)
                line_ner_spans = predict_line_ner_spans_as_fragment_spans(
                    ner_nlp,
                    utterances,
                    start_index,
                    end_index,
                    line_model_indexes,
                )
                fragment_ner_spans = filter_display_ner_spans(
                    utterances,
                    start_index,
                    end_index,
                    fragment_ner_spans,
                )
                line_ner_spans = filter_display_ner_spans(
                    utterances,
                    start_index,
                    end_index,
                    line_ner_spans,
                )
                ner_spans = merge_ner_spans(
                    fragment_ner_spans + line_ner_spans
                )
                model_ranges_by_line, model_spans_by_line = map_ner_spans_to_lines(
                    utterances,
                    start_index,
                    end_index,
                    ner_spans,
                )
                _, fragment_spans_by_line = map_ner_spans_to_lines(
                    utterances,
                    start_index,
                    end_index,
                    fragment_ner_spans,
                )
                model_display_indexes = set(model_spans_by_line)
                keyword_display_indexes = set(keyword_indexes).intersection(range(start_index, end_index))
                clear_screen()
                candidate_lines = ", ".join(str(utterances[i].source_line) for i in sorted(merged_key_indexes))
                key_lines = ", ".join(str(utterances[i].source_line) for i in sorted(keyword_display_indexes))
                model_lines = ", ".join(str(utterances[i].source_line) for i in sorted(model_display_indexes))
                print(
                    f"{transcript_path} загружено={published_date} "
                    f"строка={utterances[anchor].source_line} время={format_time(start_time)}"
                )
                print(
                    f"фрагмент: {fragment_position + 1}/{len(fragment_views)} "
                    f"окно: {start_index}:{end_index} кандидатные_строки=[{candidate_lines}]"
                )
                print(annotation_counter_summary(annotated, counter_state))
                if key_lines:
                    print(f"ключевые_строки=[{key_lines}]")
                if model_lines:
                    print(f"модель_строки=[{model_lines}]")
                    print("маркеры: * ключевые слова | м модель | ! оба")
                if merge_prev_count or merge_next_count:
                    print(f"объединено: предыдущих={merge_prev_count} следующих={merge_next_count}")
                if manual_slice:
                    print(
                        f"обрезка: строки "
                        f"{utterances[start_index].source_line}:{utterances[end_index - 1].source_line}"
                    )
                print()
                if passage_ref:
                    print(f"отрывок: {passage_ref}")
                if active_ref:
                    print(f"ссылка: {active_ref}\n")
                print(
                    render_fragment_lines(
                        utterances,
                        start_index,
                        end_index,
                        tuple(sorted(keyword_display_indexes)),
                        model_indexes=tuple(sorted(model_display_indexes)),
                        model_ranges_by_line=model_ranges_by_line,
                        use_color=not args.no_color,
                    )
                )
                if fragment_spans_by_line:
                    print()
                    print(format_ner_spans(utterances, fragment_spans_by_line, use_color=not args.no_color))
                print(
                    "\nКоманды: Ввод/сл следующий | нз назад | ф N | стр LINE | вых выход | зв/зв+ звук | "
                    "рш расширить | сж сжать | уз узкое окно | шир обычное окно | "
                    "вн вниз | вв вверх | свн страница вниз | свв страница вверх | "
                    "опф объединить с предыдущим | осф объединить со следующим | "
                    "об 891 897 | все | текст чистый фрагмент | мод модель | ? поиск | по поиск | "
                    "отр Ефесянам 1:1-14 | "
                    "сс Ефесянам 1:3 | стих 8 | псл2 последние | сч счётчик | сч0 обнулить | "
                    "уд удалить | нет негатив | пер перезапуск | сб сброс"
                )
                raw = prompt_input("> ", use_completer=True)

                if raw in {"сл", "след", "дальше", "n", "next"}:
                    break
                if raw in {"нз", "назад", "b", "back"}:
                    jump_to_position = max(0, fragment_position - 1)
                    start_after_line = None
                    break
                if raw.startswith("ф ") or raw.startswith("g "):
                    target_raw = raw.split(maxsplit=1)[1].strip()
                    if target_raw.isdigit() and 1 <= int(target_raw) <= len(fragment_views):
                        jump_to_position = int(target_raw) - 1
                        start_after_line = None
                        break
                    print(f"Неверный номер фрагмента: {target_raw}")
                    time.sleep(STATUS_PAUSE_SECONDS)
                    continue
                if raw.startswith("стр ") or raw.startswith("gl "):
                    line_raw = raw.split(maxsplit=1)[1].strip()
                    if line_raw.isdigit():
                        jump_to_position = nearest_fragment_position(fragment_views, utterances, int(line_raw))
                        start_after_line = None
                        break
                    print(f"Неверный номер строки: {line_raw}")
                    time.sleep(STATUS_PAUSE_SECONDS)
                    continue
                if raw in {"вых", "выход", "q"}:
                    save_json_list(output, annotated)
                    save_state(DEFAULT_STATE, transcript_path, record_line, active_ref, passage_ref)
                    print(f"Сохранено. Разметок за сессию: {session_count}")
                    return
                if raw in {"сч", "счет", "счёт", "counter"}:
                    print()
                    print_annotation_counter(annotated, counter_state)
                    prompt_input("Ввод - вернуться к фрагменту: ")
                    continue
                if raw in {"сч0", "счет0", "счёт0", "обнулить счетчик", "обнулить счётчик", "counter0"}:
                    confirm = prompt_input("Обнулить счётчик разметки? Ввод да / н нет: ").strip().lower()
                    if confirm not in {"н", "нет", "n", "no", "о", "отмена"}:
                        counter_state = reset_annotation_counter(DEFAULT_COUNTER_STATE)
                        print(f"счётчик обнулён: {counter_state['reset_at']}")
                        time.sleep(STATUS_PAUSE_SECONDS)
                    continue
                if raw in {"текст", "txt"}:
                    print("\n" + fragment + "\n")
                    prompt_input("Ввод - вернуться к фрагменту: ")
                    continue
                if raw in {"мод", "модель", "ner"}:
                    if not model_spans_by_line:
                        print("Модель не нашла BIBLE_REF в текущем фрагменте.")
                    else:
                        print()
                        print(format_ner_spans(utterances, model_spans_by_line, use_color=not args.no_color))
                    prompt_input("Ввод - вернуться к фрагменту: ")
                    continue
                last_match = re.fullmatch(r"(?:псл|последние|last)(\d*)", raw)
                if last_match:
                    count = int(last_match.group(1) or 2)
                    count = max(1, min(count, 20))
                    print()
                    print_last_annotations(annotated, basename, count=count)
                    prompt_input("Ввод - вернуться к фрагменту: ")
                    continue
                if raw in {"все", "всё", "all"}:
                    manual_slice = None
                    continue
                if raw in {"опф", "объединить предыдущий"}:
                    if fragment_position - merge_prev_count <= 0:
                        print("Предыдущего фрагмента нет.")
                        time.sleep(STATUS_PAUSE_SECONDS)
                        continue
                    manual_slice = None
                    merge_prev_count += 1
                    continue
                if raw in {"осф", "объединить следующий"}:
                    if fragment_position + merge_next_count + 1 >= len(fragment_views):
                        print("Следующего фрагмента нет.")
                        time.sleep(STATUS_PAUSE_SECONDS)
                        continue
                    manual_slice = None
                    merge_next_count += 1
                    continue
                if raw.startswith("об ") or raw.startswith("окно "):
                    parts = raw.split()
                    if len(parts) not in {2, 3} or not parts[1].isdigit() or (len(parts) == 3 and not parts[2].isdigit()):
                        print("Формат: об 891 или об 891 897")
                        time.sleep(STATUS_PAUSE_SECONDS)
                        continue
                    line_start = int(parts[1])
                    line_end = int(parts[2]) if len(parts) == 3 else line_start
                    slice_indexes = line_range_to_indexes(
                        utterances,
                        line_start,
                        line_end,
                        merged_start_index,
                        merged_end_index,
                    )
                    if not slice_indexes:
                        print(f"В текущем фрагменте нет строк {line_start}:{line_end}")
                        time.sleep(STATUS_PAUSE_SECONDS)
                        continue
                    manual_slice = slice_indexes
                    continue
                if raw in {"пер", "перезапуск", "restart-app"}:
                    save_json_list(output, annotated)
                    save_state(DEFAULT_STATE, transcript_path, record_line, active_ref, passage_ref)
                    print("Состояние сохранено. Перезапускаю аннотатор...")
                    time.sleep(1)
                    restart_args = argv_for_restart(basename, utterances[anchor].source_line - 1)
                    os.execv(sys.executable, [sys.executable, *restart_args])
                if raw in {"нет", "0", "neg", "negative", "нег"}:
                    confirm = prompt_input("Сохранить как негативный пример без BIBLE_REF? Ввод да / н нет: ").lower()
                    if confirm in {"н", "n", "no", "нет"}:
                        continue
                    item = {
                        "text": fragment,
                        "entities": [],
                        "source": str(transcript_path),
                        "line": record_line,
                        "cluster_lines": record_cluster_lines,
                        "kind": "negative",
                    }
                    if video_id:
                        item["video_id"] = video_id
                    if start_time is not None:
                        item["start"] = start_time
                    item = add_video_metadata(item, transcript_path, video_id)
                    item = stamp_annotation(item, session_id)
                    annotated = replace_annotation_for_line(annotated, basename, record_line, item)
                    save_json_list(output, annotated)
                    save_state(DEFAULT_STATE, transcript_path, record_line, active_ref, passage_ref)
                    session_count += 1
                    advance_fragments = 0 if manual_slice else 1 + merge_next_count
                    print("сохранено: negative example")
                    time.sleep(STATUS_PAUSE_SECONDS)
                    break
                if raw in {"сб", "c"}:
                    ner_to_remove = sum(
                        1
                        for item in annotated
                        if normalize_source_path(item.get("source")) == basename
                    )
                    confirm = prompt_input(
                        f"Будет удалено NER-разметок: {ner_to_remove}. "
                        f"Удалить разметку/кандидаты для {basename} и начать файл заново? "
                        f"Введите сброс: "
                    )
                    if confirm not in {"сброс", "restart"}:
                        continue
                    before_count = len(annotated)
                    annotated = [
                        item
                        for item in annotated
                        if normalize_source_path(item.get("source")) != basename
                    ]
                    save_json_list(output, annotated)
                    removed_ner = before_count - len(annotated)
                    removed_candidates = remove_items_for_source(candidates_path, basename)
                    active_ref = None
                    passage_ref = None
                    last_book = None
                    last_chapter = None
                    today_ref = None
                    start_after_line = None
                    save_state(DEFAULT_STATE, transcript_path, -1)
                    restart_file = True
                    print(
                        f"файл сброшен: удалено ner={removed_ner} "
                        f"кандидатов={removed_candidates}"
                    )
                    time.sleep(STATUS_PAUSE_SECONDS)
                    break
                if raw in {"зв", "p"}:
                    audio_status = play_audio(video_id, start_time, args.play_duration, args.play_preroll)
                    if audio_status == "no_timestamp" and download_timestamps_for_video(video_id, transcripts_dir):
                        restart_choice = prompt_input(
                            "Таймкоды скачаны. Перезапустить аннотатор на этом месте? Ввод да / н нет: "
                        ).strip().lower()
                        if restart_choice not in {"н", "нет", "n", "no", "о", "отмена"}:
                            restart_args = argv_for_restart(basename, utterances[anchor].source_line - 1)
                            os.execv(sys.executable, [sys.executable, *restart_args])
                    time.sleep(STATUS_PAUSE_SECONDS)
                    continue
                if raw in {"зв+", "p+", "звд"}:
                    audio_status = play_audio(video_id, start_time, args.play_duration_long, args.play_preroll)
                    if audio_status == "no_timestamp" and download_timestamps_for_video(video_id, transcripts_dir):
                        restart_choice = prompt_input(
                            "Таймкоды скачаны. Перезапустить аннотатор на этом месте? Ввод да / н нет: "
                        ).strip().lower()
                        if restart_choice not in {"н", "нет", "n", "no", "о", "отмена"}:
                            restart_args = argv_for_restart(basename, utterances[anchor].source_line - 1)
                            os.execv(sys.executable, [sys.executable, *restart_args])
                    time.sleep(STATUS_PAUSE_SECONDS)
                    continue
                if raw.startswith("зв ") or raw.startswith("p "):
                    duration_raw = raw.split(maxsplit=1)[1].strip()
                    if duration_raw.isdigit():
                        audio_status = play_audio(video_id, start_time, int(duration_raw), args.play_preroll)
                        if audio_status == "no_timestamp" and download_timestamps_for_video(video_id, transcripts_dir):
                            restart_choice = prompt_input(
                                "Таймкоды скачаны. Перезапустить аннотатор на этом месте? Ввод да / н нет: "
                            ).strip().lower()
                            if restart_choice not in {"н", "нет", "n", "no", "о", "отмена"}:
                                restart_args = argv_for_restart(basename, utterances[anchor].source_line - 1)
                                os.execv(sys.executable, [sys.executable, *restart_args])
                    else:
                        print(f"Неверная длительность: {duration_raw}")
                    time.sleep(STATUS_PAUSE_SECONDS)
                    continue
                if raw in {"рш", "expand"}:
                    manual_slice = None
                    before += 1
                    after += 1
                    continue
                if raw in {"сж", "collapse"}:
                    manual_slice = None
                    if before > 0:
                        before -= 1
                    if after > 0:
                        after -= 1
                    continue
                if raw in {"уз", "narrow"}:
                    manual_slice = None
                    before = min(before, 1)
                    after = min(after, 1)
                    continue
                if raw in {"шир", "normal"}:
                    manual_slice = None
                    before = args.before
                    after = args.after
                    continue
                if raw == "++":
                    manual_slice = None
                    after += 1
                    continue
                if raw == "--":
                    manual_slice = None
                    before += 1
                    continue
                if raw in {"вн", "+"}:
                    if cluster.last + 1 < len(utterances):
                        manual_slice = None
                        cluster = CandidateCluster(
                            first=cluster.first + 1,
                            last=cluster.last + 1,
                            indexes=tuple(min(i + 1, len(utterances) - 1) for i in cluster.indexes),
                        )
                        anchor = cluster.first
                    continue
                if raw in {"вв", "-"}:
                    if cluster.first > 0:
                        manual_slice = None
                        cluster = CandidateCluster(
                            first=cluster.first - 1,
                            last=cluster.last - 1,
                            indexes=tuple(max(i - 1, 0) for i in cluster.indexes),
                        )
                        anchor = cluster.first
                    continue
                if raw in {"свн", ">"}:
                    shift = max(1, end_index - start_index)
                    if cluster.last + shift < len(utterances):
                        manual_slice = None
                        cluster = CandidateCluster(
                            first=cluster.first + shift,
                            last=cluster.last + shift,
                            indexes=tuple(min(i + shift, len(utterances) - 1) for i in cluster.indexes),
                        )
                        anchor = cluster.first
                    continue
                if raw in {"свв", "<"}:
                    shift = max(1, end_index - start_index)
                    if cluster.first > 0:
                        manual_slice = None
                        actual_shift = min(shift, cluster.first)
                        cluster = CandidateCluster(
                            first=cluster.first - actual_shift,
                            last=cluster.last - actual_shift,
                            indexes=tuple(max(i - actual_shift, 0) for i in cluster.indexes),
                        )
                        anchor = cluster.first
                    continue
                if raw in {"уд", "<<"}:
                    matching = [item for item in annotated if normalize_source_path(item.get("source")) == basename]
                    if matching:
                        removed = matching[-1]
                        annotated.remove(removed)
                        save_json_list(output, annotated)
                        removed_line = removed.get("line")
                        if isinstance(removed_line, int):
                            jump_to_position = nearest_fragment_position(fragment_views, utterances, removed_line)
                            start_after_line = None
                        print(f"удалено: строка={removed_line} ссылка={removed.get('ref')}")
                    elif annotated:
                        removed = annotated[-1]
                        removed_filename = normalize_source_path(removed.get("source"))
                        removed_line = removed.get("line")
                        annotated = annotated[:-1]
                        save_json_list(output, annotated)
                        print(
                            "удалено из предыдущего/последнего файла: "
                            f"файл={removed_filename} строка={removed_line} ссылка={removed.get('ref')}"
                        )
                        time.sleep(STATUS_PAUSE_SECONDS)
                        if removed_filename and isinstance(removed_line, int):
                            restart_args = argv_for_restart(removed_filename, removed_line - 1)
                            os.execv(sys.executable, [sys.executable, *restart_args])
                    else:
                        print("Удалять нечего: сохранённых разметок нет.")
                    time.sleep(STATUS_PAUSE_SECONDS)
                    break
                if raw in {"по", "?"} or raw.startswith("по ") or raw.startswith("? "):
                    query = clean_pasted_span(raw.split(maxsplit=1)[1]) if " " in raw else fragment
                    try:
                        hits = search_quote(
                            query,
                            Path(args.bible),
                            top=args.quote_search_top,
                            max_window=args.quote_search_window,
                        )
                    except FileNotFoundError:
                        print(f"Файл Библии не найден: {args.bible}")
                        time.sleep(STATUS_PAUSE_SECONDS)
                        continue
                    print_quote_hits(hits)
                    choice = prompt_input("Использовать номер подсказки как ссылку? Ввод пропустить: ")
                    if not choice:
                        continue
                    if not choice.isdigit() or not (1 <= int(choice) <= len(hits)):
                        print("Неверный номер подсказки.")
                        time.sleep(STATUS_PAUSE_SECONDS)
                        continue
                    raw = hits[int(choice) - 1].ref
                ref_command = parse_set_ref_command(raw)
                if ref_command is not None:
                    ref_raw = ref_command
                    ref, today_ref = resolve_ref(ref_raw, last_book, last_chapter, today_ref, passage_ref)
                    if not ref:
                        print("Не удалось распознать ссылку.")
                        time.sleep(STATUS_PAUSE_SECONDS)
                        continue
                    active_ref = ref
                    passage_ref = maybe_seed_passage_ref(passage_ref, ref)
                    last_book, last_chapter = update_last_context(ref, last_book, last_chapter)
                    save_state(DEFAULT_STATE, transcript_path, utterances[anchor].source_line, active_ref, passage_ref)
                    continue
                passage_command = parse_set_passage_command(raw)
                if passage_command is not None:
                    ref, today_ref = resolve_ref(passage_command, last_book, last_chapter, today_ref)
                    if not ref:
                        print("Не удалось распознать ссылку отрывка.")
                        time.sleep(STATUS_PAUSE_SECONDS)
                        continue
                    passage_ref = ref
                    active_ref = ref
                    last_book, last_chapter = update_last_context(ref, last_book, last_chapter)
                    save_state(DEFAULT_STATE, transcript_path, utterances[anchor].source_line, active_ref, passage_ref)
                    continue
                if is_cancel(raw):
                    continue
                if not raw:
                    print("пропущено")
                    time.sleep(1)
                    break

                ref, today_ref = resolve_ref(raw, last_book, last_chapter, today_ref, passage_ref)
                if not ref:
                    print("Не удалось распознать ссылку.")
                    time.sleep(STATUS_PAUSE_SECONDS)
                    continue
                active_ref = ref
                passage_ref = maybe_seed_passage_ref(passage_ref, ref)
                last_book, last_chapter = update_last_context(ref, last_book, last_chapter)

                try:
                    count_raw = prompt_input("Сколько участков BIBLE_REF? 1-12 (о отмена): ")
                    if is_cancel(count_raw):
                        continue
                    span_count = int(count_raw)
                    if not 1 <= span_count <= 12:
                        print("Введите число от 1 до 12.")
                        time.sleep(STATUS_PAUSE_SECONDS)
                        continue
                except ValueError:
                    print("Неверное число.")
                    time.sleep(STATUS_PAUSE_SECONDS)
                    continue

                entities = []
                span_refs = []
                for span_index in range(span_count):
                    span_ref = ref
                    if span_count > 1:
                        span_ref_raw = prompt_input(
                            f"Ссылка участка {span_index + 1} (Ввод та же, о пропустить участок): ",
                            use_completer=True,
                        )
                        if is_cancel(span_ref_raw):
                            print(f"участок {span_index + 1} пропущен")
                            continue
                        if not parse_same_ref(span_ref_raw):
                            span_ref, today_ref = resolve_ref(
                                span_ref_raw,
                                last_book,
                                last_chapter,
                                today_ref,
                                passage_ref,
                            )
                            if not span_ref:
                                print("Не удалось распознать ссылку участка.")
                                print(f"участок {span_index + 1} пропущен")
                                continue
                    selected = clean_pasted_span(prompt_input(f"Текст участка {span_index + 1}: "))
                    if is_cancel(selected):
                        print(f"участок {span_index + 1} пропущен")
                        continue
                    start = find_next_unused_span(fragment, selected, entities)
                    if start == -1:
                        print(f"Текст не найден: {selected}")
                        print(f"участок {span_index + 1} пропущен")
                        continue
                    end = start + len(selected)
                    entities.append([start, end, "BIBLE_REF"])
                    span_refs.append({"start": start, "end": end, "label": "BIBLE_REF", "ref": span_ref, "text": selected})

                if not entities:
                    add_fragment_candidate(candidates_path, fragment, transcript_path, utterances[anchor].source_line, "span_not_found", ref)
                    continue

                confirm = prompt_input("Сохранить? Ввод да / н нет: ").lower()
                if confirm in {"н", "n", "no", "нет"}:
                    continue

                item = {
                    "text": fragment,
                    "entities": entities,
                    "ref": ref,
                    "span_refs": span_refs,
                    "source": str(transcript_path),
                    "line": record_line,
                    "cluster_lines": record_cluster_lines,
                }
                if passage_ref:
                    item["passage_ref"] = passage_ref
                if video_id:
                    item["video_id"] = video_id
                if start_time is not None:
                    item["start"] = start_time
                item = add_video_metadata(item, transcript_path, video_id)
                item = stamp_annotation(item, session_id)
                annotated = replace_annotation_for_line(annotated, basename, record_line, item)
                save_json_list(output, annotated)
                save_state(DEFAULT_STATE, transcript_path, record_line, ref, passage_ref)
                session_count += 1
                advance_fragments = 0 if manual_slice else 1 + merge_next_count
                saved_refs = ", ".join(f"{span['text']} -> {span['ref']}" for span in span_refs)
                print(f"сохранено: ссылка={ref}")
                if saved_refs:
                    print(f"участки: {saved_refs}")
                time.sleep(STATUS_PAUSE_SECONDS)
                break

            if restart_file:
                fragment_position = 0
                continue
            if jump_to_position is not None:
                fragment_position = jump_to_position
                continue
            if session_count >= args.limit:
                print(f"Достигнут лимит: {args.limit}")
                return
            fragment_position += advance_fragments
        print(f"Файл закончен: {basename}. Разметок за сессию: {session_count}")
        if single_file_mode:
            return
        if resume_filename:
            resume_filename = None
            start_after_line = None
    print(f"Разметка завершена. Разметок за сессию: {session_count}")
    if args.sync_when_done and not single_file_mode:
        if sync_missing_transcripts(args, transcripts_dir):
            print("Продолжаю разметку после синхронизации.")
            args.sync_when_done = False
            args.resume_last = False
            args.redo = None
            args.start_after_line = None
            args.force = False
            args.delete_from_line = None
            args.delete_after_line = None
            args.delete_last_fragment = False
            annotate(args)


def main() -> int:
    parser = argparse.ArgumentParser(description="Unified Bible NER training annotator.")
    parser.add_argument("--transcripts-dir", default=str(DEFAULT_TRANSCRIPTS_DIR))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--candidates", default=str(DEFAULT_CANDIDATES))
    parser.add_argument("--bible", default="rst.json", help="Bible JSON used for quote text search.")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--before", type=int, default=3)
    parser.add_argument("--after", type=int, default=3)
    parser.add_argument("--play-duration", type=int, default=25)
    parser.add_argument("--play-duration-long", type=int, default=90)
    parser.add_argument("--play-preroll", type=float, default=0.0, help="Seconds to start audio before the timestamp.")
    parser.add_argument("--redo", help="Annotate only this transcript filename.")
    parser.add_argument(
        "--resume-last",
        action="store_true",
        help="Continue from the source file and line of the last saved annotation.",
    )
    parser.add_argument(
        "--start-after-line",
        type=int,
        help="When used with --redo, skip clusters whose first line is not after this source line.",
    )
    parser.add_argument(
        "--delete-from-line",
        type=int,
        help="With --redo, delete saved annotations/candidates for this file from this source line inclusive.",
    )
    parser.add_argument(
        "--delete-after-line",
        type=int,
        help="With --redo, delete saved annotations/candidates for this file after this source line.",
    )
    parser.add_argument(
        "--delete-last-fragment",
        action="store_true",
        help=(
            "With --redo, delete the annotation for the last stable fragment only if "
            "all fragments in that file are already annotated."
        ),
    )
    parser.add_argument("--force", action="store_true", help="With --redo, remove old annotations for that file first.")
    parser.add_argument("--include-annotated", action="store_true", help="Do not skip already annotated transcript files.")
    parser.add_argument("--no-srt", action="store_true", help="Do not prefer Whisper SRT cache when available.")
    parser.add_argument(
        "--refresh-unannotated-text",
        action="store_true",
        help=(
            "Before annotating a source file with no saved annotations, refetch and overwrite its *.txt "
            "from YouTube via sync_rodnik_transcripts.py --refresh-text."
        ),
    )
    parser.add_argument(
        "--sync-when-done",
        action="store_true",
        help=(
            "When all local unannotated transcripts are finished, run sync_rodnik_transcripts.py "
            "to fetch missing channel transcripts, then continue annotation once."
        ),
    )
    parser.add_argument(
        "--sync-max-videos",
        type=int,
        default=0,
        help="With --sync-when-done, limit how many missing YouTube transcripts to download. 0 means no limit.",
    )
    parser.add_argument(
        "--sync-methods",
        default="api,yt-dlp,selenium",
        help="With --sync-when-done, transcript methods passed to sync_rodnik_transcripts.py.",
    )
    parser.add_argument(
        "--sync-delay",
        type=float,
        default=1.0,
        help="With --sync-when-done, delay between transcript downloads.",
    )
    parser.add_argument(
        "--sync-retry-skipped",
        action="store_true",
        help="With --sync-when-done, retry videos that have local *.skip.json markers.",
    )
    parser.add_argument(
        "--sync-keep-going-on-ip-blocked",
        action="store_true",
        help="With --sync-when-done, keep syncing after direct YouTube IP/rate blocking.",
    )
    parser.add_argument("--no-color", action="store_true", help="Do not colorize keywords in the interactive view.")
    parser.add_argument(
        "--ner-model",
        default=str(DEFAULT_NER_MODEL),
        help="spaCy NER model used to highlight model predictions in the annotator.",
    )
    parser.add_argument("--no-ner", action="store_true", help="Disable NER prediction highlights.")
    parser.add_argument("--scan", action="store_true", help="Only print transcript/candidate stats; do not annotate.")
    parser.add_argument("--scan-limit", type=int, default=0, help="Limit files printed by --scan. 0 means all.")
    parser.add_argument(
        "--cluster-gap",
        type=int,
        default=2,
        help="Merge candidate lines into one fragment when there are at most this many non-keyword lines between them.",
    )
    parser.add_argument(
        "--quote-search-top",
        type=int,
        default=5,
        help="How many Bible quote search suggestions to show.",
    )
    parser.add_argument(
        "--quote-search-window",
        type=int,
        default=3,
        help="Search not only single verses, but also verse ranges up to this length.",
    )
    args = parser.parse_args()
    annotate(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
