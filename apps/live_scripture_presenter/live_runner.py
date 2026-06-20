#!/usr/bin/env python3
"""MVP: listen to microphone chunks, transcribe with Whisper, detect Bible refs with spaCy."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import wave
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib import request
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode

from live_scripture_presenter import __version__
from live_scripture_presenter.context_quote_search import context_quote_payload


BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"
DEFAULT_OUTPUT_DIR = Path(".cache") / "live_scripture_presenter"
DEFAULT_NER_TRAINING_QUEUE = DEFAULT_OUTPUT_DIR / "ner_training_queue.json"
DEFAULT_NER_MODEL_CANDIDATES = (
    PROJECT_ROOT / "artifacts" / "models" / "bible_ner_model_clean_v1" / "model-best",
    PROJECT_ROOT / "artifacts" / "models" / "bible_ner_model" / "model-best",
    WORKSPACE_ROOT / "bible_parser_cli" / "bible_ner_model" / "model-best",
    Path("bible_ner_model") / "model-best",
)
DEFAULT_NER_MODEL = next((path for path in DEFAULT_NER_MODEL_CANDIDATES if path.exists()), DEFAULT_NER_MODEL_CANDIDATES[0])
DEFAULT_WHISPER_PYTHON = WORKSPACE_ROOT / "transcriber" / ".tber" / "bin" / "python"
DEFAULT_SLIDE_URL = "http://127.0.0.1:8765/api/current"
DEFAULT_HOLYRICS_URL = "auto"
DEFAULT_HOLYRICS_ACTION = "ShowQuickPresentation"
DEFAULT_HOLYRICS_PORTS = (8091, 4888)
DEFAULT_RECORD_METHOD = "sounddevice" if os.name == "nt" else "arecord"
DEFAULT_SAME_PLACE_MEMORY_SECONDS = 300.0
DEFAULT_WHISPER_INITIAL_PROMPT = (
    "Живая русская проповедь. Часто звучат слова: давайте прочитаем, "
    "давайте откроем, книга, глава, стих, псалом, евангелие, послание."
)
BIBLE_WHISPER_PROMPT = (
    "Живая русская проповедь с библейскими ссылками. "
    "Важны слова: книга, глава, стих, псалом, евангелие, послание."
)


def parse_env_value(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
        value = value[1:-1]
    return value


def load_env_file(path: Path = DEFAULT_ENV_PATH) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        key, value = line.split("=", 1)
        key = key.strip()
        if key:
            values[key] = parse_env_value(value)
    return values


DOTENV = load_env_file()


def env_setting(name: str, default: str = "") -> str:
    return os.environ.get(name) or DOTENV.get(name) or default


def default_holyrics_url() -> str:
    explicit_url = env_setting("HOLYRICS_URL")
    if explicit_url:
        return explicit_url

    host = env_setting("HOLYRICS_HOST")
    port = env_setting("HOLYRICS_API_PORT")
    if host or port:
        return f"http://{host or '127.0.0.1'}:{port or '8091'}"

    return DEFAULT_HOLYRICS_URL


@dataclass
class TranscriptChunk:
    index: int
    started_at: str
    wav: str
    text: str
    transcribed_at: str
    asr_seconds: float
    segments: list[dict]
    raw_text: str = ""
    dedup_removed_prefix: str = ""
    dedup_overlap_words: int = 0


@dataclass
class ReferenceMemory:
    book: str = ""
    chapter: int | None = None
    updated_chunk: int = 0
    ref: str = ""
    pending_fragment: str = ""
    pending_chunk: int = 0

    def active(self, current_chunk: int, chunk_seconds: int, memory_seconds: float) -> bool:
        if not self.book or self.updated_chunk <= 0 or memory_seconds <= 0:
            return False
        max_chunks = max(1, int(memory_seconds / max(1, chunk_seconds)) + 1)
        return current_chunk - self.updated_chunk <= max_chunks

    def remember_payload(self, payload: dict, chunk_index: int) -> None:
        book, chapter, _start_verse, _end_verse = payload_ref_parts(payload)
        if not book or chapter is None:
            return
        self.book = book
        self.chapter = chapter
        self.updated_chunk = chunk_index
        self.ref = str(payload.get("ref") or "").strip()

    def learn_from_text(self, text: str, chunk_index: int) -> None:
        if not text.strip():
            return
        try:
            from bible_parser_core.parser import book_candidates, normalize_text, numbers_near_keywords

            normalized = normalize_text(normalize_asr_for_ner(text))
            books = book_candidates(normalized)
            self.remember_pending_fragment(text, normalized, chunk_index, bool(books))
            if not books:
                return
            if not re.search(rf"\b({LIVE_BOOK_CUE_WORDS})", normalized):
                return
            best_book = max(books, key=lambda item: (item.score, item.end - item.start))
            chapter, _verses = numbers_near_keywords(normalized)
        except Exception:
            return
        book_changed = best_book.book != self.book
        self.book = best_book.book
        if chapter:
            self.chapter = chapter
        elif book_changed:
            self.chapter = None
        self.updated_chunk = chunk_index
        self.ref = f"{self.book} {self.chapter}" if self.chapter else self.book

    def remember_pending_fragment(
        self,
        text: str,
        normalized: str,
        chunk_index: int,
        has_book: bool,
    ) -> None:
        has_chapter_tail = bool(
            re.search(r"\bс\s+\d+\s+стих\b.*\bдо\s+конца\s+глава\s+\d+\b", normalized)
        )
        has_range_without_book = bool(re.search(r"\bс\s+\d+\s+(?:по|стих)\b", normalized))
        has_reordered_range_without_book = bool(re.search(r"\bстих\s+\d+\s+\d+\s+из\s+\d+\s+глава\b", normalized))
        has_chapter = bool(re.search(r"\b\d+\s+глава\b", normalized))
        if (
            not has_book
            and (has_chapter_tail or has_range_without_book or has_reordered_range_without_book)
        ) or (
            has_book
            and has_range_without_book
            and not has_chapter
        ):
            self.pending_fragment = text
            self.pending_chunk = chunk_index

    def pending_active(self, current_chunk: int, chunk_seconds: int, memory_seconds: float) -> bool:
        if not self.pending_fragment or self.pending_chunk <= 0 or memory_seconds <= 0:
            return False
        max_chunks = min(2, max(1, int(memory_seconds / max(1, chunk_seconds)) + 1))
        return current_chunk - self.pending_chunk <= max_chunks

    def pending_candidate_texts(self, text: str, current_chunk: int, chunk_seconds: int, memory_seconds: float) -> list[str]:
        if not self.pending_active(current_chunk, chunk_seconds, memory_seconds):
            return []
        try:
            from bible_parser_core.parser import book_candidates, normalize_text

            current_normalized = normalize_text(normalize_asr_for_ner(text))
            pending_normalized = normalize_text(normalize_asr_for_ner(self.pending_fragment))
            if not book_candidates(current_normalized):
                return []
        except Exception:
            return []

        candidates = [f"{text} {self.pending_fragment}"]
        tail_match = re.search(
            r"\bс\s+(\d+)\s+стих\b.*\bдо\s+конца\s+глава\s+(\d+)\b",
            pending_normalized,
        )
        if tail_match:
            start_verse = tail_match.group(1)
            chapter = tail_match.group(2)
            candidates.append(f"{text} {chapter} глава с {start_verse} стиха и до конца главы")
        reordered_match = re.search(
            r"\bстих\s+(\d+)\s+(\d+)\s+из\s+(\d+)\s+глава\b",
            pending_normalized,
        )
        if reordered_match:
            start_verse = reordered_match.group(1)
            end_verse = reordered_match.group(2)
            chapter = reordered_match.group(3)
            candidates.append(f"{text} {chapter} глава с {start_verse} по {end_verse} стих")
        return candidates

    def candidate_texts(
        self,
        text: str,
        current_chunk: int,
        chunk_seconds: int,
        memory_seconds: float,
        same_place_memory_seconds: float = DEFAULT_SAME_PLACE_MEMORY_SECONDS,
    ) -> list[str]:
        normalized = compact_text(normalize_asr_for_ner(text)).lower()
        if not normalized:
            return []
        effective_memory_seconds = (
            same_place_memory_seconds if re.search(r"\bтам\s+же\b", normalized) else memory_seconds
        )
        if not self.active(current_chunk, chunk_seconds, effective_memory_seconds):
            return []
        has_book = bool(re.search(rf"\b({LIVE_BOOK_CUE_WORDS})", normalized))
        if has_book:
            return []
        has_chapter = bool(re.search(r"\bглав\w*\b", normalized))
        has_verse = bool(re.search(r"\bстих\w*\b|\d+\s*:\s*\d+", normalized))
        if not has_verse:
            return []
        candidates: list[str] = []
        if self.book and has_chapter:
            candidates.append(f"{self.book} {text}")
        if self.book and self.chapter is not None:
            candidates.append(f"{self.book} {self.chapter} глава {text}")
        return candidates


@dataclass
class RecordJob:
    index: int
    started_at: str
    wav_path: Path
    process: subprocess.Popen
    started_monotonic: float
    raw_path: Path | None = None
    raw_file: object | None = None


def run_command(command: list[str], *, quiet: bool = False) -> None:
    if not quiet:
        print(">", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def record_with_arecord(output_wav: Path, seconds: int, device: str | None) -> None:
    if not shutil.which("arecord"):
        raise SystemExit("Не найден arecord. Установите alsa-utils или используйте --record-method parec.")
    command = [
        "arecord",
        "-q",
        "-f",
        "S16_LE",
        "-c",
        "1",
        "-r",
        "16000",
        "-d",
        str(seconds),
    ]
    if device:
        command.extend(["-D", device])
    command.append(str(output_wav))
    run_command(command, quiet=True)


def record_with_parec(output_wav: Path, seconds: int, device: str | None) -> None:
    if not shutil.which("parec"):
        raise SystemExit("Не найден parec. Установите pulseaudio-utils или используйте --record-method arecord.")
    if not shutil.which("ffmpeg"):
        raise SystemExit("Для --record-method parec нужен ffmpeg.")

    raw_path = output_wav.with_suffix(".raw")
    parec_command = ["parec", "--format=s16le", "--rate=16000", "--channels=1"]
    if device:
        parec_command.extend(["--device", device])

    with raw_path.open("wb") as raw_f:
        process = subprocess.Popen(parec_command, stdout=raw_f)
        try:
            process.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
    if process.returncode not in {0, -15}:
        raise SystemExit(f"parec завершился с кодом {process.returncode}")

    run_command(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "s16le",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-i",
            str(raw_path),
            str(output_wav),
        ],
        quiet=True,
    )
    raw_path.unlink(missing_ok=True)


def sounddevice_value(value: str | None) -> int | str | None:
    if value is None or not value.strip():
        return None
    return int(value) if value.isdigit() else value


def record_with_sounddevice(output_wav: Path, seconds: int, device: str | None) -> None:
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise SystemExit(
            "Не установлен sounddevice. Выполните: python -m pip install sounddevice"
        ) from exc

    sample_rate = 16000
    frames = sample_rate * seconds
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    try:
        audio = sd.rec(
            frames,
            samplerate=sample_rate,
            channels=1,
            dtype="int16",
            device=sounddevice_value(device),
        )
        sd.wait()
    except Exception as exc:
        raise SystemExit(
            f"Не удалось записать микрофон через sounddevice: {exc}. "
            "Запустите liverse-live --list-input-devices и укажите --input-device."
        ) from exc

    with wave.open(str(output_wav), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(audio.tobytes())


def sounddevice_record_worker_mode() -> int:
    parser = argparse.ArgumentParser(description=argparse.SUPPRESS)
    parser.add_argument("--record-worker", action="store_true")
    parser.add_argument("--output-wav", required=True)
    parser.add_argument("--seconds", required=True, type=int)
    parser.add_argument("--input-device")
    args = parser.parse_args()
    record_with_sounddevice(Path(args.output_wav), args.seconds, args.input_device)
    return 0


def list_sounddevice_inputs() -> int:
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise SystemExit(
            "Не установлен sounddevice. Выполните: python -m pip install sounddevice"
        ) from exc

    print("Доступные устройства ввода:")
    found = False
    for index, device in enumerate(sd.query_devices()):
        if int(device.get("max_input_channels") or 0) <= 0:
            continue
        found = True
        default_marker = " [по умолчанию]" if index == sd.default.device[0] else ""
        print(f"  {index}: {device['name']}{default_marker}")
    if not found:
        print("  устройства ввода не найдены")
        return 1
    return 0


def record_chunk(output_wav: Path, args: argparse.Namespace) -> None:
    if args.record_method == "arecord":
        record_with_arecord(output_wav, args.chunk_seconds, args.input_device)
    elif args.record_method == "parec":
        record_with_parec(output_wav, args.chunk_seconds, args.input_device)
    else:
        record_with_sounddevice(output_wav, args.chunk_seconds, args.input_device)


def start_record_job(index: int, output_wav: Path, args: argparse.Namespace) -> RecordJob:
    if args.record_method == "sounddevice":
        command = [
            sys.executable,
            "-m",
            "live_scripture_presenter.live_runner",
            "--record-worker",
            "--output-wav",
            str(output_wav),
            "--seconds",
            str(args.chunk_seconds),
        ]
        if args.input_device:
            command.extend(["--input-device", args.input_device])
        process = subprocess.Popen(command)
        return RecordJob(
            index=index,
            started_at=datetime.now().isoformat(timespec="seconds"),
            wav_path=output_wav,
            process=process,
            started_monotonic=time.monotonic(),
        )

    if args.record_method == "arecord":
        if not shutil.which("arecord"):
            raise SystemExit("Не найден arecord. Установите alsa-utils или используйте --record-method parec.")
        command = [
            "arecord",
            "-q",
            "-f",
            "S16_LE",
            "-c",
            "1",
            "-r",
            "16000",
            "-d",
            str(args.chunk_seconds),
        ]
        if args.input_device:
            command.extend(["-D", args.input_device])
        command.append(str(output_wav))
        process = subprocess.Popen(command)
        return RecordJob(
            index=index,
            started_at=datetime.now().isoformat(timespec="seconds"),
            wav_path=output_wav,
            process=process,
            started_monotonic=time.monotonic(),
        )

    if not shutil.which("parec"):
        raise SystemExit("Не найден parec. Установите pulseaudio-utils или используйте --record-method arecord.")
    if not shutil.which("ffmpeg"):
        raise SystemExit("Для --record-method parec нужен ffmpeg.")
    raw_path = output_wav.with_suffix(".raw")
    raw_f = raw_path.open("wb")
    command = ["parec", "--format=s16le", "--rate=16000", "--channels=1"]
    if args.input_device:
        command.extend(["--device", args.input_device])
    process = subprocess.Popen(command, stdout=raw_f)
    return RecordJob(
        index=index,
        started_at=datetime.now().isoformat(timespec="seconds"),
        wav_path=output_wav,
        process=process,
        started_monotonic=time.monotonic(),
        raw_path=raw_path,
        raw_file=raw_f,
    )


def wait_record_job(job: RecordJob, args: argparse.Namespace) -> None:
    if args.record_method in {"arecord", "sounddevice"}:
        code = job.process.wait()
        if code != 0:
            raise SystemExit(f"{args.record_method} завершился с кодом {code}")
        return

    elapsed = time.monotonic() - job.started_monotonic
    remaining = max(0.0, args.chunk_seconds - elapsed)
    try:
        job.process.wait(timeout=remaining)
    except subprocess.TimeoutExpired:
        job.process.terminate()
        try:
            job.process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            job.process.kill()
            job.process.wait()
    if job.raw_file is not None:
        job.raw_file.close()
    if job.process.returncode not in {0, -15}:
        raise SystemExit(f"parec завершился с кодом {job.process.returncode}")
    if job.raw_path is None:
        raise RuntimeError("parec raw path is missing.")
    run_command(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "s16le",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-i",
            str(job.raw_path),
            str(job.wav_path),
        ],
        quiet=True,
    )
    job.raw_path.unlink(missing_ok=True)


def stop_record_job(job: RecordJob | None) -> None:
    if job is None or job.process.poll() is not None:
        return
    job.process.terminate()
    try:
        job.process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        job.process.kill()
        job.process.wait()
    if job.raw_file is not None:
        job.raw_file.close()


def whisper_initial_prompt(args: argparse.Namespace) -> str | None:
    if args.no_whisper_prompt:
        return None
    if getattr(args, "bible_whisper_prompt", False):
        return BIBLE_WHISPER_PROMPT
    prompt = str(args.whisper_initial_prompt or "").strip()
    return prompt or None


def _dedup_tokens(text: str) -> list[tuple[str, int, int]]:
    return [
        (match.group(0).lower().replace("ё", "е"), match.start(), match.end())
        for match in re.finditer(r"\S+", text)
    ]


def deduplicate_asr_overlap(previous_text: str, current_text: str, max_words: int = 16) -> tuple[str, str, int]:
    """Remove exact repeated words caused by audio overlap between chunks."""
    previous_tokens = _dedup_tokens(previous_text)
    current_tokens = _dedup_tokens(current_text)
    max_overlap = min(max_words, len(previous_tokens), len(current_tokens))
    overlap_words = 0
    for size in range(max_overlap, 0, -1):
        if [token for token, _start, _end in previous_tokens[-size:]] == [
            token for token, _start, _end in current_tokens[:size]
        ]:
            overlap_words = size
            break
    if overlap_words <= 0:
        return current_text, "", 0

    cut_end = current_tokens[overlap_words - 1][2]
    removed = current_text[:cut_end].strip()
    deduped = current_text[cut_end:].lstrip()
    return deduped, removed, overlap_words


def prepare_asr_wav(
    current_wav: Path,
    previous_wav: Path | None,
    output_dir: Path,
    args: argparse.Namespace,
) -> Path:
    overlap = max(0.0, float(args.asr_overlap_seconds or 0.0))
    if overlap <= 0 or previous_wav is None:
        return current_wav
    if not shutil.which("ffmpeg"):
        if not getattr(args, "_asr_overlap_warning_printed", False):
            print("Warning: ffmpeg не найден; ASR overlap отключён.", flush=True)
            args._asr_overlap_warning_printed = True
        return current_wav

    asr_wav = output_dir / f"{current_wav.stem}_asr.wav"
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-sseof",
        f"-{overlap:.3f}",
        "-i",
        str(previous_wav),
        "-i",
        str(current_wav),
        "-filter_complex",
        "[0:a][1:a]concat=n=2:v=0:a=1[a]",
        "-map",
        "[a]",
        str(asr_wav),
    ]
    try:
        subprocess.run(command, check=True)
    except subprocess.CalledProcessError as exc:
        print(f"Warning: ASR overlap не применён: ffmpeg завершился с кодом {exc.returncode}", flush=True)
        return current_wav
    return asr_wav


def load_whisper_model(args: argparse.Namespace):
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError("faster-whisper is not installed in this Python environment.") from exc

    return WhisperModel(args.whisper_model, device=args.whisper_device, compute_type=args.compute_type)


def transcribe_with_model(model, wav_path: Path, args: argparse.Namespace) -> tuple[list[dict], dict]:
    segments_iter, info = model.transcribe(
        str(wav_path),
        language=args.language,
        beam_size=args.beam_size,
        vad_filter=not args.no_vad,
        condition_on_previous_text=False,
        initial_prompt=whisper_initial_prompt(args),
    )
    segments = [
        {
            "start": round(segment.start, 3),
            "end": round(segment.end, 3),
            "text": segment.text.strip(),
        }
        for segment in segments_iter
        if segment.text.strip()
    ]
    return segments, {
        "language": getattr(info, "language", None),
        "language_probability": getattr(info, "language_probability", None),
        "duration": getattr(info, "duration", None),
    }


class DirectWhisperTranscriber:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.model = load_whisper_model(args)

    def transcribe(self, wav_path: Path) -> tuple[list[dict], dict]:
        return transcribe_with_model(self.model, wav_path, self.args)

    def close(self) -> None:
        return


class WorkerWhisperTranscriber:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        command = [
            args.whisper_python,
            str(Path(__file__).resolve()),
            "--worker-server",
            "--whisper-model",
            args.whisper_model,
            "--language",
            args.language,
            "--whisper-device",
            args.whisper_device,
            "--compute-type",
            args.compute_type,
            "--beam-size",
            str(args.beam_size),
            "--whisper-initial-prompt",
            whisper_initial_prompt(args) or "",
        ]
        if args.no_vad:
            command.append("--no-vad")
        if args.no_whisper_prompt:
            command.append("--no-whisper-prompt")
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )

    def transcribe(self, wav_path: Path) -> tuple[list[dict], dict]:
        if self.process.stdin is None or self.process.stdout is None:
            raise RuntimeError("Whisper worker pipes are not available.")
        self.process.stdin.write(json.dumps({"wav": str(wav_path)}, ensure_ascii=False) + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f"Whisper worker stopped with code {self.process.poll()}.")
        payload = json.loads(line)
        if "error" in payload:
            raise RuntimeError(payload["error"])
        return payload["segments"], payload["info"]

    def close(self) -> None:
        if self.process.poll() is not None:
            return
        if self.process.stdin is not None:
            try:
                self.process.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                self.process.stdin.flush()
            except BrokenPipeError:
                pass
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()


def transcribe_wav_worker_server_mode() -> int:
    parser = argparse.ArgumentParser(description=argparse.SUPPRESS)
    parser.add_argument("--worker-server", action="store_true")
    parser.add_argument("--whisper-model", default="small")
    parser.add_argument("--language", default="ru")
    parser.add_argument("--whisper-device", default="cpu")
    parser.add_argument("--compute-type", default="int8")
    parser.add_argument("--beam-size", type=int, default=1)
    parser.add_argument("--no-vad", action="store_true")
    parser.add_argument("--whisper-initial-prompt", default=DEFAULT_WHISPER_INITIAL_PROMPT)
    parser.add_argument("--no-whisper-prompt", action="store_true")
    args = parser.parse_args()

    try:
        print(
            f"Whisper worker loading model={args.whisper_model} device={args.whisper_device}",
            file=sys.stderr,
            flush=True,
        )
        model = load_whisper_model(args)
        print("Whisper worker ready", file=sys.stderr, flush=True)
        for line in sys.stdin:
            payload = json.loads(line)
            if payload.get("cmd") == "quit":
                break
            try:
                segments, info = transcribe_with_model(model, Path(payload["wav"]), args)
                print(json.dumps({"segments": segments, "info": info}, ensure_ascii=False), flush=True)
            except BrokenPipeError:
                return 0
            except Exception as exc:
                try:
                    print(json.dumps({"error": str(exc)}, ensure_ascii=False), flush=True)
                except BrokenPipeError:
                    return 0
        return 0
    except KeyboardInterrupt:
        return 130


def build_whisper_transcriber(args: argparse.Namespace):
    if args.whisper_python:
        return WorkerWhisperTranscriber(args)
    return DirectWhisperTranscriber(args)


def load_spacy_model(model_path: Path):
    try:
        import spacy
    except ImportError as exc:
        raise SystemExit("spaCy не установлен в текущем Python. Запускайте скрипт из .venv проекта.") from exc
    return spacy.load(model_path)


def compact_text(value: str) -> str:
    return re.sub(r"\s+", " ", value.lower()).strip(" .,!?:;…")


def entity_key(span_text: str) -> str:
    key = compact_text(span_text)
    key = key.replace("евангелия от", "евангелие от")
    key = re.sub(r"[,.;:]", " ", key)
    key = re.sub(r"\s+", " ", key)
    key = re.sub(r"(\d+)\s+глава\s+с\s+(\d+)\s+по\s+(\d+)\s+стих", r"\1 глава \2-\3 стих", key)
    key = re.sub(r"(\d+)\s+глава\s+(\d+)\s*-\s*(\d+)\s+стих", r"\1 глава \2-\3 стих", key)
    return key.strip()


ASR_NORMALIZATION_RULES = (
    (
        re.compile(
            r"\bкниг[ауи]\s*,?\s*(?:парарока|паророка|пророка)\s*,?\s*"
            r"(?:не\s+име[яю]|немия|неемия)\b",
            re.IGNORECASE,
        ),
        "книга Неемии",
    ),
    (re.compile(r"\bкнига\s+пророка\s+не\s+имея\b", re.IGNORECASE), "книга Неемии"),
    (re.compile(r"\b(?:не\s+)?имея(?=\s+\d+\s+глав[аеуы]\b)", re.IGNORECASE), "Неемия"),
    (re.compile(r"\bи\s+у\s*ван(?:на|ов)\b", re.IGNORECASE), "Иоанна"),
    (re.compile(r"\bи\s+уанна\b", re.IGNORECASE), "Иоанна"),
    (re.compile(r"\bиз\s+(?:тих|тихо|них)\b", re.IGNORECASE), "стих"),
    (
        re.compile(
            r"\bтретье\s+послание[.,]?\s+апостол\s+и\s+иоанна\s+(\d+)\s*[-–]\s*(\d+)\b",
            re.IGNORECASE,
        ),
        r"третье послание Иоанна \1-\2 стих",
    ),
    (
        re.compile(r"\b(там\s+же(?:\s+\w+){0,4}\s+)(\d+)\s*[-–]\s*(\d+)\b", re.IGNORECASE),
        r"\1\2-\3 стих",
    ),
    (re.compile(r"\bпро\s+рокас\s+афони[йяи]\b", re.IGNORECASE), "пророка Софонии"),
    (re.compile(r"\b(?:пророк\s+)?аста?фони[яи]\b", re.IGNORECASE), "пророка Софонии"),
    (re.compile(r"\bпро\s+рока\b", re.IGNORECASE), "пророка"),
    (re.compile(r"\bпридч[аеиуы]?\b", re.IGNORECASE), "Притчи"),
    (re.compile(r"\bпритч[ае]\b", re.IGNORECASE), "Притчи"),
    (re.compile(r"\bпаророка\s+и\s+языки\b", re.IGNORECASE), "пророка Иезекииля"),
    (re.compile(r"\bсалом\b", re.IGNORECASE), "Псалом"),
    (re.compile(r"\bпсалм\b", re.IGNORECASE), "Псалом"),
    (re.compile(r"\bефсянам\b", re.IGNORECASE), "Ефесянам"),
    (re.compile(r"\bефисиан[а-я]*\b", re.IGNORECASE), "Ефесянам"),
    (re.compile(r"\bиоф\b", re.IGNORECASE), "Иов"),
    (re.compile(r"\bиоана\b", re.IGNORECASE), "Иоанна"),
    (re.compile(r"\b(?:1|первая|первое)\s+темофе[яю]\b", re.IGNORECASE), "1 Тимофею"),
    (re.compile(r"\b(?:2|вторая|второе)\s+темофе[яю]\b", re.IGNORECASE), "2 Тимофею"),
    (re.compile(r"\bсафони[ия]\b", re.IGNORECASE), "Софонии"),
    (re.compile(r"\bдеяния апостола\b", re.IGNORECASE), "Деяния Апостолов"),
    (re.compile(r"\bидея боссов\b", re.IGNORECASE), "Деяния Апостолов"),
    (re.compile(r"\bдиаметр\W+опослов\b", re.IGNORECASE), "Деяния Апостолов"),
    (re.compile(r"\b(\d+)\s+рюмке\b", re.IGNORECASE), r"\1 глава"),
    (re.compile(r"\bс\s+29\s+подлит\s+с\s+3\s+стих[а-я]*\b", re.IGNORECASE), "с 27 по 33 стих"),
    (re.compile(r"\bевангелие\s+под\s+иоанна\b", re.IGNORECASE), "Евангелие от Иоанна"),
    (re.compile(r"\bпод\s+иуанна\b", re.IGNORECASE), "от Иоанна"),
    (re.compile(r"\bевангелие\s+гуана\b", re.IGNORECASE), "Евангелие от Иоанна"),
    (re.compile(r"\bи\s+у\s+ванна\b", re.IGNORECASE), "Иоанна"),
    (re.compile(r"\bот\s+илана\b", re.IGNORECASE), "от Иоанна"),
    (re.compile(r"\bс\s+(\d+)[- ]?го\s+года\s+20[- ]?е\s+месяц\b", re.IGNORECASE), r"с \1 по 21 стих"),
    (re.compile(r"\bс\s+(\d+)(?:[-\s]?го)?\s+под\s+(\d+)(?:[-\s]?й)?\b", re.IGNORECASE), r"с \1 по \2"),
    (re.compile(r"\bперв\w*\s+книг\w*\W+(?:пар|пара)липомин[а-я]*\b", re.IGNORECASE), "1 Паралипоменон"),
    (re.compile(r"\bвтор\w*\s+книг\w*\W+(?:пар|пара)липомин[а-я]*\b", re.IGNORECASE), "2 Паралипоменон"),
    (re.compile(r"\bперв\w*\s+книг\w*\W+(?:пар|пара)ли\s+помин[а-я]*\b", re.IGNORECASE), "1 Паралипоменон"),
    (re.compile(r"\bвтор\w*\s+книг\w*\W+(?:пар|пара)ли\s+помин[а-я]*\b", re.IGNORECASE), "2 Паралипоменон"),
)

ASR_CHAPTER_CASE_NORMALIZATION_RULES = (
    (re.compile(r"\bдостая\s+глав[аеуы]\b", re.IGNORECASE), "шестая глава"),
    (re.compile(r"\bперв(?:ую|ой)\s+глав[уеы]\b", re.IGNORECASE), "первая глава"),
    (re.compile(r"\bвтор(?:ую|ой)\s+глав[уеы]\b", re.IGNORECASE), "вторая глава"),
    (re.compile(r"\bтреть(?:ю|ей)\s+глав[уеы]\b", re.IGNORECASE), "третья глава"),
    (re.compile(r"\bчетверт(?:ую|ой)\s+глав[уеы]\b", re.IGNORECASE), "четвертая глава"),
    (re.compile(r"\bчетверт(?:ую|ой)\s+лас\b", re.IGNORECASE), "четвертая глава"),
    (re.compile(r"\bпят(?:ую|ой)\s+глав[уеы]\b", re.IGNORECASE), "пятая глава"),
    (re.compile(r"\bшест(?:ую|ой)\s+глав[уеы]\b", re.IGNORECASE), "шестая глава"),
    (re.compile(r"\bседьм(?:ую|ой)\s+глав[уеы]\b", re.IGNORECASE), "седьмая глава"),
    (re.compile(r"\bвосьм(?:ую|ой)\s+глав[уеы]\b", re.IGNORECASE), "восьмая глава"),
    (re.compile(r"\bдевят(?:ую|ой)\s+глав[уеы]\b", re.IGNORECASE), "девятая глава"),
    (re.compile(r"\bдесят(?:ую|ой)\s+глав[уеы]\b", re.IGNORECASE), "десятая глава"),
    (re.compile(r"\b(перв|втор|треть|четверт|пят|шест|седьм|восьм|девят|десят)[а-я]*\s+главоз\b", re.IGNORECASE), r"\1ая глава"),
)


def normalize_asr_for_ner(text: str) -> str:
    normalized = text
    for pattern, replacement in ASR_NORMALIZATION_RULES:
        normalized = pattern.sub(replacement, normalized)
    for pattern, replacement in ASR_CHAPTER_CASE_NORMALIZATION_RULES:
        normalized = pattern.sub(replacement, normalized)
    normalized = re.sub(r"\b(\d+)\s+глав[уеы]\b", r"\1 глава", normalized, flags=re.IGNORECASE)
    normalized = re.sub(r"(?<!с )\b(\d+)\s+по\s+(\d+)\s+(стих\w*)", r"с \1 по \2 \3", normalized, flags=re.IGNORECASE)
    return normalized


def filter_overlapping_detections(detections: list[dict]) -> list[dict]:
    selected: list[dict] = []
    for detection in sorted(
        detections,
        key=lambda item: (-(item["end_char"] - item["start_char"]), item["start_char"]),
    ):
        span_start = detection["start_char"]
        span_end = detection["end_char"]
        if any(
            span_start >= kept["start_char"] and span_end <= kept["end_char"]
            for kept in selected
        ):
            continue
        selected.append(detection)
    return sorted(selected, key=lambda item: item["start_char"])


def is_weak_or_incomplete_detection(text: str) -> bool:
    compact = compact_text(text)
    stripped = text.strip()
    if stripped.endswith((",", "...", "…")):
        return True
    if not re.search(r"\d", compact):
        return True
    if not re.search(r"\b(стих|глава|псалом)\b", compact):
        return True
    if re.search(r"\bс\s+\d+\s+по\s+\d+$", compact):
        return True
    if re.fullmatch(r"\d+\s+стих", compact):
        return True
    return False


def detect_refs(nlp, chunks: list[TranscriptChunk], context_chunks: int, normalize_asr: bool = True) -> list[dict]:
    selected = chunks[-context_chunks:]
    original_context = "\n".join(chunk.text for chunk in selected if chunk.text).strip()
    context = normalize_asr_for_ner(original_context) if normalize_asr else original_context
    if not context:
        return []

    doc = nlp(context)
    detections = []
    for ent in doc.ents:
        if ent.label_ != "BIBLE_REF":
            continue
        if is_weak_or_incomplete_detection(ent.text):
            continue
        context_start = max(0, ent.start_char - 90)
        context_end = min(len(context), ent.end_char + 120)
        detections.append(
            {
                "text": ent.text,
                "start_char": ent.start_char,
                "end_char": ent.end_char,
                "context": context[context_start:context_end].replace("\n", " "),
                "normalized": context != original_context,
            }
        )
    return filter_overlapping_detections(detections)


def format_verse_ref(book: str, chapter: int, verses: list[int]) -> str:
    if not verses:
        return f"{book} {chapter}"
    if len(verses) == 1:
        return f"{book} {chapter}:{verses[0]}"
    return f"{book} {chapter}:{verses[0]}-{verses[-1]}"


def format_verse_text(ref: dict) -> str:
    verses = ref.get("verses") or []
    texts = ref.get("texts") or {}
    parts = []
    show_numbers = len(verses) > 1
    for verse in verses:
        text = str(texts.get(str(verse)) or "").strip()
        if not text:
            continue
        parts.append(f"{verse}. {text}" if show_numbers else text)
    return " ".join(parts).strip()


def ref_to_slide_payload(ref: dict, detected_text: str, context: str, source: str) -> dict:
    display_ref = format_verse_ref(
        str(ref.get("book") or detected_text),
        int(ref.get("chapter") or 0),
        ref.get("verses") or [],
    )
    verse_text = format_verse_text(ref) or "Текст цитаты пока не найден."
    return {
        "ref": display_ref,
        "verse": verse_text,
        "source": source,
        "asr": context,
        "detected_text": detected_text,
    }


def live_parsed_ref_to_slide_payload(parsed, source: str) -> dict:
    return {
        "ref": parsed.ref,
        "verse": parsed.verse_text,
        "source": source,
        "asr": parsed.source_text,
        "detected_text": parsed.source_text,
    }


def live_parsed_ref_to_slide_payload_with_source_text(parsed, source: str, source_text: str) -> dict:
    payload = live_parsed_ref_to_slide_payload(parsed, source)
    payload["asr"] = source_text
    payload["detected_text"] = source_text
    return payload


def normalized_ref_key(value: str) -> str:
    return re.sub(r"\s+", " ", value.casefold().replace("ё", "е")).strip()


def find_ner_training_span(context: str, ref: str, detected_text: str) -> tuple[int, int, str] | None:
    try:
        from bible_parser_core.parser import parse_live_reference
    except Exception:
        return None

    target_ref = normalized_ref_key(ref)
    detected_key = compact_text(detected_text)
    token_spans = [(match.start(), match.end()) for match in re.finditer(r"\S+", context)]
    candidates: list[tuple[int, int, str, bool]] = []
    for start_index in range(len(token_spans)):
        for end_index in range(start_index + 3, min(len(token_spans), start_index + 20) + 1):
            start = token_spans[start_index][0]
            end = token_spans[end_index - 1][1]
            candidate_text = context[start:end].strip(" ,.;:!?…")
            if len(candidate_text) <= len(detected_text.strip()):
                continue
            parsed = parse_live_reference(candidate_text)
            if parsed is None or normalized_ref_key(parsed.ref) != target_ref:
                continue
            contains_detection = bool(
                detected_key and detected_key in compact_text(candidate_text)
            )
            candidates.append((start, start + len(candidate_text), candidate_text, contains_detection))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (not item[3], len(item[2]), item[0]))
    start, end, text, _contains_detection = candidates[0]
    return start, end, text


def build_ner_incomplete_suggestion(
    detection: dict,
    payload: dict,
    *,
    source: str,
    chunk_index: int,
) -> dict | None:
    context = str(detection.get("context") or "")
    detected_text = str(detection.get("text") or "").strip()
    ref = str(payload.get("ref") or "").strip()
    if not context or not detected_text or not ref:
        return None
    try:
        from bible_parser_core.parser import parse_live_reference

        detected_parsed = parse_live_reference(detected_text)
        if detected_parsed and normalized_ref_key(detected_parsed.ref) == normalized_ref_key(ref):
            return None
    except Exception:
        pass
    span = find_ner_training_span(context, ref, detected_text)
    if span is None:
        return None
    start, end, span_text = span
    return {
        "text": context,
        "entities": [[start, end, "BIBLE_REF"]],
        "ref": ref,
        "span_refs": [
            {
                "start": start,
                "end": end,
                "label": "BIBLE_REF",
                "ref": ref,
                "text": span_text,
            }
        ],
        "source": source,
        "line": chunk_index,
        "confidence": 0.8,
        "needs_review": True,
        "reason": "ner_incomplete_span",
        "tags": ["ner_incomplete_span", "live"],
        "suggested_by": "live_runner.py",
        "ner_detected_text": detected_text,
        "resolved_source": str(payload.get("source") or ""),
    }


def append_ner_training_suggestion(path: Path, suggestion: dict) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        items = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    except json.JSONDecodeError:
        items = []
    if not isinstance(items, list):
        items = []
    key = (
        normalized_ref_key(str(suggestion.get("ref") or "")),
        compact_text(str(suggestion.get("text") or "")),
        tuple(tuple(entity) for entity in suggestion.get("entities") or []),
    )
    for item in items:
        item_key = (
            normalized_ref_key(str(item.get("ref") or "")),
            compact_text(str(item.get("text") or "")),
            tuple(tuple(entity) for entity in item.get("entities") or []),
        )
        if item_key == key:
            return False
    items.append(suggestion)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(items, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(path)
    return True


def slide_payload_to_holyrics_text(payload: dict) -> str:
    ref = str(payload.get("ref") or "").strip()
    verse = str(payload.get("verse") or "").strip()
    if ref and verse:
        return f"{ref}\n\n{verse}"
    return verse or ref


def slide_payload_to_holyrics_body(args: argparse.Namespace, payload: dict) -> dict:
    slide = {"text": slide_payload_to_holyrics_text(payload)}
    if args.holyrics_theme:
        slide["theme"] = {"name": args.holyrics_theme}
    return {"slides": [slide]}


def compact_preview(value: str, limit: int = 240) -> str:
    value = re.sub(r"\s+", " ", value).strip()
    if len(value) <= limit:
        return value
    return value[: limit - 1].rstrip() + "…"


def seconds_between(start: str | None, end: str | None) -> float | None:
    if not start or not end:
        return None
    try:
        return round((datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds(), 3)
    except ValueError:
        return None


def read_mem_available_mb() -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                value_kb = int(line.split()[1])
                return round(value_kb / 1024, 1)
    except Exception:
        return None
    return None


def read_load_average() -> tuple[float, float, float] | None:
    try:
        one, five, fifteen = os.getloadavg()
        return round(one, 2), round(five, 2), round(fifteen, 2)
    except OSError:
        return None


def read_first_existing_float(paths: list[Path], divisor: float = 1.0) -> float | None:
    for path in paths:
        try:
            raw = path.read_text(encoding="utf-8").strip()
            return round(float(raw) / divisor, 2)
        except Exception:
            continue
    return None


def read_cpu_temp_c() -> float | None:
    return read_first_existing_float(
        [
            Path("/sys/class/thermal/thermal_zone0/temp"),
            Path("/sys/class/hwmon/hwmon0/temp1_input"),
        ],
        divisor=1000.0,
    )


def battery_base_paths() -> list[Path]:
    power_supply = Path("/sys/class/power_supply")
    if not power_supply.exists():
        return []
    return [path for path in power_supply.iterdir() if path.name.startswith("BAT")]


def read_battery_status() -> dict[str, Any]:
    for base in battery_base_paths():
        try:
            status = (base / "status").read_text(encoding="utf-8").strip()
        except Exception:
            status = ""
        capacity = read_first_existing_float([base / "capacity"])
        power_w = read_first_existing_float(
            [base / "power_now", base / "current_now"],
            divisor=1_000_000.0,
        )
        energy_wh = read_first_existing_float(
            [base / "energy_now", base / "charge_now"],
            divisor=1_000_000.0,
        )
        return {
            "name": base.name,
            "status": status,
            "capacity_percent": capacity,
            "power_w": power_w,
            "energy_now_wh": energy_wh,
        }
    return {}


def system_sample() -> dict[str, Any]:
    return {
        "captured_at": datetime.now().isoformat(timespec="seconds"),
        "loadavg": read_load_average(),
        "mem_available_mb": read_mem_available_mb(),
        "cpu_temp_c": read_cpu_temp_c(),
        "battery": read_battery_status(),
    }


def config_risk_notes(args: argparse.Namespace) -> list[str]:
    notes: list[str] = []
    battery = read_battery_status()
    if args.whisper_device == "cpu" and args.whisper_model == "small" and args.chunk_seconds <= 8:
        notes.append("CPU + whisper_model=small + short chunks can keep the fan active continuously.")
    if args.whisper_device == "cpu" and args.chunk_seconds <= 6:
        notes.append("6-second chunks are the fastest mode, but they also create the heaviest steady CPU load.")
    if battery.get("status", "").lower() == "discharging":
        notes.append("The system is running on battery; expect extra heat and noticeably higher battery drain.")
    return notes


def build_holyrics_test_payload() -> dict:
    return {
        "ref": "Иоанн 3:16",
        "verse": "Ибо так возлюбил Бог мир, что отдал Сына Своего Единородного...",
        "source": "holyrics-test",
        "asr": "",
        "detected_text": "holyrics-test",
    }


def parsed_ref_is_showable(ref: dict) -> bool:
    if not ref.get("book"):
        return False
    if not ref.get("chapter"):
        return False
    verses = ref.get("verses") or []
    if not verses:
        return False
    texts = ref.get("texts") or {}
    return any(str(texts.get(str(verse)) or "").strip() for verse in verses)


LIVE_BOOK_CUE_WORDS = (
    r"евангел|послание|книга|пророк|псалом|псалтир|"
    r"быт|исход|левит|числ|второзак|навин|суд|руф|царств|"
    r"паралип|ездр|неем|есф|иов|притч|еккл|песн|"
    r"иса|иерем|плач|иезек|дани|осия|оси|иоил|амос|авд|ион|мих|наум|"
    r"аввак|софон|агг|захар|малах|матф|матве|марк|лук|иоанн|"
    r"деяния|деян|римлян|коринф|галат|ефес|филип|колос|фесс|тимоф|"
    r"тит|филим|евре|иаков|петр|петра|иуд|откров"
)

PROMPT_ARTIFACT_BOOK_WORDS = {
    "бытие",
    "исход",
    "левит",
    "числа",
    "второзаконие",
    "навин",
    "судьи",
    "руфь",
    "иов",
    "псалтирь",
    "псалом",
    "притчи",
    "екклесиаст",
    "еклесиаст",
    "еклисиаст",
    "исайя",
    "иеремия",
    "иона",
    "михей",
    "аггей",
    "матфей",
    "марк",
    "лука",
    "иоанн",
    "деяния",
    "римлянам",
    "коринфянам",
    "галатам",
    "ефесянам",
    "филиппийцам",
    "колоссянам",
    "фессалоникийцам",
    "тимофею",
    "титу",
    "евреям",
    "иаков",
    "петра",
    "иуда",
    "откровение",
    "паралипоменон",
}


def looks_like_prompt_artifact(text: str) -> bool:
    normalized = compact_text(text).lower()
    if not normalized:
        return False
    try:
        from bible_parser_core.parser import normalize_text as normalize_live_ref_text

        normalized = normalize_live_ref_text(normalized)
    except Exception:
        pass
    if re.search(r"\d|\b(глава|стих)\b", normalized):
        return False
    words = re.findall(r"[а-яa-z]+", normalized)
    if len(words) < 2 or len(words) > 8:
        return False
    book_like = [word for word in words if word in PROMPT_ARTIFACT_BOOK_WORDS]
    return len(book_like) >= 2 and len(book_like) / len(words) >= 0.75


def reference_like_segments(text: str) -> list[str]:
    parts = [part.strip() for part in re.split(r"[.!?;…]+", text) if part.strip()]
    segments = []
    for part in parts:
        compact = compact_text(part)
        if not compact:
            continue
        lowered = compact.lower()
        if re.search(r"\b(стих|псалом)\b", lowered) or re.search(r"\d+\s*:\s*\d+", compact):
            segments.append(compact)
            continue
        if re.search(r"\bглав\w*\b", lowered) and re.search(rf"\b({LIVE_BOOK_CUE_WORDS})", lowered):
            segments.append(compact)
    return segments


def parse_text_to_slide_payloads(text: str, context: str, source: str) -> list[dict]:
    payloads: list[dict] = []
    seen_refs: set[str] = set()

    def add_payload(payload: dict) -> None:
        key = slide_payload_key(payload)
        if not key or key in seen_refs:
            return
        seen_refs.add(key)
        payloads.append(payload)

    try:
        from bible_parser_core.parser import parse_live_reference
        from bible_parser_core.reference_resolver import resolve_best_reference_candidate

        full_parsed = parse_live_reference(text)
        if full_parsed:
            full_payload = live_parsed_ref_to_slide_payload(full_parsed, f"{source}:direct")
            if payload_is_range(full_payload) and text_has_range_hint(text):
                return [full_payload]

        for segment in reference_like_segments(text):
            resolved = resolve_best_reference_candidate(segment)
            if resolved:
                parsed = parse_live_reference(resolved.ref)
                if parsed:
                    add_payload(live_parsed_ref_to_slide_payload_with_source_text(parsed, f"{source}:resolver", segment))
            parsed = parse_live_reference(segment)
            if parsed:
                add_payload(live_parsed_ref_to_slide_payload(parsed, f"{source}:segment"))
        if payloads:
            if full_parsed:
                full_payload = live_parsed_ref_to_slide_payload(full_parsed, f"{source}:direct")
                if any(payload_same_slot_different_numbered_book(full_payload, payload) for payload in payloads):
                    return [full_payload]
            return payloads

        if full_parsed:
            add_payload(live_parsed_ref_to_slide_payload(full_parsed, f"{source}:direct"))

        resolved = resolve_best_reference_candidate(text)
        if resolved:
            parsed = parse_live_reference(resolved.ref)
            if parsed:
                add_payload(live_parsed_ref_to_slide_payload_with_source_text(parsed, f"{source}:resolver-direct", text))

    except Exception:
        pass
    if payloads:
        return payloads

    if not fallback_candidate_has_reference_cue(text):
        return []

    try:
        from get_verses_main_6 import extract_references_parallel

        with contextlib.redirect_stdout(io.StringIO()):
            refs = extract_references_parallel(text, verbose=False)
    except Exception:
        return []

    refs = [ref for ref in refs if parsed_ref_is_showable(ref)]
    for ref in refs:
        add_payload(ref_to_slide_payload(ref, text, context, source))
    return payloads


def payload_ref_parts(payload: dict) -> tuple[str, int | None, int | None, int | None]:
    ref = str(payload.get("ref") or "").strip()
    match = re.match(r"(.+?)\s+(\d+):(\d+)(?:-(\d+))?$", ref)
    if not match:
        return ref, None, None, None
    book = match.group(1).strip()
    chapter = int(match.group(2))
    start_verse = int(match.group(3))
    end_verse = int(match.group(4) or match.group(3))
    return book, chapter, start_verse, end_verse


def payload_verse_count(payload: dict) -> int:
    _book, _chapter, start_verse, end_verse = payload_ref_parts(payload)
    if start_verse is None or end_verse is None:
        return 1
    return max(1, end_verse - start_verse + 1)


def payload_is_range(payload: dict) -> bool:
    return payload_verse_count(payload) > 1


def text_has_range_hint(text: str) -> bool:
    if not text.strip():
        return False
    normalized = compact_text(text).lower()
    try:
        from bible_parser_core.parser import normalize_text as normalize_live_ref_text

        normalized = normalize_live_ref_text(text)
    except Exception:
        pass
    range_patterns = (
        r"\bс\s+\d+\s+по\s+\d+(?:\s+стих)?\b",
        r"\bс\s+\d+\s+по\b",
        r"\bс\s+\d+\s+стих\s+по\s+\d+(?:\s+стих)?\b",
        r"\bс\s+\d+\s+стих\s+и\s+до\s+\d+(?:\s+стих)?\b",
        r"\b(?:с\s+)?\d+\s+стих\s+и\s+до\s+конца\s+глава\b",
        r"\b(?:\d+\s+)?\d+\s+по\s+\d+\s+стих\b",
        r"\bстих\s+\d+\s+\d+\s+из\s+\d+\s+глава\b",
        r"\b\d+\s+\d+\s+из\s+стих\s+\d+\s+глава\b",
        r"\bстих\s+\d+\s+и\s+\d+\b",
        r"\bс\s+(?:перв\w+|втор\w+|трет\w+|четверт\w+|пят\w+)\s+по\b",
        r"\bпо\s+(?:перв\w+|втор\w+|трет\w+|четверт\w+|пят\w+)\s+стих\w*\b",
        r"\bс\s+(?:\d+|перв\w+|втор\w+|трет\w+|четверт\w+|пят\w+)\s*$",
    )
    return any(re.search(pattern, normalized) for pattern in range_patterns)


def payload_has_range_hint(payload: dict, detected_text: str = "") -> bool:
    if payload_is_range(payload):
        return False
    text = detected_text or str(payload.get("detected_text") or "")
    return text_has_range_hint(text)


def payload_contains_ref(container: dict, contained: dict) -> bool:
    container_book, container_chapter, container_start, container_end = payload_ref_parts(container)
    contained_book, contained_chapter, contained_start, contained_end = payload_ref_parts(contained)
    if None in {container_chapter, container_start, container_end, contained_chapter, contained_start, contained_end}:
        return False
    return (
        container_book == contained_book
        and container_chapter == contained_chapter
        and container_start <= contained_start
        and container_end >= contained_end
    )


def payload_same_book(left: dict, right: dict) -> bool:
    left_book, _left_chapter, _left_start, _left_end = payload_ref_parts(left)
    right_book, _right_chapter, _right_start, _right_end = payload_ref_parts(right)
    return bool(left_book and right_book and left_book == right_book)


def text_is_chapter_only_reference(text: str) -> bool:
    normalized = compact_text(text).lower()
    try:
        from bible_parser_core.parser import normalize_text as normalize_live_ref_text

        normalized = normalize_live_ref_text(text)
    except Exception:
        pass
    return bool(re.search(r"\bглава\b", normalized)) and not bool(
        re.search(r"\bстих\b|\d+\s*:\s*\d+", normalized)
    )


def text_is_incomplete_reference_fragment(text: str) -> bool:
    normalized = compact_text(text).lower()
    try:
        from bible_parser_core.parser import book_candidates, normalize_text as normalize_live_ref_text

        normalized = normalize_live_ref_text(text)
        if book_candidates(normalized):
            return False
    except Exception:
        pass
    return bool(re.search(r"\b(глава|стих)\b", normalized))


def payload_detected_text_contains(container: dict, contained: dict) -> bool:
    container_text = compact_text(str(container.get("detected_text") or "")).lower()
    contained_text = compact_text(str(contained.get("detected_text") or "")).lower()
    try:
        from bible_parser_core.parser import normalize_text as normalize_live_ref_text

        container_text = normalize_live_ref_text(container_text)
        contained_text = normalize_live_ref_text(contained_text)
    except Exception:
        pass
    return bool(container_text and contained_text and contained_text in container_text)


def unnumbered_book_name(book: str) -> str:
    return re.sub(r"^\d+\s+", "", book).strip()


def payload_same_slot_different_numbered_book(left: dict, right: dict) -> bool:
    left_book, left_chapter, left_start, left_end = payload_ref_parts(left)
    right_book, right_chapter, right_start, right_end = payload_ref_parts(right)
    if None in {left_chapter, left_start, left_end, right_chapter, right_start, right_end}:
        return False
    if (left_chapter, left_start, left_end) != (right_chapter, right_start, right_end):
        return False
    if left_book == right_book:
        return False
    return unnumbered_book_name(left_book) == unnumbered_book_name(right_book)


def fallback_payload_score(payload: dict) -> tuple[int, int, int, int]:
    ref = str(payload.get("ref") or "")
    detected_text = str(payload.get("detected_text") or "")
    source = str(payload.get("source") or "")
    range_bonus = 100 if payload_is_range(payload) else 0
    direct_bonus = 10 if source.endswith(":direct") else 0
    return (range_bonus, payload_verse_count(payload), direct_bonus, len(detected_text))


def select_best_fallback_payloads(payloads: list[dict]) -> list[dict]:
    if not payloads:
        return []
    best_by_ref: dict[str, dict] = {}
    for payload in payloads:
        key = slide_payload_key(payload)
        existing = best_by_ref.get(key)
        if existing is None or fallback_payload_score(payload) > fallback_payload_score(existing):
            best_by_ref[key] = payload

    unique = list(best_by_ref.values())
    filtered = []
    for payload in unique:
        if not payload_is_range(payload) and any(
            payload_contains_ref(range_payload, payload) for range_payload in unique if payload_is_range(range_payload)
        ):
            continue
        if not payload_is_range(payload) and payload_has_range_hint(payload) and any(
            payload_is_range(range_payload)
            and payload_same_book(range_payload, payload)
            and payload_detected_text_contains(range_payload, payload)
            for range_payload in unique
        ):
            continue
        if any(
            payload_same_slot_different_numbered_book(other_payload, payload)
            and payload_detected_text_contains(other_payload, payload)
            for other_payload in unique
        ):
            continue
        filtered.append(payload)
    return filtered


def resolve_detection_to_slide(detection: dict) -> dict:
    detected_text = str(detection.get("text") or "").strip()
    context = str(detection.get("context") or "")
    payloads = parse_text_to_slide_payloads(detected_text, context, "live_bible_ref_mvp:ner")
    if payloads and context:
        context_payloads = parse_text_to_slide_payloads(context, context, "live_bible_ref_mvp:ner-context")
        for context_payload in context_payloads:
            if payload_is_range(context_payload) and any(
                payload_contains_ref(context_payload, payload) for payload in payloads
            ):
                return context_payload
    if payloads and context:
        try:
            from bible_parser_core.parser import parse_live_reference

            context_parsed = parse_live_reference(context)
        except Exception:
            context_parsed = None
        if context_parsed:
            context_payload = live_parsed_ref_to_slide_payload(context_parsed, "live_bible_ref_mvp:ner-context:direct")
            if (
                payload_is_range(context_payload)
                and text_has_range_hint(context)
                and (
                    text_is_chapter_only_reference(detected_text)
                    or text_is_incomplete_reference_fragment(detected_text)
                )
            ):
                return context_payload
            if any(payload_same_slot_different_numbered_book(context_payload, payload) for payload in payloads):
                return context_payload
        context_payloads = parse_text_to_slide_payloads(context, context, "live_bible_ref_mvp:ner-context")
        for context_payload in context_payloads:
            context_ref = slide_payload_key(context_payload)
            if any(
                payload_contains_ref(context_payload, payload) and context_ref != slide_payload_key(payload)
                for payload in payloads
            ):
                return context_payload
            if any(payload_same_slot_different_numbered_book(context_payload, payload) for payload in payloads):
                return context_payload
    if payloads:
        return payloads[0]
    if context:
        context_payloads = parse_text_to_slide_payloads(context, context, "live_bible_ref_mvp:ner-context")
        if context_payloads:
            selected_context_payloads = select_best_fallback_payloads(context_payloads)
            if text_is_incomplete_reference_fragment(detected_text):
                range_payloads = [
                    payload for payload in selected_context_payloads if payload_is_range(payload)
                ]
                if range_payloads:
                    return range_payloads[0]
            if selected_context_payloads:
                return selected_context_payloads[0]
    return {
        "ref": detected_text,
        "verse": "Текст цитаты пока не найден.",
        "source": "live_bible_ref_mvp:ner",
        "asr": context,
        "detected_text": detected_text,
    }


def fallback_candidate_has_reference_cue(text: str) -> bool:
    normalized = compact_text(text).lower()
    try:
        from bible_parser_core.parser import normalize_text as normalize_live_ref_text

        normalized = normalize_live_ref_text(text)
    except Exception:
        pass
    has_ref_marker = bool(re.search(r"\b(глава|стих|псалом)\b|\d+\s*:\s*\d+", normalized))
    if not has_ref_marker:
        return False
    if re.search(rf"\b({LIVE_BOOK_CUE_WORDS})", normalized):
        return True
    if re.search(r"\bбыт(?:ие|ия|иев|ья)\b", normalized):
        return True
    return bool(re.search(r"\bбытие\b.{0,30}\b(глава|стих|\d+\s*:\s*\d+)", normalized))


def fallback_slide_payloads_from_chunks(
    chunks: list[TranscriptChunk],
    context_chunks: int,
    normalize_asr: bool = True,
    reference_memory: ReferenceMemory | None = None,
    current_chunk: int = 0,
    chunk_seconds: int = 8,
    memory_seconds: float = 60.0,
    same_place_memory_seconds: float = DEFAULT_SAME_PLACE_MEMORY_SECONDS,
) -> list[dict]:
    if not chunks or not chunks[-1].text.strip():
        return []

    texts = [chunk.text.strip() for chunk in chunks if chunk.text.strip()]
    if not texts:
        return []

    current = texts[-1]
    candidates = [current]
    current_for_cue = normalize_asr_for_ner(current) if normalize_asr else current
    current_normalized = compact_text(current_for_cue)
    current_books = []
    try:
        from bible_parser_core.parser import book_candidates, normalize_text

        current_books = book_candidates(normalize_text(current_for_cue))
    except Exception:
        pass
    current_has_book = bool(
        re.search(rf"\b({LIVE_BOOK_CUE_WORDS})", current_normalized)
        or any(candidate.score >= 0.9 for candidate in current_books)
    )
    current_has_ref_marker = bool(
        re.search(r"\b(глав\w*|стих\w*|псал\w*)\b|\d+\s*:\s*\d+", current_normalized)
    )
    if not current_has_book and not current_has_ref_marker:
        return []
    current_has_chapter = bool(re.search(r"\bглав\w*\b", current_normalized))
    current_has_verse = bool(re.search(r"\bстих\w*\b|\d+\s*:\s*\d+", current_normalized))
    if current_has_book and current_has_chapter and not current_has_verse:
        return []
    current_has_one_chapter_book = False
    if current_has_book:
        try:
            from bible_parser_core.parser import ONE_CHAPTER_BOOKS

            explicit_numbered_books = [
                candidate
                for candidate in current_books
                if re.match(r"^[1234]\s", candidate.book)
                and re.match(r"^[1234]\s", candidate.text)
            ]
            if explicit_numbered_books:
                current_has_one_chapter_book = explicit_numbered_books[0].book in ONE_CHAPTER_BOOKS
            else:
                current_has_one_chapter_book = any(
                    candidate.book in ONE_CHAPTER_BOOKS for candidate in current_books
                )
        except Exception:
            pass
    if (
        current_has_book
        and current_has_verse
        and not current_has_chapter
        and not current_has_one_chapter_book
    ):
        return []
    current_payloads = parse_text_to_slide_payloads(
        current_for_cue,
        current_for_cue,
        "live_bible_ref_mvp:fallback-current",
    )
    if reference_memory:
        pending_payloads: list[dict] = []
        for pending_text in reference_memory.pending_candidate_texts(
            current,
            current_chunk,
            chunk_seconds,
            memory_seconds,
        ):
            normalized_pending_text = normalize_asr_for_ner(pending_text) if normalize_asr else pending_text
            pending_payloads.extend(
                parse_text_to_slide_payloads(
                    normalized_pending_text,
                    normalized_pending_text,
                    "live_bible_ref_mvp:fallback-pending",
                )
            )
        range_pending_payloads = [payload for payload in pending_payloads if payload_is_range(payload)]
        if range_pending_payloads:
            return select_best_fallback_payloads(range_pending_payloads)
    if current_payloads:
        return select_best_fallback_payloads(current_payloads)
    if reference_memory:
        memory_payloads: list[dict] = []
        for memory_text in reference_memory.candidate_texts(
            current,
            current_chunk,
            chunk_seconds,
            memory_seconds,
            same_place_memory_seconds,
        ):
            normalized_memory_text = normalize_asr_for_ner(memory_text) if normalize_asr else memory_text
            memory_payloads.extend(
                parse_text_to_slide_payloads(
                    normalized_memory_text,
                    normalized_memory_text,
                    "live_bible_ref_mvp:fallback-memory",
                )
            )
        if memory_payloads:
            return select_best_fallback_payloads(memory_payloads)

    if not current_has_book:
        max_join = min(context_chunks, len(texts))
        for size in range(2, max_join + 1):
            joined = "\n".join(texts[-size:])
            joined_for_cue = normalize_asr_for_ner(joined) if normalize_asr else joined
            joined_compact = compact_text(joined_for_cue)
            if not re.search(r"\b(глава|стих|псалом)\b", joined_compact):
                continue
            candidates.append(joined)

    if len(texts) >= 2 and not current_has_book:
        previous = texts[-2]
        previous_for_cue = normalize_asr_for_ner(previous) if normalize_asr else previous
        current_compact = compact_text(current_for_cue)
        previous_compact = compact_text(previous_for_cue)
        current_has_chapter_or_verse = bool(re.search(r"\b(глава|стих|псалом)\b", current_compact))
        previous_looks_like_book = bool(
            re.search(r"\b(евангел|послание|книга|псалом|притчи|пророка)\b", previous_compact)
        )
        previous_has_chapter_or_verse = bool(re.search(r"\b(глава|стих)\b", previous_compact))
        if current_has_chapter_or_verse and previous_looks_like_book and not previous_has_chapter_or_verse:
            candidates.append(f"{previous}\n{current}")

    payloads: list[dict] = []
    seen_refs: set[str] = set()
    for candidate in candidates:
        memory_candidates = (
            reference_memory.candidate_texts(
                candidate,
                current_chunk,
                chunk_seconds,
                memory_seconds,
                same_place_memory_seconds,
            )
            if reference_memory
            else []
        )
        pending_candidates = (
            reference_memory.pending_candidate_texts(candidate, current_chunk, chunk_seconds, memory_seconds)
            if reference_memory
            else []
        )
        for candidate_text in [candidate, *memory_candidates, *pending_candidates]:
            text = normalize_asr_for_ner(candidate_text) if normalize_asr else candidate_text
            if not fallback_candidate_has_reference_cue(text):
                continue
            for payload in parse_text_to_slide_payloads(text, text, "live_bible_ref_mvp:fallback"):
                key = slide_payload_key(payload)
                if key in seen_refs:
                    continue
                seen_refs.add(key)
                payloads.append(payload)
    return select_best_fallback_payloads(payloads)


def slide_payload_is_showable(payload: dict) -> bool:
    return bool(payload.get("ref") and payload.get("verse") and payload.get("verse") != "Текст цитаты пока не найден.")


def should_run_context_quote_search(
    ner_detection_found: bool,
    code_payload_found: bool,
    fallback_payloads: list[dict],
) -> bool:
    return ner_detection_found and not code_payload_found and not fallback_payloads


def slide_payload_key(payload: dict) -> str:
    return compact_text(str(payload.get("ref") or ""))


def post_slide_update(slide_url: str, payload: dict) -> bool:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = request.Request(
        slide_url,
        data=data,
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    try:
        with request.urlopen(req, timeout=1.5) as response:
            return 200 <= response.status < 300
    except URLError:
        return False


def local_ipv4_addresses() -> list[str]:
    addresses: list[str] = []

    def add(address: str) -> None:
        if address and address not in addresses and not address.startswith("127."):
            addresses.append(address)

    try:
        for address in socket.gethostbyname_ex(socket.gethostname())[2]:
            add(address)
    except OSError:
        pass

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            add(sock.getsockname()[0])
    except OSError:
        pass

    return addresses


def holyrics_candidate_urls(holyrics_url: str) -> list[str]:
    value = str(holyrics_url or "").strip()
    urls: list[str] = []

    def add(url: str) -> None:
        if url not in urls:
            urls.append(url)

    if value and value.lower() != "auto":
        explicit = value.rstrip("/")
        add(explicit)
        try:
            from urllib.parse import urlsplit

            parsed = urlsplit(explicit)
            if parsed.hostname not in {"127.0.0.1", "localhost"}:
                return urls
        except ValueError:
            return urls

    for host in [*local_ipv4_addresses(), "127.0.0.1", "localhost"]:
        for port in DEFAULT_HOLYRICS_PORTS:
            add(f"http://{host}:{port}")
    return urls


def describe_holyrics_target(args: argparse.Namespace) -> str:
    if str(args.holyrics_url).strip().lower() != "auto":
        return f"{str(args.holyrics_url).rstrip('/')}/api/{args.holyrics_action}"
    urls = holyrics_candidate_urls(args.holyrics_url)
    return "auto: " + ", ".join(f"{url}/api/{args.holyrics_action}" for url in urls)


def parse_holyrics_response(body: str) -> tuple[bool, str]:
    if not body:
        return True, ""
    try:
        parsed = json.loads(body)
    except json.JSONDecodeError:
        return True, ""

    if parsed.get("status") == "ok":
        nested = parsed.get("response")
        if isinstance(nested, dict) and nested.get("status") == "error":
            return False, f"holyrics_error:{nested.get('error') or nested}"
        return True, ""

    api_map = parsed.get("map")
    if isinstance(api_map, dict):
        if str(api_map.get("key_ok")).lower() == "false":
            key_error = api_map.get("key_error") or "invalid"
            if key_error == "not_found":
                return False, "holyrics_token_not_found"
            return False, f"holyrics_token_error:{key_error}"
        if str(api_map.get("key_ok")).lower() == "true":
            return True, ""

    error = parsed.get("error") or parsed
    return False, f"holyrics_error:{error}"


def post_holyrics_url(args: argparse.Namespace, base_url: str, payload: dict) -> tuple[bool, str]:
    base_url = str(base_url).rstrip("/")
    query = urlencode({"token": args.holyrics_token})
    url = f"{base_url}/api/{args.holyrics_action}?{query}"
    holyrics_payload = slide_payload_to_holyrics_body(args, payload)

    data = json.dumps(holyrics_payload, ensure_ascii=False).encode("utf-8")
    req = request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with request.urlopen(req, timeout=args.holyrics_timeout) as response:
            body = response.read().decode("utf-8", errors="replace").strip()
            if not (200 <= response.status < 300):
                return False, f"holyrics_http_{response.status}"
            return parse_holyrics_response(body)
    except HTTPError as exc:
        return False, f"holyrics_http_{exc.code}"
    except URLError as exc:
        return False, f"holyrics_unavailable:{exc.reason}"


def post_holyrics_update(args: argparse.Namespace, payload: dict) -> tuple[bool, str]:
    if not args.holyrics_token:
        return False, "holyrics_token_missing"

    auto_target = str(args.holyrics_url).strip().lower() == "auto"
    reasons: list[str] = []
    for url in holyrics_candidate_urls(args.holyrics_url):
        ok, reason = post_holyrics_url(args, url, payload)
        if ok:
            if auto_target:
                args.holyrics_url = url
            return True, ""
        if reason.startswith("holyrics_token_") or reason.startswith("holyrics_error:"):
            return False, reason
        reasons.append(f"{url}={reason}")
    return False, ";".join(reasons) or "holyrics_unavailable"


def write_live_log(
    output_dir: Path,
    run_dir: Path,
    chunks: list[TranscriptChunk],
    detections: list[dict],
    slide_events: list[dict],
    system_samples: list[dict],
    args: argparse.Namespace,
) -> None:
    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "args": {
            "chunk_seconds": args.chunk_seconds,
            "max_chunks": args.max_chunks,
            "record_method": args.record_method,
            "input_device": args.input_device,
            "whisper_model": args.whisper_model,
            "language": args.language,
            "asr_overlap_seconds": args.asr_overlap_seconds,
            "reference_memory_seconds": args.reference_memory_seconds,
            "same_place_memory_seconds": args.same_place_memory_seconds,
            "bible_whisper_prompt": bool(getattr(args, "bible_whisper_prompt", False)),
            "whisper_prompt_enabled": whisper_initial_prompt(args) is not None,
            "whisper_initial_prompt": whisper_initial_prompt(args) or "",
            "ner_model": str(args.ner_model),
            "ner_training_queue": str(args.ner_training_queue),
            "asr_normalize": not args.no_asr_normalize,
            "low_latency": args.low_latency,
            "slide_output": args.slide_output,
            "approval_mode": args.approval_mode,
            "approval_host": args.approval_host,
            "approval_port": args.approval_port,
            "holyrics_url": args.holyrics_url,
            "holyrics_action": args.holyrics_action,
            "holyrics_theme": args.holyrics_theme,
        },
        "chunks": [chunk.__dict__ for chunk in chunks],
        "detections": detections,
        "slide_events": slide_events,
        "system_samples": system_samples,
    }
    json_text = json.dumps(payload, ensure_ascii=False, indent=2)
    plain_text = "\n".join(chunk.text for chunk in chunks if chunk.text) + "\n"
    for target_dir in (output_dir, run_dir):
        target_dir.mkdir(parents=True, exist_ok=True)
        (target_dir / "last_run.json").write_text(json_text, encoding="utf-8")
        (target_dir / "last_run.txt").write_text(plain_text, encoding="utf-8")


def choose_whisper_python(value: str | None) -> str | None:
    if value:
        return value
    if DEFAULT_WHISPER_PYTHON.exists():
        return str(DEFAULT_WHISPER_PYTHON)
    return None


def run_holyrics_test(args: argparse.Namespace) -> int:
    args.ner_model = Path(args.ner_model)
    if args.no_slide_output:
        args.slide_output = "none"

    print(f"Holyrics output: {describe_holyrics_target(args)}", flush=True)
    ok, reason = post_holyrics_update(args, build_holyrics_test_payload())
    if ok:
        print("Holyrics test: OK", flush=True)
        return 0

    print(f"Holyrics test: FAILED ({reason})", flush=True)
    if reason == "holyrics_token_missing":
        print("Укажите --holyrics-token или переменную окружения HOLYRICS_TOKEN.", flush=True)
    return 1


def close_transcriber_safely(transcriber) -> None:
    if transcriber is None:
        return
    try:
        transcriber.close()
    except KeyboardInterrupt:
        raise
    except Exception as exc:
        print(f"Whisper worker close warning: {exc}", flush=True)


def apply_low_latency_profile(args: argparse.Namespace) -> None:
    if not args.low_latency:
        return
    args.chunk_seconds = 6
    args.context_chunks = max(args.context_chunks, 4)


def run_live(args: argparse.Namespace) -> int:
    args.ner_model = Path(args.ner_model)
    if not args.ner_model.exists():
        raise SystemExit(
            f"Не найдена NER-модель: {args.ner_model}\n"
            "Для установленной копии LiVerse модель должна находиться в "
            "artifacts/models/bible_ner_model_clean_v1/model-best."
        )
    args.whisper_python = choose_whisper_python(args.whisper_python)
    apply_low_latency_profile(args)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = output_dir / "runs" / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)

    nlp = None
    transcriber = None
    chunks: list[TranscriptChunk] = []
    logged_chunks: list[TranscriptChunk] = []
    all_detections: list[dict] = []
    slide_events: list[dict] = []
    system_samples: list[dict] = []
    seen: set[str] = set()
    shown_slide_refs: set[str] = set()
    reference_memory = ReferenceMemory()
    slide_warning_printed = False
    approval_server_started = False
    active_record_job: RecordJob | None = None
    previous_recorded_wav: Path | None = None

    def send_slide_payload(payload: dict, label: str, chunk_index: int, detected_text: str = "") -> bool:
        nonlocal slide_warning_printed
        sent_at = datetime.now().isoformat(timespec="seconds")
        event_chunk = next((chunk for chunk in chunks if chunk.index == chunk_index), None)
        event = {
            "chunk": chunk_index,
            "sent_at": sent_at,
            "label": label,
            "output": args.slide_output,
            "ref": str(payload.get("ref") or ""),
            "source": str(payload.get("source") or ""),
            "detected_text": detected_text or str(payload.get("detected_text") or ""),
            "text_preview": compact_preview(slide_payload_to_holyrics_text(payload)),
            "seconds_from_chunk_start_to_sent": seconds_between(event_chunk.started_at, sent_at) if event_chunk else None,
            "seconds_after_asr_to_sent": seconds_between(event_chunk.transcribed_at, sent_at) if event_chunk else None,
            "showable": slide_payload_is_showable(payload),
            "posted": False,
            "posted_targets": [],
            "reason": "",
        }
        if not slide_payload_is_showable(payload):
            event["reason"] = "incomplete_ref_or_missing_verse_text"
            slide_events.append(event)
            print(f"  SLIDE {label}: пропуск, ссылка неполная или текст стиха не найден", flush=True)
            return False
        if payload_has_range_hint(payload, event["detected_text"]):
            event["reason"] = "range_hint_deferred"
            slide_events.append(event)
            print(f"  SLIDE {label}: диапазон выглядит неполным, жду следующий чанк", flush=True)
            return False
        key = slide_payload_key(payload)
        if key in shown_slide_refs:
            event["reason"] = "duplicate_ref"
            slide_events.append(event)
            print(f"  SLIDE {label}: пропуск повтора {payload['ref']}", flush=True)
            return False
        print(f"  SLIDE {label}: {payload['ref']}", flush=True)
        if args.approval_mode == "web":
            from live_scripture_presenter.slide_server import submit_candidate

            submit_candidate(
                {
                    **payload,
                    "chunk": chunk_index,
                    "label": label,
                }
            )
            event["reason"] = "awaiting_operator_approval"
            event["posted_targets"].append("operator")
            slide_events.append(event)
            print("  Ожидает подтверждения на телефоне", flush=True)
            return True
        if args.slide_output == "none":
            shown_slide_refs.add(key)
            reference_memory.remember_payload(payload, chunk_index)
            event["posted"] = True
            event["reason"] = "slide_output_disabled"
            slide_events.append(event)
            return True
        reasons: list[str] = []
        if args.slide_output in {"holyrics", "both"}:
            ok, reason = post_holyrics_update(args, payload)
            if ok:
                event["posted_targets"].append("holyrics")
                print("  Holyrics updated", flush=True)
            else:
                reasons.append(reason)
                print(f"  Holyrics update failed: {reason}", flush=True)
        if args.slide_output in {"web", "both"}:
            if post_slide_update(args.slide_url, payload):
                event["posted_targets"].append("web")
                print("  web slide updated", flush=True)
            else:
                reasons.append("slide_server_unavailable")
                if not slide_warning_printed:
                    print(
                        "  slide server недоступен; запустите с --start-slide-server "
                        "или отдельно python slide_server.py",
                        flush=True,
                    )
                    slide_warning_printed = True

        if event["posted_targets"]:
            shown_slide_refs.add(key)
            reference_memory.remember_payload(payload, chunk_index)
            event["posted"] = True
            slide_events.append(event)
            return True
        event["reason"] = ";".join(reasons) or "no_output_target"
        slide_events.append(event)
        return False

    stopped_by_user = False

    def handle_operator_decision(action: str, candidate: dict) -> tuple[bool, str]:
        chunk_index = int(candidate.get("chunk") or 0)
        decided_at = datetime.now().isoformat(timespec="seconds")
        if action == "reject":
            slide_events.append(
                {
                    "chunk": chunk_index,
                    "sent_at": decided_at,
                    "label": "operator",
                    "output": "holyrics",
                    "ref": str(candidate.get("ref") or ""),
                    "source": str(candidate.get("source") or ""),
                    "detected_text": str(candidate.get("detected_text") or ""),
                    "text_preview": compact_preview(slide_payload_to_holyrics_text(candidate)),
                    "showable": True,
                    "posted": False,
                    "posted_targets": [],
                    "reason": "operator_rejected",
                }
            )
            print(f"  OPERATOR rejected: {candidate.get('ref')}", flush=True)
            return True, ""

        key = slide_payload_key(candidate)
        if key in shown_slide_refs:
            return True, "duplicate_ref"
        ok, reason = post_holyrics_update(args, candidate)
        slide_events.append(
            {
                "chunk": chunk_index,
                "sent_at": decided_at,
                "label": "operator",
                "output": "holyrics",
                "ref": str(candidate.get("ref") or ""),
                "source": str(candidate.get("source") or ""),
                "detected_text": str(candidate.get("detected_text") or ""),
                "text_preview": compact_preview(slide_payload_to_holyrics_text(candidate)),
                "showable": True,
                "posted": ok,
                "posted_targets": ["holyrics"] if ok else [],
                "reason": "operator_approved" if ok else reason,
            }
        )
        if not ok:
            print(f"  OPERATOR approve failed: {reason}", flush=True)
            return False, reason
        shown_slide_refs.add(key)
        reference_memory.remember_payload(candidate, chunk_index)
        print(f"  OPERATOR approved: {candidate.get('ref')}", flush=True)
        print("  Holyrics updated", flush=True)
        return True, ""

    try:
        print(f"Загрузка spaCy NER: {args.ner_model}", flush=True)
        nlp = load_spacy_model(args.ner_model)
        if args.whisper_python:
            print(f"Whisper worker: {args.whisper_python}", flush=True)
        else:
            print("Whisper worker: текущий Python", flush=True)
        print(
            f"Chunk seconds: {args.chunk_seconds}; context chunks: {args.context_chunks}; "
            f"ASR overlap: {args.asr_overlap_seconds:g}s; "
            f"reference memory: {args.reference_memory_seconds:g}s; "
            f"same-place memory: {args.same_place_memory_seconds:g}s",
            flush=True,
        )
        if whisper_initial_prompt(args):
            prompt_label = "Bible" if getattr(args, "bible_whisper_prompt", False) else "custom"
            print(f"Whisper prompt: enabled ({prompt_label})", flush=True)
        else:
            print("Whisper prompt: disabled", flush=True)
        for note in config_risk_notes(args):
            print(f"Warning: {note}", flush=True)
        if args.no_slide_output:
            args.slide_output = "none"
        if args.approval_mode == "web":
            try:
                from live_scripture_presenter.slide_server import start_server_thread

                start_server_thread(
                    args.approval_host,
                    args.approval_port,
                    decision_callback=handle_operator_decision,
                    open_qr=args.approval_open_qr,
                    open_browser=args.approval_open_browser,
                )
                approval_server_started = True
            except OSError as exc:
                raise SystemExit(f"Не удалось запустить пульт подтверждения: {exc}") from exc
        if (
            args.start_slide_server
            and args.slide_output in {"web", "both"}
            and not approval_server_started
        ):
            try:
                from live_scripture_presenter.slide_server import start_server_thread

                start_server_thread(args.slide_host, args.slide_port)
            except OSError as exc:
                print(f"Slide server not started: {exc}", flush=True)
                print(f"Trying existing slide server: http://{args.slide_host}:{args.slide_port}", flush=True)
        elif args.start_slide_server:
            print("Slide server не запускается: выбран вывод в Holyrics.", flush=True)
        if args.slide_output in {"web", "both"}:
            print(f"Slide output: {args.slide_url}", flush=True)
        if args.slide_output in {"holyrics", "both"}:
            print(f"Holyrics output: {describe_holyrics_target(args)}", flush=True)
            if not args.holyrics_token:
                print(
                    "Holyrics token не задан. Укажите --holyrics-token или переменную окружения HOLYRICS_TOKEN.",
                    flush=True,
                )
        transcriber = build_whisper_transcriber(args)
        print("Ctrl+C остановит прослушивание.\n", flush=True)
        print(f"[1] запись {args.chunk_seconds} сек...", flush=True)
        active_record_job = start_record_job(1, run_dir / "chunk_0001.wav", args)
        while active_record_job is not None:
            completed_job = active_record_job
            wait_record_job(completed_job, args)
            active_record_job = None

            next_index = completed_job.index + 1
            if args.max_chunks <= 0 or next_index <= args.max_chunks:
                print(
                    f"[{next_index}] запись {args.chunk_seconds} сек... "
                    f"(параллельно распознаётся кусок {completed_job.index})",
                    flush=True,
                )
                active_record_job = start_record_job(
                    next_index,
                    run_dir / f"chunk_{next_index:04d}.wav",
                    args,
                )

            asr_wav = prepare_asr_wav(completed_job.wav_path, previous_recorded_wav, run_dir, args)
            started = time.monotonic()
            segments, _info = transcriber.transcribe(asr_wav)
            elapsed = time.monotonic() - started
            transcribed_at = datetime.now().isoformat(timespec="seconds")
            raw_text = " ".join(segment["text"] for segment in segments).strip()
            previous_text = chunks[-1].text if chunks else ""
            text, dedup_removed_prefix, dedup_overlap_words = deduplicate_asr_overlap(previous_text, raw_text)
            prompt_artifact_text = text if looks_like_prompt_artifact(text) else ""
            if prompt_artifact_text:
                text = ""
            chunk = TranscriptChunk(
                index=completed_job.index,
                started_at=completed_job.started_at,
                wav=str(completed_job.wav_path),
                text=text,
                transcribed_at=transcribed_at,
                asr_seconds=round(elapsed, 3),
                segments=segments,
                raw_text=raw_text,
                dedup_removed_prefix=dedup_removed_prefix,
                dedup_overlap_words=dedup_overlap_words,
            )
            if prompt_artifact_text:
                chunk.__dict__["prompt_artifact_text"] = prompt_artifact_text
            if asr_wav != completed_job.wav_path:
                chunk.__dict__["asr_wav"] = str(asr_wav)
            chunks.append(chunk)
            logged_chunks.append(chunk)
            previous_recorded_wav = completed_job.wav_path
            reference_memory.learn_from_text(text, completed_job.index)
            if len(chunks) > args.keep_chunks:
                chunks = chunks[-args.keep_chunks:]
            system_samples.append(system_sample())
            if len(system_samples) > args.keep_chunks:
                system_samples = system_samples[-args.keep_chunks:]

            if text:
                print(f"ASR ({elapsed:.1f}s): {text}", flush=True)
            else:
                print(f"ASR ({elapsed:.1f}s): <пусто>", flush=True)
            if dedup_overlap_words:
                print(
                    f"  ASR dedup: удалено слов={dedup_overlap_words}: {dedup_removed_prefix!r}",
                    flush=True,
                )
            if prompt_artifact_text:
                print(f"  ASR prompt-filter: отброшено {prompt_artifact_text!r}", flush=True)

            detections = detect_refs(
                nlp,
                chunks,
                args.context_chunks,
                normalize_asr=not args.no_asr_normalize,
            )
            new_count = 0
            ner_slide_sent = False
            ner_detection_found = False
            code_payload_found = False
            for detection in detections:
                key = entity_key(detection["text"])
                if key in seen:
                    continue
                seen.add(key)
                ner_detection_found = True
                new_count += 1
                detection = {"chunk": completed_job.index, "detected_at": datetime.now().isoformat(timespec="seconds"), **detection}
                all_detections.append(detection)
                suffix = " [ASR-норм.]" if detection.get("normalized") else ""
                print(f"  BIBLE_REF: {detection['text']!r}{suffix}", flush=True)
                slide_payload = resolve_detection_to_slide(detection)
                if slide_payload_is_showable(slide_payload):
                    code_payload_found = True
                suggestion = build_ner_incomplete_suggestion(
                    detection,
                    slide_payload,
                    source=str(run_dir / "last_run.json"),
                    chunk_index=completed_job.index,
                )
                if suggestion and append_ner_training_suggestion(
                    Path(args.ner_training_queue),
                    suggestion,
                ):
                    print(
                        f"  NER queue: ner_incomplete_span -> {args.ner_training_queue}",
                        flush=True,
                    )
                if send_slide_payload(slide_payload, "NER", completed_job.index, detection["text"]):
                    ner_slide_sent = True
                if args.show_context:
                    print(f"    ...{detection['context']}...", flush=True)
            if not ner_slide_sent:
                fallback_payloads = fallback_slide_payloads_from_chunks(
                    chunks,
                    args.context_chunks,
                    normalize_asr=not args.no_asr_normalize,
                    reference_memory=reference_memory,
                    current_chunk=completed_job.index,
                    chunk_seconds=args.chunk_seconds,
                    memory_seconds=args.reference_memory_seconds,
                    same_place_memory_seconds=args.same_place_memory_seconds,
                )
                for payload in fallback_payloads:
                    new_count += 1
                    send_slide_payload(payload, "fallback", completed_job.index)
                if should_run_context_quote_search(
                    ner_detection_found,
                    code_payload_found,
                    fallback_payloads,
                ):
                    quote_payload = context_quote_payload(
                        [chunk.text for chunk in chunks],
                        context_chunks=min(2, args.context_chunks),
                    )
                    if quote_payload:
                        new_count += 1
                        send_slide_payload(quote_payload, "quote-context", completed_job.index)
            if not new_count:
                print("  BIBLE_REF: не найдено", flush=True)
            print(flush=True)

            write_live_log(output_dir, run_dir, logged_chunks, all_detections, slide_events, system_samples, args)
    except KeyboardInterrupt:
        stopped_by_user = True
        print("\nОстановлено пользователем.", flush=True)
        stop_record_job(active_record_job)
        write_live_log(output_dir, run_dir, logged_chunks, all_detections, slide_events, system_samples, args)
    finally:
        try:
            close_transcriber_safely(transcriber)
        except KeyboardInterrupt:
            stopped_by_user = True

    print(f"Лог: {output_dir / 'last_run.json'}", flush=True)
    print(f"Архив запуска: {run_dir / 'last_run.json'}", flush=True)
    print(f"Текст: {output_dir / 'last_run.txt'}", flush=True)
    print(f"Найдено BIBLE_REF: {len(all_detections)}", flush=True)
    return 130 if stopped_by_user else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Listen to microphone chunks, transcribe with Whisper, detect Bible references with spaCy NER."
    )
    parser.add_argument("--version", action="version", version=f"LiVerse {__version__}")
    parser.add_argument("--chunk-seconds", type=int, default=12, help="Seconds per microphone chunk.")
    parser.add_argument(
        "--low-latency",
        action="store_true",
        help="Use shorter chunks for faster slide updates: 6s chunks and at least 4 context chunks.",
    )
    parser.add_argument("--max-chunks", type=int, default=0, help="Stop after N chunks. 0 means until Ctrl+C.")
    parser.add_argument("--keep-chunks", type=int, default=20, help="How many recent chunks to keep in live memory.")
    parser.add_argument("--context-chunks", type=int, default=3, help="Run spaCy on the last N ASR chunks together.")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument(
        "--record-method",
        choices=["arecord", "parec", "sounddevice"],
        default=DEFAULT_RECORD_METHOD,
        help="Microphone backend. Windows default: sounddevice; Linux default: arecord.",
    )
    parser.add_argument(
        "--input-device",
        help="Input device name/index for sounddevice, arecord -D device, or parec --device source.",
    )
    parser.add_argument(
        "--list-input-devices",
        action="store_true",
        help="List sounddevice microphone inputs and exit.",
    )
    parser.add_argument("--whisper-python", help="Python executable with faster-whisper installed.")
    parser.add_argument("--whisper-model", default="small", help="tiny, base, small, medium, large-v3.")
    parser.add_argument("--language", default="ru")
    parser.add_argument("--whisper-device", default="cpu", help="cpu, cuda, or auto.")
    parser.add_argument("--compute-type", default="int8")
    parser.add_argument("--beam-size", type=int, default=1)
    parser.add_argument("--no-vad", action="store_true", help="Disable Whisper VAD filter.")
    parser.add_argument(
        "--asr-overlap-seconds",
        type=float,
        default=2.0,
        help="Prepend this many seconds from the previous chunk before Whisper transcription. Use 0 to disable.",
    )
    parser.add_argument(
        "--reference-memory-seconds",
        type=float,
        default=60.0,
        help="Remember the last clear Bible book/chapter this long for split live references. Use 0 to disable.",
    )
    parser.add_argument(
        "--same-place-memory-seconds",
        type=float,
        default=DEFAULT_SAME_PLACE_MEMORY_SECONDS,
        help="Remember the last clear book/chapter this long when speech explicitly says 'там же'.",
    )
    parser.add_argument(
        "--whisper-initial-prompt",
        default=env_setting("WHISPER_INITIAL_PROMPT", DEFAULT_WHISPER_INITIAL_PROMPT),
        help="Text hint passed to Whisper before transcription.",
    )
    parser.add_argument(
        "--bible-whisper-prompt",
        action="store_true",
        help="Use a short Bible-book prompt for Whisper. Useful for A/B testing against --no-whisper-prompt.",
    )
    parser.add_argument("--no-whisper-prompt", action="store_true", help="Disable Whisper initial prompt.")
    parser.add_argument("--ner-model", default=str(DEFAULT_NER_MODEL), help="spaCy model path.")
    parser.add_argument(
        "--ner-training-queue",
        default=str(DEFAULT_NER_TRAINING_QUEUE),
        help="JSON queue for live ner_incomplete_span suggestions.",
    )
    parser.add_argument(
        "--slide-output",
        choices=["holyrics", "web", "both", "none"],
        default="holyrics",
        help="Where to send detected references. Default: holyrics.",
    )
    parser.add_argument("--slide-url", default=DEFAULT_SLIDE_URL, help="Legacy web slide server POST endpoint.")
    parser.add_argument("--no-slide-output", action="store_true", help="Compatibility alias for --slide-output none.")
    parser.add_argument("--start-slide-server", action="store_true", help="Start legacy local web slide server.")
    parser.add_argument("--slide-host", default="127.0.0.1")
    parser.add_argument("--slide-port", type=int, default=8765)
    parser.add_argument(
        "--approval-mode",
        choices=["off", "web"],
        default="off",
        help="Require phone-browser approval before sending a detected reference to Holyrics.",
    )
    parser.add_argument(
        "--approval-host",
        default="0.0.0.0",
        help="Network address for the phone approval server. Default accepts Wi-Fi connections.",
    )
    parser.add_argument("--approval-port", type=int, default=8765)
    parser.add_argument(
        "--approval-open-qr",
        action="store_true",
        help="Open a large QR PNG in eog (or the system image viewer).",
    )
    parser.add_argument(
        "--approval-open-browser",
        action="store_true",
        help="Open the same approval interface locally on this laptop.",
    )
    parser.add_argument(
        "--holyrics-url",
        default=default_holyrics_url(),
        help="Holyrics local API base URL. Default: HOLYRICS_URL, or HOLYRICS_HOST/HOLYRICS_API_PORT from .env, or auto.",
    )
    parser.add_argument(
        "--holyrics-token",
        default=env_setting("HOLYRICS_TOKEN"),
        help="Holyrics API token. Can also be set via HOLYRICS_TOKEN or .env.",
    )
    parser.add_argument(
        "--holyrics-action",
        default=env_setting("HOLYRICS_ACTION", DEFAULT_HOLYRICS_ACTION),
        help="Holyrics API action. Default: ShowQuickPresentation.",
    )
    parser.add_argument(
        "--holyrics-theme",
        default=env_setting("HOLYRICS_THEME"),
        help="Optional Holyrics theme name for quick presentations.",
    )
    parser.add_argument("--holyrics-timeout", type=float, default=1.5)
    parser.add_argument(
        "--test-holyrics",
        action="store_true",
        help="Send one test quick presentation to Holyrics and exit.",
    )
    parser.add_argument(
        "--no-asr-normalize",
        action="store_true",
        help="Disable small ASR typo normalization before spaCy NER.",
    )
    parser.add_argument("--show-context", action="store_true", help="Print surrounding ASR context for each detection.")
    return parser


def main() -> int:
    try:
        if "--worker-server" in sys.argv:
            return transcribe_wav_worker_server_mode()
        if "--record-worker" in sys.argv:
            return sounddevice_record_worker_mode()
        args = build_parser().parse_args()
        if args.list_input_devices:
            return list_sounddevice_inputs()
        if args.test_holyrics:
            return run_holyrics_test(args)
        return run_live(args)
    except KeyboardInterrupt:
        print("\nОстановлено пользователем.", flush=True)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
