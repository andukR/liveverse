#!/usr/bin/env python3
"""Record a short microphone sample and transcribe it with faster-whisper."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

from faster_whisper import WhisperModel


DEFAULT_OUTPUT_DIR = Path(".cache") / "asr_mic_tests"


def run_command(command: list[str]) -> None:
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
    run_command(command)


def record_with_parec(output_wav: Path, seconds: int, device: str | None) -> None:
    if not shutil.which("parec"):
        raise SystemExit("Не найден parec. Установите pulseaudio-utils или используйте --record-method arecord.")
    if not shutil.which("ffmpeg"):
        raise SystemExit("Для --record-method parec нужен ffmpeg.")

    raw_path = output_wav.with_suffix(".raw")
    parec_command = [
        "parec",
        "--format=s16le",
        "--rate=16000",
        "--channels=1",
    ]
    if device:
        parec_command.extend(["--device", device])

    print(">", " ".join(parec_command), f"| ffmpeg ... {output_wav}", flush=True)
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
        ]
    )
    raw_path.unlink(missing_ok=True)


def transcribe(args: argparse.Namespace, wav_path: Path) -> tuple[list[dict], dict]:
    print(
        f"Загрузка Whisper model={args.model} device={args.device} compute_type={args.compute_type}",
        flush=True,
    )
    model = WhisperModel(args.model, device=args.device, compute_type=args.compute_type)
    segments_iter, info = model.transcribe(
        str(wav_path),
        language=args.language,
        beam_size=args.beam_size,
        vad_filter=not args.no_vad,
        condition_on_previous_text=False,
    )

    segments = []
    for segment in segments_iter:
        text = segment.text.strip()
        if not text:
            continue
        item = {
            "start": round(segment.start, 3),
            "end": round(segment.end, 3),
            "text": text,
        }
        segments.append(item)
        print(f"[{item['start']:>7.3f} -> {item['end']:>7.3f}] {text}", flush=True)

    info_payload = {
        "language": getattr(info, "language", None),
        "language_probability": getattr(info, "language_probability", None),
        "duration": getattr(info, "duration", None),
    }
    return segments, info_payload


def write_outputs(
    output_dir: Path,
    stem: str,
    wav_path: Path,
    segments: list[dict],
    info: dict,
    args: argparse.Namespace,
) -> None:
    txt_path = output_dir / f"{stem}.txt"
    json_path = output_dir / f"{stem}.json"

    txt_path.write_text("\n".join(segment["text"] for segment in segments) + "\n", encoding="utf-8")
    json_path.write_text(
        json.dumps(
            {
                "wav": str(wav_path),
                "model": args.model,
                "language": args.language,
                "record_method": args.record_method,
                "device": args.input_device,
                "seconds": args.seconds,
                "info": info,
                "segments": segments,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\nСохранено:", flush=True)
    print(f"WAV:  {wav_path}", flush=True)
    print(f"TXT:  {txt_path}", flush=True)
    print(f"JSON: {json_path}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Record microphone audio and transcribe it with faster-whisper."
    )
    parser.add_argument("--seconds", type=int, default=30, help="Recording duration.")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--record-method", choices=["arecord", "parec"], default="arecord")
    parser.add_argument("--input-device", help="arecord -D device or parec --device source.")
    parser.add_argument("--model", default="small", help="tiny, base, small, medium, large-v3.")
    parser.add_argument("--language", default="ru")
    parser.add_argument("--device", default="cpu", choices=["cpu", "auto"])
    parser.add_argument("--compute-type", default="int8")
    parser.add_argument("--beam-size", type=int, default=1)
    parser.add_argument("--no-vad", action="store_true", help="Disable voice activity detection.")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = datetime.now().strftime("mic_%Y%m%d_%H%M%S")
    wav_path = output_dir / f"{stem}.wav"

    print(f"Запись {args.seconds} сек. Поднесите телефон к микрофону и включите фрагмент проповеди.", flush=True)
    if args.record_method == "arecord":
        record_with_arecord(wav_path, args.seconds, args.input_device)
    else:
        record_with_parec(wav_path, args.seconds, args.input_device)

    print("\nРаспознавание...", flush=True)
    segments, info = transcribe(args, wav_path)
    write_outputs(output_dir, stem, wav_path, segments, info, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
