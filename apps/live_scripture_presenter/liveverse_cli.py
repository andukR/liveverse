#!/usr/bin/env python3
"""Small operator launcher for Liverse live mode."""

from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from live_scripture_presenter import __version__


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_NER_MODEL = "artifacts/models/bible_ner_model_clean_v1/model-best"


@dataclass(frozen=True)
class SpeechProfile:
    label: str
    chunk_seconds: int
    overlap_seconds: float
    context_chunks: int


PROFILES = {
    "slow": SpeechProfile("медленный темп", chunk_seconds=8, overlap_seconds=4.0, context_chunks=4),
    "fast": SpeechProfile("быстрый темп", chunk_seconds=6, overlap_seconds=3.0, context_chunks=4),
}

OUTPUT_LABELS = {
    "web": "web-экран Liverse",
    "holyrics": "Holyrics",
    "both": "web-экран Liverse + Holyrics",
    "none": "без вывода слайда",
}


def ask_choice(title: str, choices: list[tuple[str, str]], default: str) -> str:
    print(title)
    for index, (value, label) in enumerate(choices, start=1):
        suffix = " [по умолчанию]" if value == default else ""
        print(f"{index}. {label}{suffix}")
    while True:
        answer = input("> ").strip()
        if not answer:
            return default
        if answer.isdigit():
            index = int(answer)
            if 1 <= index <= len(choices):
                return choices[index - 1][0]
        values = {value for value, _label in choices}
        if answer in values:
            return answer
        print("Введите номер пункта или нажмите Enter для выбора по умолчанию.")


def interactive_config(args: argparse.Namespace) -> tuple[str, str]:
    print("Liverse")
    print()
    profile = args.profile or ask_choice(
        "Темп речи:",
        [("slow", PROFILES["slow"].label), ("fast", PROFILES["fast"].label)],
        default="slow",
    )
    print()
    output = args.output or ask_choice(
        "Вывод слайда:",
        [(value, OUTPUT_LABELS[value]) for value in ("web", "holyrics", "both", "none")],
        default="web",
    )
    print()
    return profile, output


def build_live_command(args: argparse.Namespace, profile_name: str, output: str) -> list[str]:
    profile = PROFILES[profile_name]
    command = [
        sys.executable,
        "-m",
        "live_scripture_presenter.live_runner",
        "--chunk-seconds",
        str(profile.chunk_seconds),
        "--asr-overlap-seconds",
        f"{profile.overlap_seconds:g}",
        "--context-chunks",
        str(profile.context_chunks),
        "--show-context",
        "--bible-whisper-prompt",
        "--ner-model",
        args.ner_model,
        "--slide-output",
        output,
    ]
    if output in {"web", "both"}:
        command.append("--start-slide-server")
    if args.extra:
        command.extend(args.extra)
    return command


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Liverse operator launcher.")
    parser.add_argument("--version", action="version", version=f"LiveVerse {__version__}")
    parser.add_argument("--profile", choices=sorted(PROFILES), help="fast or slow. If omitted, menu is shown.")
    parser.add_argument("--output", choices=sorted(OUTPUT_LABELS), help="Slide output. If omitted, menu is shown.")
    parser.add_argument("--ner-model", default=DEFAULT_NER_MODEL)
    parser.add_argument(
        "extra",
        nargs=argparse.REMAINDER,
        help="Extra arguments passed to live_runner.py after '--'.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    extra = list(args.extra or [])
    if extra and extra[0] == "--":
        args.extra = extra[1:]
    else:
        args.extra = extra

    try:
        profile_name, output = interactive_config(args)
    except KeyboardInterrupt:
        print("\nостановлено пользователем")
        return 130

    profile = PROFILES[profile_name]
    print(f"Профиль: {profile.label}")
    print(
        f"Параметры: chunk={profile.chunk_seconds} сек, "
        f"overlap={profile.overlap_seconds:g} сек, context={profile.context_chunks}"
    )
    print(f"Вывод: {OUTPUT_LABELS[output]}")
    if output in {"web", "both"}:
        print("Web-экран: http://127.0.0.1:8765")
    print("Ctrl+C остановит live-режим.")
    print()

    command = build_live_command(args, profile_name, output)
    try:
        return subprocess.run(command, cwd=PROJECT_ROOT, check=False).returncode
    except KeyboardInterrupt:
        print("\nостановлено пользователем")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
