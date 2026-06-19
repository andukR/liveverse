#!/usr/bin/env python3
"""Review generated NER suggestions and accept them into manual training data."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

from annotate_training_unified import load_utterances, normalize_source_path, play_audio


CORE_ROOT = Path(__file__).resolve().parents[1]
EVAL_DATA_DIR = CORE_ROOT / "data" / "eval"

DEFAULT_SUGGESTIONS = EVAL_DATA_DIR / "spacy_train_suggestions.json"
DEFAULT_MANUAL = EVAL_DATA_DIR / "spacy_train_manual.json"
DEFAULT_STATE = EVAL_DATA_DIR / ".review_ner_suggestions_state.json"
REVIEW_KEYS = {"confidence", "needs_review", "reason", "suggested_by"}
ANSI_HIGHLIGHT = "\033[30;43;1m"
ANSI_RESET = "\033[0m"


def load_json_list(path: Path) -> list[dict]:
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise RuntimeError(f"Ожидался JSON-list: {path}")
    return data


def save_json_list(path: Path, data: list[dict]) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_path.replace(path)


def suggestion_key(item: dict) -> tuple[str, int | None]:
    return normalize_source_path(item.get("source")), item.get("line")


def save_review_state(path: Path, item: dict) -> None:
    source, line = suggestion_key(item)
    payload = {
        "source": source,
        "line": line,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_review_state(path: Path) -> tuple[str, int | None] | None:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    source = payload.get("source")
    if not source:
        return None
    return source, payload.get("line")


def find_position_by_key(indexes: list[int], suggestions: list[dict], key: tuple[str, int | None]) -> int:
    for position, index in enumerate(indexes):
        if index < len(suggestions) and suggestion_key(suggestions[index]) == key:
            return position
    return 0


def strip_review_fields(item: dict) -> dict:
    return {key: value for key, value in item.items() if key not in REVIEW_KEYS}


def replace_manual_item(manual: list[dict], accepted: dict) -> tuple[list[dict], bool]:
    source, line = suggestion_key(accepted)
    replaced = False
    kept = []
    for item in manual:
        if suggestion_key(item) == (source, line):
            replaced = True
            continue
        kept.append(item)
    kept.append(strip_review_fields(accepted))
    return kept, replaced


def manual_has_item(manual: list[dict], item: dict) -> bool:
    key = suggestion_key(item)
    return any(suggestion_key(manual_item) == key for manual_item in manual)


def format_span(item: dict) -> str:
    lines = []
    for span in item.get("span_refs", []):
        lines.append(f"- {span.get('text')} -> {span.get('ref')}")
    if lines:
        return "\n".join(lines)
    return "\n".join(f"- {item['text'][start:end]} -> {item.get('ref')}" for start, end, _ in item.get("entities", []))


def highlighted_text(item: dict) -> str:
    text = item.get("text", "")
    spans = []
    for start, end, _label in item.get("entities", []):
        if isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= len(text):
            spans.append((start, end))
    if not spans:
        return text

    spans = sorted(spans, key=lambda span: (span[0], -(span[1] - span[0])))
    merged = []
    for start, end in spans:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))

    parts = []
    cursor = 0
    for start, end in merged:
        parts.append(text[cursor:start])
        parts.append(f"{ANSI_HIGHLIGHT}{text[start:end]}{ANSI_RESET}")
        cursor = end
    parts.append(text[cursor:])
    return "".join(parts)


def normalized_text(value: str) -> str:
    value = value.casefold().replace("ё", "е")
    value = re.sub(r"[^0-9a-zа-я]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def infer_start_from_current_transcript(item: dict) -> float | None:
    source = item.get("source")
    if not source:
        return None
    path = Path(source)
    if not path.exists():
        return None
    utterances = load_utterances(path, prefer_srt=True)
    if not utterances:
        return None

    span_texts = [span.get("text", "") for span in item.get("span_refs", []) if span.get("text")]
    span_texts.extend(item.get("text", "")[start:end] for start, end, _ in item.get("entities", []))
    needles = [normalized_text(text) for text in span_texts if normalized_text(text)]
    target_line = item.get("line")
    matches = []
    for utterance in utterances:
        haystack = normalized_text(utterance.text)
        if utterance.start is not None and any(needle in haystack for needle in needles):
            matches.append(utterance)
    if matches:
        if isinstance(target_line, int):
            return min(matches, key=lambda utterance: abs(utterance.source_line - target_line)).start
        return matches[0].start

    item_text = normalized_text(item.get("text", ""))
    if not item_text:
        return None
    words = item_text.split()
    probes = [" ".join(words[i : i + 6]) for i in range(0, max(1, len(words) - 5), 4)]
    matches = []
    for utterance in utterances:
        haystack = normalized_text(utterance.text)
        if utterance.start is not None and any(probe and probe in haystack for probe in probes):
            matches.append(utterance)
    if matches:
        if isinstance(target_line, int):
            return min(matches, key=lambda utterance: abs(utterance.source_line - target_line)).start
        return matches[0].start
    return None


def ensure_start(item: dict) -> bool:
    if item.get("start") is not None:
        return False
    start = infer_start_from_current_transcript(item)
    if start is None:
        return False
    item["start"] = start
    return True


def print_suggestion(item: dict, position: int, total: int) -> None:
    print("\n" + "=" * 80)
    print(f"предложение: {position + 1}/{total}")
    print(f"source: {item.get('source')} line={item.get('line')} start={item.get('start', 'no-ts')}")
    print(
        f"ref={item.get('ref')} confidence={item.get('confidence')} "
        f"needs_review={item.get('needs_review')} reason={item.get('reason')}"
    )
    print("\nУчастки:")
    print(format_span(item))
    print("\nТекст:")
    print(highlighted_text(item))
    print(
        "\nКоманды: Ввод/п принять | н пропустить | уд удалить предложение | "
        "зв/зв+ звук | р открыть в ручном аннотаторе | вых выход"
    )


def open_manual_annotator(item: dict, manual_path: Path, suggestions_path: Path) -> None:
    source = normalize_source_path(item.get("source"))
    line = item.get("line")
    if not source or line is None:
        print("Не хватает source/line для ручного аннотатора.")
        return
    command = [
        sys.executable,
        "annotate_training_unified.py",
        f"--redo={source}",
        f"--start-after-line={max(0, int(line) - 1)}",
        f"--output={manual_path}",
    ]
    print("Запуск:", " ".join(command))
    subprocess.run(command, check=False)
    # Manual annotation may have accepted/fixed the same line. Keep the
    # suggestion for now; the user can delete it after returning.
    print(f"Вернулись к просмотру {suggestions_path}.")


def review(args: argparse.Namespace) -> None:
    suggestions_path = Path(args.suggestions)
    manual_path = Path(args.manual)
    suggestions = load_json_list(suggestions_path)
    manual = load_json_list(manual_path)
    accepted = 0
    skipped = 0
    deleted = 0

    if args.only_review:
        indexes = [i for i, item in enumerate(suggestions) if item.get("needs_review")]
    else:
        indexes = list(range(len(suggestions)))

    state_path = Path(args.state)
    position = 0
    state = load_review_state(state_path)
    if state and not args.no_resume:
        position = find_position_by_key(indexes, suggestions, state)
    while position < len(indexes):
        if args.limit and accepted + skipped + deleted >= args.limit:
            break
        index = indexes[position]
        if index >= len(suggestions):
            position += 1
            continue
        item = suggestions[index]
        save_review_state(state_path, item)
        if ensure_start(item):
            save_json_list(suggestions_path, suggestions)
        print_suggestion(item, position, len(indexes))
        command = input("> ").strip().lower()

        if command in {"", "п", "принять", "accept", "a"}:
            manual, replaced = replace_manual_item(manual, item)
            if not args.keep_accepted:
                suggestions.pop(index)
                indexes = [old - 1 if old > index else old for old in indexes if old != index]
            else:
                position += 1
            save_json_list(manual_path, manual)
            save_json_list(suggestions_path, suggestions)
            accepted += 1
            print("принято" + (" с заменой старой записи" if replaced else ""))
            continue

        if command in {"н", "нет", "skip", "s"}:
            skipped += 1
            position += 1
            continue

        if command in {"уд", "delete", "d"}:
            suggestions.pop(index)
            indexes = [old - 1 if old > index else old for old in indexes if old != index]
            save_json_list(suggestions_path, suggestions)
            deleted += 1
            print("предложение удалено")
            continue

        if command in {"зв", "p"}:
            play_audio(item.get("video_id"), item.get("start"), args.play_duration, args.play_preroll)
            input("Ввод - продолжить: ")
            continue

        if command in {"зв+", "p+", "звд"}:
            play_audio(item.get("video_id"), item.get("start"), args.play_duration_long, args.play_preroll)
            input("Ввод - продолжить: ")
            continue

        if command.startswith("зв ") or command.startswith("p "):
            duration_raw = command.split(maxsplit=1)[1].strip()
            if duration_raw.isdigit():
                play_audio(item.get("video_id"), item.get("start"), int(duration_raw), args.play_preroll)
            else:
                print(f"Неверная длительность: {duration_raw}")
            input("Ввод - продолжить: ")
            continue

        if command in {"р", "руч", "manual", "m"}:
            open_manual_annotator(item, manual_path, suggestions_path)
            manual = load_json_list(manual_path)
            if manual_has_item(manual, item):
                answer = input("Эта строка уже есть в ручной разметке. Удалить автопредложение? Ввод да / н нет: ").strip().lower()
                if answer not in {"н", "нет", "n", "no"}:
                    suggestions.pop(index)
                    indexes = [old - 1 if old > index else old for old in indexes if old != index]
                    save_json_list(suggestions_path, suggestions)
                    deleted += 1
                    print("предложение удалено")
            continue

        if command in {"вых", "выход", "q", "quit"}:
            break

        print("Неизвестная команда.")

    print(f"Готово. принято={accepted} пропущено={skipped} удалено={deleted}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Review NER annotation suggestions.")
    parser.add_argument("--suggestions", default=str(DEFAULT_SUGGESTIONS))
    parser.add_argument("--manual", default=str(DEFAULT_MANUAL))
    parser.add_argument("--state", default=str(DEFAULT_STATE))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--only-review", action="store_true", help="Show only suggestions with needs_review=true.")
    parser.add_argument("--no-resume", action="store_true", help="Start from the first suggestion instead of saved review position.")
    parser.add_argument("--keep-accepted", action="store_true", help="Do not remove accepted suggestions.")
    parser.add_argument("--play-duration", type=int, default=25)
    parser.add_argument("--play-duration-long", type=int, default=90)
    parser.add_argument("--play-preroll", type=float, default=0.0, help="Seconds to start audio before the timestamp.")
    args = parser.parse_args()
    review(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
