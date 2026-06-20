#!/usr/bin/env python3
"""Review generated NER suggestions and accept them into manual training data."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from annotate_training_unified import load_utterances, normalize_source_path, play_audio, prompt_input


CORE_ROOT = Path(__file__).resolve().parents[1]
EVAL_DATA_DIR = CORE_ROOT / "data" / "eval"

DEFAULT_SUGGESTIONS = EVAL_DATA_DIR / "spacy_train_suggestions.json"
DEFAULT_MANUAL = EVAL_DATA_DIR / "spacy_train_manual.json"
DEFAULT_STATE = EVAL_DATA_DIR / ".review_ner_suggestions_state.json"
DEFAULT_LIVE_LOG_DIR = Path(".cache") / "live_scripture_presenter"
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
    path.parent.mkdir(parents=True, exist_ok=True)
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


def live_log_runs(log_dir: Path) -> list[dict]:
    runs = []
    for path in sorted((log_dir / "runs").glob("*/last_run.json")):
        match = re.fullmatch(r"(\d{8})_(\d{6})", path.parent.name)
        if not match:
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        chunks = payload.get("chunks")
        if not isinstance(chunks, list):
            continue
        started = datetime.strptime("".join(match.groups()), "%Y%m%d%H%M%S")
        runs.append(
            {
                "path": path.resolve(),
                "payload": payload,
                "date": started.strftime("%Y-%m-%d"),
                "time": started.strftime("%H:%M:%S"),
                "chunks": chunks,
            }
        )
    return runs


def choose_value(prompt: str, values: list[str], requested: str | None = None) -> str | None:
    if not values:
        return None
    if requested:
        normalized_requested = requested.replace(".", "-").replace("/", "-")
        matches = [
            value
            for value in values
            if value == normalized_requested or value.replace("-", "") == normalized_requested.replace("-", "")
        ]
        return matches[0] if len(matches) == 1 else None

    for index, value in enumerate(values, start=1):
        print(f"{index}. {value}")
    raw = input(f"{prompt} [Enter={values[-1]}]: ").strip()
    if not raw:
        return values[-1]
    if raw.isdigit() and 1 <= int(raw) <= len(values):
        return values[int(raw) - 1]
    normalized_raw = raw.replace(".", "-").replace("/", "-")
    matches = [
        value
        for value in values
        if value == normalized_raw or value.replace("-", "").startswith(normalized_raw.replace("-", ""))
    ]
    if len(matches) == 1:
        return matches[0]
    print("Не найдено однозначного варианта.")
    return None


def parse_chunk_selection(raw: str, available: set[int], default_chunk: int) -> list[int]:
    value = raw.strip()
    if not value:
        return [default_chunk]
    selected: set[int] = set()
    for part in re.split(r"[,\s]+", value):
        if not part:
            continue
        if "-" in part:
            start_raw, end_raw = part.split("-", 1)
            if not start_raw.isdigit() or not end_raw.isdigit():
                return []
            start, end = int(start_raw), int(end_raw)
            selected.update(range(min(start, end), max(start, end) + 1))
        elif part.isdigit():
            selected.add(int(part))
        else:
            return []
    return sorted(selected) if selected and selected <= available else []


def find_span(text: str, selected: str) -> tuple[int, int] | None:
    start = text.find(selected)
    if start >= 0:
        return start, start + len(selected)
    start = text.casefold().find(selected.casefold())
    if start >= 0:
        return start, start + len(selected)
    return None


def build_live_log_suggestion(
    run: dict,
    selected_chunk_indexes: list[int],
    span_text: str,
    ref: str,
) -> dict | None:
    selected_chunks = [
        chunk
        for chunk in run["chunks"]
        if isinstance(chunk, dict) and chunk.get("index") in selected_chunk_indexes and str(chunk.get("text") or "").strip()
    ]
    if not selected_chunks:
        return None
    text = "\n".join(str(chunk["text"]).strip() for chunk in selected_chunks)
    span = find_span(text, span_text.strip())
    if span is None:
        return None
    start, end = span
    return {
        "text": text,
        "entities": [[start, end, "BIBLE_REF"]],
        "ref": ref,
        "span_refs": [
            {
                "start": start,
                "end": end,
                "label": "BIBLE_REF",
                "ref": ref,
                "text": text[start:end],
            }
        ],
        "source": str(run["path"]),
        "line": selected_chunk_indexes[0],
        "live_chunks": selected_chunk_indexes,
        "live_started_at": selected_chunks[0].get("started_at"),
        "live_wav": selected_chunks[0].get("wav"),
        "reason": "live_log_manual_import",
        "tags": ["live", "manual_import"],
        "suggested_by": "review_ner_suggestions.py",
    }


def import_live_log(args: argparse.Namespace) -> int:
    runs = live_log_runs(Path(args.live_log_dir))
    if not runs:
        print(f"Live-логи не найдены: {args.live_log_dir}")
        return 1

    dates = sorted({run["date"] for run in runs})
    selected_date = choose_value("Дата запуска", dates, args.live_date)
    if not selected_date:
        return 1
    date_runs = [run for run in runs if run["date"] == selected_date]

    print(f"\nЗапуски за {selected_date}:")
    time_labels = [
        f"{run['time']} ({len(run['chunks'])} чанков)"
        for run in date_runs
    ]
    requested_time = args.live_time
    selected_label = choose_value("Время запуска", time_labels, requested_time)
    if not selected_label:
        if requested_time:
            matching_runs = [run for run in date_runs if run["time"].startswith(requested_time)]
            if len(matching_runs) != 1:
                print("Не найдено однозначного запуска для указанного времени.")
                return 1
            run = matching_runs[0]
        else:
            return 1
    else:
        run = date_runs[time_labels.index(selected_label)]

    chunks = [
        chunk for chunk in run["chunks"]
        if isinstance(chunk, dict) and isinstance(chunk.get("index"), int)
    ]
    if not chunks:
        print("В выбранном логе нет чанков.")
        return 1

    print(f"\nЛог: {run['path']}")
    for chunk in chunks:
        text = re.sub(r"\s+", " ", str(chunk.get("text") or "")).strip() or "<пусто>"
        print(f"[{chunk['index']:>3}] {text}")

    available = {chunk["index"] for chunk in chunks}
    if args.live_chunk is not None:
        selected_chunk = args.live_chunk
    else:
        raw_chunk = input("\nНомер основного чанка: ").strip()
        if not raw_chunk.isdigit():
            print("Нужен номер чанка.")
            return 1
        selected_chunk = int(raw_chunk)
    if selected_chunk not in available:
        print(f"Чанк {selected_chunk} отсутствует в этом логе.")
        return 1

    nearby = [chunk for chunk in chunks if abs(chunk["index"] - selected_chunk) <= 2]
    print("\nСоседние чанки:")
    for chunk in nearby:
        marker = ">" if chunk["index"] == selected_chunk else " "
        print(f"{marker} [{chunk['index']}] {str(chunk.get('text') or '').strip() or '<пусто>'}")

    raw_selection = input(
        f"Какие чанки объединить, например {selected_chunk - 1}-{selected_chunk} "
        f"[Enter={selected_chunk}]: "
    )
    selected_indexes = parse_chunk_selection(raw_selection, available, selected_chunk)
    if not selected_indexes:
        print("Некорректный набор чанков.")
        return 1
    selected_texts = [
        str(chunk.get("text") or "").strip()
        for chunk in chunks
        if chunk["index"] in selected_indexes and str(chunk.get("text") or "").strip()
    ]
    combined_text = "\n".join(selected_texts)
    if not combined_text:
        print("В выбранных чанках нет текста.")
        return 1

    print("\nТекст для разметки:")
    print(combined_text)
    span_text = input("\nТочный фрагмент BIBLE_REF [Enter=весь текст]: ").strip() or combined_text
    if find_span(combined_text, span_text) is None:
        print("Указанный фрагмент не найден в выбранном тексте.")
        return 1

    print("Подсказка: начните вводить название книги и нажмите Tab для автодополнения.")
    ref_raw = prompt_input(
        "Правильная ссылка, например Иоанн 3:16: ",
        use_completer=True,
    )
    try:
        from bible_parser_core.parser import parse_live_reference

        parsed_ref = parse_live_reference(ref_raw)
    except Exception:
        parsed_ref = None
    if parsed_ref is None:
        print("Ссылка не распознана. Используйте вид «Книга 3:16» или «Книга 3:16-18».")
        return 1

    item = build_live_log_suggestion(run, selected_indexes, span_text, parsed_ref.ref)
    if item is None:
        print("Не удалось сформировать обучающий пример.")
        return 1
    print_suggestion(item, 0, 1)
    confirm = input("Добавить в локальный обучающий набор? Ввод=да / н=нет: ").strip().lower()
    if confirm in {"н", "нет", "n", "no"}:
        print("Импорт отменён.")
        return 0

    manual_path = Path(args.manual)
    manual = load_json_list(manual_path)
    manual, replaced = replace_manual_item(manual, item)
    save_json_list(manual_path, manual)
    print(f"Добавлено: {manual_path}" + (" (предыдущая запись заменена)" if replaced else ""))
    return 0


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
    parser.add_argument("--import-live-log", action="store_true", help="Interactively import selected live-log chunks.")
    parser.add_argument("--live-log-dir", default=str(DEFAULT_LIVE_LOG_DIR))
    parser.add_argument("--live-date", help="Live run date: YYYY-MM-DD or YYYYMMDD.")
    parser.add_argument("--live-time", help="Live run start time: HH:MM[:SS].")
    parser.add_argument("--live-chunk", type=int, help="Primary chunk number.")
    args = parser.parse_args()
    if args.import_live_log:
        return import_live_log(args)
    review(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
