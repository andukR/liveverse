#!/usr/bin/env python3
"""Interactive editor for the local RST Bible JSON."""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from bible_parser_core.book_aliases import book_lookup
from bible_parser_core.verse_text_search import CANONICAL_BOOK_NAMES_BY_ID
from build_rst_from_bibleonline import (
    DEFAULT_OVERRIDES,
    DEFAULT_SOURCE,
    build,
    load_overrides,
)


DEFAULT_BIBLE = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "bible_parser_core"
    / "data"
    / "rst.json"
)


@dataclass(frozen=True)
class EditableReference:
    book_id: int
    book_name: str
    chapter: int
    start_verse: int
    end_verse: int

    @property
    def ref(self) -> str:
        if self.start_verse == self.end_verse:
            return f"{self.book_name} {self.chapter}:{self.start_verse}"
        return f"{self.book_name} {self.chapter}:{self.start_verse}-{self.end_verse}"


def normalize_text(text: str) -> str:
    text = text.lower().replace("ё", "е")
    text = text.replace(":", " : ")
    text = text.replace("-", " - ")
    text = re.sub(r"[.,;!?()\[\]{}\"'`]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def book_lookup_by_name() -> dict[str, str]:
    lookup: dict[str, str] = {}
    for canonical in CANONICAL_BOOK_NAMES_BY_ID.values():
        lookup[normalize_text(canonical)] = canonical
    for alias, canonical in book_lookup.items():
        lookup[normalize_text(alias)] = canonical
    return lookup


def parse_reference(value: str) -> EditableReference:
    normalized = normalize_text(value)
    match = re.search(r"(.+?)\s+(\d+)\s*:?\s*(\d+)(?:\s*-\s*(\d+))?\s*$", normalized)
    if not match:
        raise ValueError("Введите ссылку в виде: 3 Иоанна 1:10-11")

    raw_book, raw_chapter, raw_start, raw_end = match.groups()
    lookup = book_lookup_by_name()
    canonical_book = lookup.get(raw_book)
    if canonical_book is None:
        raise ValueError(f"Неизвестная книга: {raw_book!r}")

    book_id_by_name = {name: book_id for book_id, name in CANONICAL_BOOK_NAMES_BY_ID.items()}
    book_id = book_id_by_name[canonical_book]
    chapter = int(raw_chapter)
    start_verse = int(raw_start)
    end_verse = int(raw_end) if raw_end else start_verse
    if end_verse < start_verse:
        raise ValueError("Конец диапазона не может быть меньше начала.")
    return EditableReference(
        book_id=book_id,
        book_name=canonical_book,
        chapter=chapter,
        start_verse=start_verse,
        end_verse=end_verse,
    )


def load_bible(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=4) + "\n", encoding="utf-8")


def find_book(data: dict[str, Any], book_id: int) -> dict[str, Any]:
    for book in data.get("Books", []):
        if book.get("BookId") == book_id:
            return book
    raise ValueError(f"В rst.json не найдена книга с BookId={book_id}.")


def find_chapter(book: dict[str, Any], chapter_id: int) -> dict[str, Any]:
    for chapter in book.get("Chapters", []):
        if chapter.get("ChapterId") == chapter_id:
            return chapter
    raise ValueError(f"В книге не найдена глава {chapter_id}.")


def verses_by_id(chapter: dict[str, Any]) -> dict[int, dict[str, Any]]:
    result: dict[int, dict[str, Any]] = {}
    for verse in chapter.get("Verses", []):
        verse_id = verse.get("VerseId")
        if isinstance(verse_id, int):
            result[verse_id] = verse
    return result


def ensure_verse(chapter: dict[str, Any], verses: dict[int, dict[str, Any]], verse_id: int, text: str) -> None:
    verse = verses.get(verse_id)
    if verse is not None:
        verse["Text"] = text
        return

    new_verse = {"VerseId": verse_id, "Text": text}
    chapter.setdefault("Verses", []).append(new_verse)
    chapter["Verses"].sort(key=lambda item: int(item.get("VerseId", 0)))
    verses[verse_id] = new_verse


def verse_text(data: dict[str, Any], book_id: int, chapter_id: int, verse_id: int) -> str | None:
    book = find_book(data, book_id)
    chapter = find_chapter(book, chapter_id)
    verse = verses_by_id(chapter).get(verse_id)
    return str(verse.get("Text", "")) if verse is not None else None


def prompt_required(label: str) -> str:
    while True:
        value = input(label).strip()
        if value:
            return value
        print("Это поле обязательно для документирования правки.")


def updated_overrides(
    overrides_data: dict[str, Any],
    reference: EditableReference,
    before: dict[int, str | None],
    after: dict[int, str | None],
    source_data: dict[str, Any],
    reason: str,
    evidence: str,
) -> dict[str, Any]:
    entries = list(overrides_data.get("overrides", []))
    by_key = {
        (int(entry["book_id"]), int(entry["chapter"]), int(entry["verse"])): entry
        for entry in entries
    }
    today = date.today().isoformat()
    for verse_id in range(reference.start_verse, reference.end_verse + 1):
        if before[verse_id] == after[verse_id]:
            continue
        key = (reference.book_id, reference.chapter, verse_id)
        existing = by_key.get(key)
        entry = {
            "book_id": reference.book_id,
            "book_name": reference.book_name,
            "chapter": reference.chapter,
            "verse": verse_id,
            "source_text": (
                existing.get("source_text")
                if existing is not None
                else verse_text(source_data, reference.book_id, reference.chapter, verse_id)
            ),
            "text": after[verse_id],
            "reason": reason,
            "evidence": evidence,
            "updated": today,
        }
        if existing is None:
            entries.append(entry)
        else:
            entries[entries.index(existing)] = entry
        by_key[key] = entry

    entries.sort(key=lambda item: (item["book_id"], item["chapter"], item["verse"]))
    return {
        "format_version": 1,
        "description": (
            "Documented editorial corrections applied after importing bibleonline/rst."
        ),
        "overrides": entries,
    }


def clear_screen() -> None:
    if sys.stdout.isatty():
        print("\033[2J\033[H", end="")


def editor_command(editor: str | None) -> list[str]:
    if editor:
        command = shlex.split(editor)
    else:
        configured = os.environ.get("VISUAL") or os.environ.get("EDITOR")
        command = shlex.split(configured) if configured else ["gedit"]

    executable = Path(command[0]).name
    if executable == "gedit" and "--wait" not in command:
        command.append("--wait")
    return command


def edit_text_in_external_editor(initial_text: str, editor: str | None) -> str:
    command = editor_command(editor)
    with tempfile.NamedTemporaryFile("w+", encoding="utf-8", suffix=".txt", delete=False) as handle:
        temp_path = Path(handle.name)
        handle.write(initial_text)
        handle.write("\n")

    try:
        completed = subprocess.run([*command, str(temp_path)], check=False)
        if completed.returncode != 0:
            raise ValueError(f"редактор завершился с кодом ошибки {completed.returncode}: {' '.join(command)}")
        return temp_path.read_text(encoding="utf-8").rstrip("\n")
    finally:
        try:
            temp_path.unlink()
        except FileNotFoundError:
            pass


def render_verse_lines(reference: EditableReference, verses: dict[int, dict[str, Any]]) -> str:
    lines: list[str] = []
    for verse_id in range(reference.start_verse, reference.end_verse + 1):
        verse = verses.get(verse_id)
        text = str(verse.get("Text", "")) if verse else ""
        lines.append(f"{verse_id}. {text}")
    return "\n".join(lines)


def parse_verse_lines(reference: EditableReference, edited: str) -> dict[int, str]:
    parsed: dict[int, str] = {}
    expected = set(range(reference.start_verse, reference.end_verse + 1))
    for line_number, raw_line in enumerate(edited.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        match = re.match(r"^(\d+)\.\s*(.*)$", line)
        if not match:
            raise ValueError(
                f"строка {line_number}: ожидается формат 'номер. текст', например '{reference.start_verse}. текст стиха'"
            )
        verse_id = int(match.group(1))
        if verse_id not in expected:
            raise ValueError(f"строка {line_number}: стих {verse_id} не входит в выбранный диапазон {reference.ref}")
        parsed[verse_id] = match.group(2).strip()
    return parsed


def prompt_inline(
    reference: EditableReference,
    chapter: dict[str, Any],
    verses: dict[int, dict[str, Any]],
) -> bool:
    clear_screen()
    print(f"Ссылка: {reference.ref}")
    print("Текущий текст:")
    for verse_id in range(reference.start_verse, reference.end_verse + 1):
        verse = verses.get(verse_id)
        marker = " (отсутствует)" if verse is None else ""
        print(f"{verse_id}. {verse.get('Text', '') if verse else ''}{marker}")

    print()
    print("Введите новый текст для каждого стиха.")
    print("Пустая строка оставляет стих без изменений. Команда 'в' выходит без сохранения.")

    updates: dict[int, str] = {}
    missing_verses: set[int] = set()
    verse_ids = list(range(reference.start_verse, reference.end_verse + 1))
    for index, verse_id in enumerate(verse_ids, start=1):
        verse = verses.get(verse_id)
        current = str(verse.get("Text", "")) if verse else ""
        if verse is None:
            missing_verses.add(verse_id)
        clear_screen()
        print(f"Ссылка: {reference.ref}")
        print(f"Редактирование стиха {index}/{len(verse_ids)}")
        print()
        if verse is None:
            print(f"Стих {reference.book_name} {reference.chapter}:{verse_id} отсутствует в rst.json.")
        else:
            print(f"Текущий текст {reference.book_name} {reference.chapter}:{verse_id}:")
            print(current)
        print()
        print("Введите новый текст. Пустая строка оставляет существующий стих без изменений. 'в' = выход без сохранения.")
        value = input(f"{reference.book_name} {reference.chapter}:{verse_id}> ").strip()
        if value.lower() in {"в", "q", "quit", "exit"}:
            print("выход без сохранения")
            return False
        if value and (value != current or verse_id in missing_verses):
            updates[verse_id] = value

    unresolved_missing = sorted(verse_id for verse_id in missing_verses if verse_id not in updates)
    if unresolved_missing:
        print(f"отмена: отсутствующие стихи не заполнены: {', '.join(map(str, unresolved_missing))}")
        return False

    if not updates:
        print("изменений нет")
        return False

    clear_screen()
    print("Будет записано:")
    for verse_id, text in updates.items():
        action = "создать" if verse_id in missing_verses else "обновить"
        print(f"{action} {reference.book_name} {reference.chapter}:{verse_id}: {text}")

    print()
    answer = input("Всё ли написано в соответствии с выбранным эталоном Библейского текста? да=сохранить / Enter=отмена: ")
    if answer.strip().lower() not in {"да", "д", "yes", "y"}:
        print("отмена, файл не изменён")
        return False

    for verse_id, text in updates.items():
        ensure_verse(chapter, verses, verse_id, text)
    return True


def prompt_external_editor(
    reference: EditableReference,
    chapter: dict[str, Any],
    verses: dict[int, dict[str, Any]],
    editor: str | None,
) -> bool:
    updates: dict[int, str] = {}
    verse_ids = list(range(reference.start_verse, reference.end_verse + 1))
    missing_verses = {verse_id for verse_id in verse_ids if verse_id not in verses}

    clear_screen()
    print(f"Ссылка: {reference.ref}")
    if missing_verses:
        print(f"Отсутствующие стихи: {', '.join(map(str, sorted(missing_verses)))}")
    print("Сейчас откроется внешний редактор.")
    print("Каждый стих записан отдельной строкой в формате: номер. текст")
    print("Чтобы создать отсутствующий стих, заполните текст после его номера.")
    print("Сохраните файл и закройте окно редактора.")
    edited = edit_text_in_external_editor(render_verse_lines(reference, verses), editor)
    parsed = parse_verse_lines(reference, edited)

    for verse_id in verse_ids:
        verse = verses.get(verse_id)
        current = str(verse.get("Text", "")) if verse else ""
        edited_text = parsed.get(verse_id, "")
        if edited_text and (edited_text != current or verse_id in missing_verses):
            updates[verse_id] = edited_text

    unresolved_missing = sorted(verse_id for verse_id in missing_verses if verse_id not in updates)
    if unresolved_missing:
        print(f"отмена: отсутствующие стихи не заполнены: {', '.join(map(str, unresolved_missing))}")
        return False

    if not updates:
        print("изменений нет")
        return False

    clear_screen()
    print("Будет записано:")
    for verse_id, text in updates.items():
        action = "создать" if verse_id in missing_verses else "обновить"
        print(f"{action} {reference.book_name} {reference.chapter}:{verse_id}: {text}")

    print()
    answer = input("Всё ли написано в соответствии с выбранным эталоном Библейского текста? да=сохранить / Enter=отмена: ")
    if answer.strip().lower() not in {"да", "д", "yes", "y"}:
        print("отмена, файл не изменён")
        return False

    for verse_id, text in updates.items():
        ensure_verse(chapter, verses, verse_id, text)
    return True


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Record a documented Bible text correction and rebuild rst.json."
    )
    parser.add_argument("reference", nargs="*", help="Например: 3 Иоанна 1:10-11")
    parser.add_argument("--bible", type=Path, default=DEFAULT_BIBLE, help="Итоговый rst.json.")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE, help="Локальный bibleonline/rst.")
    parser.add_argument(
        "--overrides",
        type=Path,
        default=DEFAULT_OVERRIDES,
        help="Журнал документированных ручных исправлений.",
    )
    parser.add_argument("--editor", help="External editor command. Default: $VISUAL, $EDITOR, or 'gedit --wait'.")
    parser.add_argument("--inline", action="store_true", help="Use old one-line terminal editing instead of external editor.")
    args = parser.parse_args()

    try:
        raw_reference = " ".join(args.reference).strip()
        if not raw_reference:
            clear_screen()
            raw_reference = input("Ссылка для редактирования: ").strip()
        reference = parse_reference(raw_reference)
        data = load_bible(args.bible)
        book = find_book(data, reference.book_id)
        chapter = find_chapter(book, reference.chapter)
        verses = verses_by_id(chapter)
        before = {
            verse_id: verse_text(data, reference.book_id, reference.chapter, verse_id)
            for verse_id in range(reference.start_verse, reference.end_verse + 1)
        }
        changed = (
            prompt_inline(reference, chapter, verses)
            if args.inline
            else prompt_external_editor(reference, chapter, verses, args.editor)
        )
        if changed:
            after = {
                verse_id: verse_text(data, reference.book_id, reference.chapter, verse_id)
                for verse_id in range(reference.start_verse, reference.end_verse + 1)
            }
            print()
            reason = prompt_required("Причина исправления: ")
            evidence = prompt_required(
                "Источник проверки (издание, ссылка или описание сверки): "
            )

            overrides_data = load_overrides(args.overrides)
            source_data, _source_report = build(
                args.source,
                overrides_data={"format_version": 1, "overrides": []},
            )
            new_overrides = updated_overrides(
                overrides_data,
                reference,
                before,
                after,
                source_data,
                reason,
                evidence,
            )
            rebuilt_data, report = build(args.source, overrides_data=new_overrides)
            write_json(args.overrides, new_overrides)
            write_json(args.bible, rebuilt_data)
            print(f"журнал исправлений: {args.overrides}")
            print(f"пересобрано: {args.bible} (правок применено: {report['overrides']})")
        return 0
    except FileNotFoundError as exc:
        print(f"ошибка: редактор не найден: {exc.filename}")
        print("Можно указать редактор явно, например: make bible-edit REF='3 Иоанна 1:10-11' BIBLE_EDIT_ARGS='--editor nano'")
        return 1
    except KeyboardInterrupt:
        print("\nостановлено пользователем")
        return 130
    except ValueError as exc:
        print(f"ошибка: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
