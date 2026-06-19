#!/usr/bin/env python3
"""Build runtime rst.json from bibleonline/rst parsed66 data."""

from __future__ import annotations

import argparse
import html
import json
import re
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SOURCE = PROJECT_ROOT / "external_sources" / "bibleonline-rst"
DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "packages"
    / "bible_parser_core"
    / "src"
    / "bible_parser_core"
    / "data"
    / "rst.json"
)
DEFAULT_OVERRIDES = (
    PROJECT_ROOT
    / "packages"
    / "bible_parser_core"
    / "src"
    / "bible_parser_core"
    / "data"
    / "rst_overrides.json"
)

# Canonical 66-book order used by the runtime parser. The per-book chapter
# counts are validated here; their aggregate of 1189 chapters is independently
# confirmed by the referenced Wikipedia overview.
BOOKS = (
    ("GEN", "Быт.", 50),
    ("EXO", "Исх.", 40),
    ("LEV", "Лев.", 27),
    ("NUM", "Чис.", 36),
    ("DEU", "Втор.", 34),
    ("JOS", "Нав.", 24),
    ("JDG", "Суд.", 21),
    ("RUT", "Руф.", 4),
    ("1SA", "1Цар.", 31),
    ("2SA", "2Цар.", 24),
    ("1KI", "3Цар.", 22),
    ("2KI", "4Цар.", 25),
    ("1CH", "1Пар.", 29),
    ("2CH", "2Пар.", 36),
    ("EZR", "Езд.", 10),
    ("NEH", "Неем.", 13),
    ("EST", "Есф.", 10),
    ("JOB", "Иов.", 42),
    ("PSA", "Пс.", 150),
    ("PRO", "Прит.", 31),
    ("ECC", "Еккл.", 12),
    ("SNG", "Песн.", 8),
    ("ISA", "Ис.", 66),
    ("JER", "Иер.", 52),
    ("LAM", "Плач.", 5),
    ("EZK", "Иез.", 48),
    ("DAN", "Дан.", 12),
    ("HOS", "Ос.", 14),
    ("JOL", "Иоил.", 3),
    ("AMO", "Ам.", 9),
    ("OBA", "Авд.", 1),
    ("JON", "Ион.", 4),
    ("MIC", "Мих.", 7),
    ("NAM", "Наум.", 3),
    ("HAB", "Авв.", 3),
    ("ZEP", "Соф.", 3),
    ("HAG", "Агг.", 2),
    ("ZEC", "Зах.", 14),
    ("MAL", "Мал.", 4),
    ("MAT", "Мф.", 28),
    ("MRK", "Мк.", 16),
    ("LUK", "Лк.", 24),
    ("JHN", "Ин.", 21),
    ("ACT", "Деян.", 28),
    ("ROM", "Рим.", 16),
    ("1CO", "1Кор.", 16),
    ("2CO", "2Кор.", 13),
    ("GAL", "Гал.", 6),
    ("EPH", "Еф.", 6),
    ("PHP", "Флп.", 4),
    ("COL", "Кол.", 4),
    ("1TH", "1Фес.", 5),
    ("2TH", "2Фес.", 3),
    ("1TI", "1Тим.", 6),
    ("2TI", "2Тим.", 4),
    ("TIT", "Тит.", 3),
    ("PHM", "Флм.", 1),
    ("HEB", "Евр.", 13),
    ("JAS", "Иак.", 5),
    ("1PE", "1Пет.", 5),
    ("2PE", "2Пет.", 3),
    ("1JN", "1Ин.", 5),
    ("2JN", "2Ин.", 1),
    ("3JN", "3Ин.", 1),
    ("JUD", "Иуд.", 1),
    ("REV", "Откр.", 22),
)

VERSE_RE = re.compile(r"^#(\d+):(\d+)#(.*)$")
TAG_RE = re.compile(r"<[^>]+>")
ID_RE = re.compile(r"^\\id\s+([A-Z0-9]+)", re.MULTILINE)


def clean_text(value: str) -> str:
    value = html.unescape(TAG_RE.sub("", value))
    return re.sub(r"\s+", " ", value).strip()


def source_files(source_root: Path) -> dict[str, Path]:
    usfm_dir = source_root / "usfm" / "rst66"
    parsed_dir = source_root / "parsed66"
    result: dict[str, Path] = {}
    for usfm_path in usfm_dir.glob("*.usfm"):
        match = ID_RE.search(usfm_path.read_text(encoding="utf-8"))
        if not match:
            continue
        parsed_path = parsed_dir / f"{usfm_path.stem}.dat"
        if parsed_path.exists():
            result[match.group(1)] = parsed_path
    return result


def read_book(path: Path) -> dict[int, dict[int, str]]:
    chapters: dict[int, dict[int, str]] = defaultdict(dict)
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        match = VERSE_RE.match(raw_line)
        if not match:
            continue
        chapter = int(match.group(1))
        verse = int(match.group(2))
        if verse == 0:  # Psalm titles are not addressable verses in the runtime.
            continue
        text = clean_text(match.group(3))
        if not text:
            continue
        previous = chapters[chapter].get(verse, "")
        chapters[chapter][verse] = " ".join(part for part in (previous, text) if part)
    return dict(chapters)


def validate_book(code: str, chapters: dict[int, dict[int, str]], expected_chapters: int) -> None:
    expected_chapter_ids = list(range(1, expected_chapters + 1))
    if sorted(chapters) != expected_chapter_ids:
        raise ValueError(
            f"{code}: expected chapters 1..{expected_chapters}, got {sorted(chapters)}"
        )
    for chapter, verses in chapters.items():
        expected_verse_ids = list(range(1, max(verses) + 1))
        if sorted(verses) != expected_verse_ids:
            raise ValueError(
                f"{code} {chapter}: non-contiguous verses, got {sorted(verses)}"
            )


def load_overrides(path: Path) -> dict:
    if not path.exists():
        return {"format_version": 1, "overrides": []}
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("format_version") != 1 or not isinstance(data.get("overrides"), list):
        raise ValueError(f"Unsupported overrides format: {path}")
    return data


def overrides_by_book(overrides_data: dict) -> dict[int, list[dict]]:
    result: dict[int, list[dict]] = defaultdict(list)
    seen: set[tuple[int, int, int]] = set()
    for entry in overrides_data.get("overrides", []):
        try:
            key = (
                int(entry["book_id"]),
                int(entry["chapter"]),
                int(entry["verse"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid Bible override address: {entry!r}") from exc
        if key in seen:
            raise ValueError(f"Duplicate Bible override: {key}")
        if not isinstance(entry.get("text"), str) or not entry["text"].strip():
            raise ValueError(f"Bible override has empty text: {key}")
        source_text = entry.get("source_text")
        if source_text is not None and not isinstance(source_text, str):
            raise ValueError(f"Bible override has invalid source_text: {key}")
        for field in ("reason", "evidence", "updated"):
            if not isinstance(entry.get(field), str) or not entry[field].strip():
                raise ValueError(f"Bible override has empty {field}: {key}")
        seen.add(key)
        result[key[0]].append(entry)
    return result


def apply_book_overrides(
    code: str,
    book_id: int,
    chapters: dict[int, dict[int, str]],
    entries: list[dict],
) -> list[dict]:
    applied: list[dict] = []
    for entry in entries:
        chapter_id = int(entry["chapter"])
        verse_id = int(entry["verse"])
        if chapter_id not in chapters:
            raise ValueError(f"{code}: override references missing chapter {chapter_id}")

        current_text = chapters[chapter_id].get(verse_id)
        expected_source_text = entry.get("source_text")
        if current_text != expected_source_text:
            raise ValueError(
                f"{code} {chapter_id}:{verse_id}: upstream text changed; "
                f"expected {expected_source_text!r}, got {current_text!r}"
            )

        text = clean_text(entry["text"])
        if not text:
            raise ValueError(f"{code} {chapter_id}:{verse_id}: override text is empty")
        chapters[chapter_id][verse_id] = text
        applied.append(
            {
                "book_id": book_id,
                "code": code,
                "chapter": chapter_id,
                "verse": verse_id,
                "reason": entry.get("reason", ""),
                "evidence": entry.get("evidence", ""),
                "updated": entry.get("updated", ""),
            }
        )
    return applied


def build(
    source_root: Path,
    overrides_path: Path = DEFAULT_OVERRIDES,
    overrides_data: dict | None = None,
) -> tuple[dict, dict]:
    paths = source_files(source_root)
    missing = [code for code, _name, _chapters in BOOKS if code not in paths]
    if missing:
        raise FileNotFoundError(f"Missing bibleonline/rst books: {', '.join(missing)}")

    loaded_overrides = overrides_data if overrides_data is not None else load_overrides(overrides_path)
    overrides = overrides_by_book(loaded_overrides)
    unknown_book_ids = sorted(set(overrides) - set(range(1, len(BOOKS) + 1)))
    if unknown_book_ids:
        raise ValueError(f"Overrides reference unknown BookId values: {unknown_book_ids}")

    output_books = []
    report_books = []
    applied_overrides = []
    for book_id, (code, book_name, expected_chapters) in enumerate(BOOKS, start=1):
        chapters = read_book(paths[code])
        validate_book(code, chapters, expected_chapters)
        applied_overrides.extend(
            apply_book_overrides(code, book_id, chapters, overrides.get(book_id, []))
        )
        validate_book(code, chapters, expected_chapters)
        output_chapters = []
        verse_count = 0
        for chapter_id in sorted(chapters):
            verses = chapters[chapter_id]
            verse_count += len(verses)
            output_chapters.append(
                {
                    "ChapterId": chapter_id,
                    "Verses": [
                        {"VerseId": verse_id, "Text": verses[verse_id]}
                        for verse_id in sorted(verses)
                    ],
                }
            )
        output_books.append(
            {
                "BookId": book_id,
                "BookName": book_name,
                "Chapters": output_chapters,
            }
        )
        report_books.append(
            {
                "book_id": book_id,
                "code": code,
                "book_name": book_name,
                "chapters": len(output_chapters),
                "verses": verse_count,
                "source": str(paths[code].relative_to(source_root)),
            }
        )

    report = {
        "source": "https://github.com/bibleonline/rst",
        "source_commit": source_commit(source_root),
        "books": len(output_books),
        "chapters": sum(item["chapters"] for item in report_books),
        "verses": sum(item["verses"] for item in report_books),
        "overrides": len(applied_overrides),
        "override_details": applied_overrides,
        "book_stats": report_books,
    }
    if report["books"] != 66 or report["chapters"] != 1189:
        raise ValueError(f"Unexpected Bible structure: {report}")
    return {"Translation": "RST", "Books": output_books}, report


def source_commit(source_root: Path) -> str:
    head = source_root / ".git" / "HEAD"
    if not head.exists():
        return ""
    value = head.read_text(encoding="utf-8").strip()
    if value.startswith("ref: "):
        ref_path = source_root / ".git" / value[5:]
        if ref_path.exists():
            return ref_path.read_text(encoding="utf-8").strip()
        packed_refs = source_root / ".git" / "packed-refs"
        if packed_refs.exists():
            suffix = value[5:]
            for line in packed_refs.read_text(encoding="utf-8").splitlines():
                if line.endswith(f" {suffix}"):
                    return line.split()[0]
        return ""
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--overrides", type=Path, default=DEFAULT_OVERRIDES)
    parser.add_argument("--report", type=Path)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify that the generated data equals the existing output without writing.",
    )
    args = parser.parse_args()

    data, report = build(args.source, args.overrides)
    rendered = json.dumps(data, ensure_ascii=False, indent=4) + "\n"
    if args.check:
        if not args.output.exists() or args.output.read_text(encoding="utf-8") != rendered:
            print(f"OUTDATED: {args.output}")
            return 1
        print(f"OK: {args.output}")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
        print(f"Wrote {args.output}")

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"Wrote {args.report}")

    print(
        f"books={report['books']} chapters={report['chapters']} verses={report['verses']} "
        f"overrides={report['overrides']} source_commit={report['source_commit'] or 'unknown'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
