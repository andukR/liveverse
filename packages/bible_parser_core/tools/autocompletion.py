"""Prompt-toolkit completers for Bible reference review tools."""

from __future__ import annotations

from prompt_toolkit.completion import Completer, Completion, WordCompleter


bible_books = [
    "Бытие",
    "Исход",
    "Левит",
    "Числа",
    "Второзаконие",
    "Иисус Навин",
    "Судьи",
    "Руфь",
    "1 Царств",
    "2 Царств",
    "3 Царств",
    "4 Царств",
    "1 Паралипоменон",
    "2 Паралипоменон",
    "Ездра",
    "Неемия",
    "Есфирь",
    "Иов",
    "Псалтирь",
    "Притчи",
    "Екклесиаст",
    "Песнь Песней",
    "Исаия",
    "Иеремия",
    "Плач Иеремии",
    "Иезекииль",
    "Даниил",
    "Осия",
    "Иоиль",
    "Амос",
    "Авдий",
    "Иона",
    "Михей",
    "Наум",
    "Аввакум",
    "Софония",
    "Аггей",
    "Захария",
    "Малахия",
    "Матфей",
    "Марк",
    "Лука",
    "Иоанн",
    "Деяния",
    "Римлянам",
    "1 Коринфянам",
    "2 Коринфянам",
    "Галатам",
    "Ефесянам",
    "Филиппийцам",
    "Колоссянам",
    "1 Фессалоникийцам",
    "2 Фессалоникийцам",
    "1 Тимофею",
    "2 Тимофею",
    "Титу",
    "Филимону",
    "Евреям",
    "Иаков",
    "1 Петра",
    "2 Петра",
    "1 Иоанна",
    "2 Иоанна",
    "3 Иоанна",
    "Иуда",
    "Откровение",
]

REFERENCE_COMMAND_PREFIXES = (
    "отр ",
    "отрывок ",
    "passage ",
    "сс ",
    "ссылка ",
    "ref ",
)


class BibleReferenceCompleter(Completer):
    def __init__(self, books: list[str]) -> None:
        self.books = books
        self.plain_book_completer = WordCompleter(books, ignore_case=True, sentence=True)

    def get_completions(self, document, complete_event):
        text = document.text_before_cursor
        active_text, active_start = current_reference_fragment(text)
        lower = active_text.casefold()
        for prefix in REFERENCE_COMMAND_PREFIXES:
            if lower.startswith(prefix.casefold()):
                ref_part = active_text[len(prefix) :]
                ref_query = ref_part.casefold()
                for book in self.books:
                    if book.casefold().startswith(ref_query):
                        yield Completion(book, start_position=active_start + len(prefix) - len(text), display=book)
                return

        query = active_text.lstrip()
        leading_spaces = len(active_text) - len(query)
        if query.startswith("+"):
            query = query[1:].lstrip()
            leading_spaces = len(active_text) - len(query)
        for book in self.books:
            if book.casefold().startswith(query.casefold()):
                yield Completion(book, start_position=active_start + leading_spaces - len(text), display=book)


def current_reference_fragment(text: str) -> tuple[str, int]:
    """Return the comma-separated reference fragment before the cursor."""
    separator = text.rfind(",")
    if separator == -1:
        return text, 0
    start = separator + 1
    return text[start:], start


book_completer = BibleReferenceCompleter(bible_books)
