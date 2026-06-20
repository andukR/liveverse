from __future__ import annotations

import unittest

from live_scripture_presenter.context_quote_search import context_quote_payload


class ContextQuoteSearchTest(unittest.TestCase):
    def test_finds_spoken_verse_text_without_reference_code(self) -> None:
        payload = context_quote_payload(
            [
                "Ибо так возлюбил Бог мир, что отдал Сына Своего Единородного,",
                "дабы всякий верующий в Него не погиб, но имел жизнь вечную.",
            ]
        )

        self.assertIsNotNone(payload)
        assert payload is not None
        self.assertEqual(payload["ref"], "Иоанн 3:16")

    def test_ordinary_sermon_speech_is_not_shown_as_a_verse(self) -> None:
        payload = context_quote_payload(
            [
                "Братья и сестры, сегодня мы продолжаем говорить о нашей жизни.",
                "Нам важно внимательно посмотреть на свои поступки и решения.",
            ]
        )

        self.assertIsNone(payload)


if __name__ == "__main__":
    unittest.main()
