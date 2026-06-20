from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from live_scripture_presenter.live_runner import (
    ReferenceMemory,
    TranscriptChunk,
    append_ner_training_suggestion,
    build_ner_incomplete_suggestion,
    fallback_slide_payloads_from_chunks,
    normalize_asr_for_ner,
    resolve_detection_to_slide,
)


def chunk(index: int, text: str) -> TranscriptChunk:
    return TranscriptChunk(
        index=index,
        started_at="",
        wav="",
        text=text,
        transcribed_at="",
        asr_seconds=0,
        segments=[],
    )


class ReferenceMemoryTest(unittest.TestCase):
    def fallback_refs(
        self,
        chunks: list[TranscriptChunk],
        memory: ReferenceMemory,
        current_chunk: int,
    ) -> list[str]:
        payloads = fallback_slide_payloads_from_chunks(
            chunks,
            context_chunks=4,
            reference_memory=memory,
            current_chunk=current_chunk,
            chunk_seconds=8,
            memory_seconds=60,
        )
        return [str(payload.get("ref") or "") for payload in payloads]

    def test_new_book_does_not_reuse_previous_chapter_or_range(self) -> None:
        texts = {
            10: "Давайте откроем послание Ефесянам. Вторую главу с 10 по 14 стих.",
            11: "Второе главу с 10 по 14 стих.",
            12: "",
            13: "",
            14: "",
            15: "Давайте еще с вами прочитаем послание евреям в 12-е угловоз.",
            16: "Послание евреям 12 главу с 8 по 12 стих.",
            17: "",
        }
        chunks: list[TranscriptChunk] = []
        memory = ReferenceMemory()
        refs_by_chunk: dict[int, list[str]] = {}

        for index, text in texts.items():
            chunks.append(chunk(index, text))
            memory.learn_from_text(text, index)
            refs_by_chunk[index] = self.fallback_refs(chunks, memory, index)
            if refs_by_chunk[index]:
                payload = fallback_slide_payloads_from_chunks(
                    chunks,
                    context_chunks=4,
                    reference_memory=memory,
                    current_chunk=index,
                    chunk_seconds=8,
                    memory_seconds=60,
                )[0]
                memory.remember_payload(payload, index)

        self.assertEqual(refs_by_chunk[10], ["Ефесянам 2:10-14"])
        self.assertEqual(refs_by_chunk[15], [])
        self.assertEqual(refs_by_chunk[16], ["Евреям 12:8-12"])
        self.assertEqual(refs_by_chunk[17], [])

    def test_adjacent_reordered_fragment_still_joins_with_book(self) -> None:
        chunks = [
            chunk(1, "Еще мы прочитаем стихи 16-21 из третьей главы."),
            chunk(2, "Евангелия от Иоанна."),
        ]
        memory = ReferenceMemory()
        memory.learn_from_text(chunks[0].text, 1)
        memory.learn_from_text(chunks[1].text, 2)

        self.assertEqual(self.fallback_refs(chunks, memory, 2), ["Иоанн 3:16-21"])

    def test_ordinary_speech_does_not_reprocess_previous_reference(self) -> None:
        chunks = [
            chunk(5, "Давайте прочитаем из книги пророка Михея третью главу."),
            chunk(6, "Третья глава с 11 по 12 стих."),
            chunk(7, "Работает."),
            chunk(8, "Вот, работает же. И еще бы у нас будет сегодня..."),
        ]
        memory = ReferenceMemory()
        for item in chunks:
            memory.learn_from_text(item.text, item.index)

        self.assertEqual(self.fallback_refs(chunks, memory, 8), [])

    def test_same_place_range_replaces_previous_range(self) -> None:
        chunks = [
            chunk(3, "Прочитаем из книги пророка Наума. Первая глава."),
            chunk(4, "Первая глава с 6 по 9 стих."),
            chunk(5, ""),
            chunk(6, "И все прочитаем. Там же..."),
            chunk(7, "И еще прочитаем там же 13 и 15 стих."),
        ]
        memory = ReferenceMemory()
        first_payload = None
        for item in chunks:
            memory.learn_from_text(item.text, item.index)
            payloads = fallback_slide_payloads_from_chunks(
                chunks[: item.index - 2],
                context_chunks=4,
                reference_memory=memory,
                current_chunk=item.index,
                chunk_seconds=8,
                memory_seconds=60,
            )
            if item.index == 4 and payloads:
                first_payload = payloads[0]
                memory.remember_payload(first_payload, item.index)

        self.assertIsNotNone(first_payload)
        self.assertEqual(self.fallback_refs(chunks, memory, 7), ["Наум 1:13-15"])

    def test_distorted_zephaniah_book_joins_with_next_chunk(self) -> None:
        chunks = [
            chunk(2, "Давайте прочитаем книгу про Рокас Афоний. Первая, глава."),
            chunk(3, "Первая, глава, четвертый и пятый стихи."),
        ]
        memory = ReferenceMemory()
        memory.learn_from_text(chunks[0].text, 2)
        memory.learn_from_text(chunks[1].text, 3)

        self.assertEqual(self.fallback_refs(chunks, memory, 3), ["Софония 1:4-5"])

    def test_same_place_verses_prefix_uses_remembered_book_and_chapter(self) -> None:
        memory = ReferenceMemory(
            book="Софония",
            chapter=1,
            updated_chunk=3,
            ref="Софония 1:4-5",
        )
        chunks = [
            chunk(9, "Ещё здесь мы прочитаем там же..."),
            chunk(10, "Там же стихи 11 и 12."),
        ]

        self.assertEqual(self.fallback_refs(chunks, memory, 10), ["Софония 1:11-12"])

    def test_ner_fragment_prefers_full_reordered_range_from_context(self) -> None:
        context = (
            "Итак, прочитаем из книги про Рока Сафония. "
            "Пророк Астафония, 8-9 из стихи 1 главы."
        )
        payload = resolve_detection_to_slide(
            {
                "text": "из стихи 1 глава",
                "context": context,
            }
        )

        self.assertEqual(payload.get("ref"), "Софония 1:8-9")

    def test_same_place_uses_longer_memory_after_reading_passage(self) -> None:
        memory = ReferenceMemory(
            book="Римлянам",
            chapter=3,
            updated_chunk=15,
            ref="Римлянам 3:5-7",
        )
        chunks = [
            chunk(23, "И там же прочитаем 22-23."),
        ]

        self.assertEqual(self.fallback_refs(chunks, memory, 23), ["Римлянам 3:22-23"])

    def test_scripture_text_does_not_replace_remembered_book(self) -> None:
        memory = ReferenceMemory(
            book="Захария",
            chapter=11,
            updated_chunk=7,
            ref="Захария 11:10-12",
        )
        reading = {
            8: "И преломлю его, чтобы уничтожить завет, который заключил я со всеми народами.",
            9: "И он уничтожен будет в тот день, и тогда узнают бедные из овец.",
            10: "Что это слово Господа? И скажу им, если угодно вам, то дайте мне плату.",
            11: "Если же нет, не давайте. И они отвесят в уплату мне тридцать серебряников.",
            12: "И они отвесят в уплату мне тридцать серебряников.",
        }
        for index, text in reading.items():
            memory.learn_from_text(text, index)

        self.assertEqual((memory.book, memory.chapter), ("Захария", 11))

        chunks = [chunk(13, "И там же мы прочитаем 17 стих.")]
        self.assertEqual(self.fallback_refs(chunks, memory, 13), ["Захария 11:17"])

    def test_scripture_text_with_timothy_name_does_not_repeat_old_range(self) -> None:
        memory = ReferenceMemory(
            book="1 Фессалоникийцам",
            chapter=3,
            updated_chunk=32,
            ref="1 Фессалоникийцам 3:6-7",
        )
        chunks = [
            chunk(32, "Третья глава с 6 по 7 стих."),
            chunk(33, "Спасибо."),
            chunk(34, "Теперь же, когда пришел к нам от вас Тимофей, и принес нам добрую весть."),
        ]
        memory.learn_from_text(chunks[-1].text, 34)

        self.assertEqual(self.fallback_refs(chunks, memory, 34), [])

    def test_explicit_first_john_does_not_become_third_john(self) -> None:
        chunks = [
            chunk(14, "Первое послание Иоанна. Третью главу."),
            chunk(15, "Третью главу, седьмой, восьмой стихи."),
        ]
        memory = ReferenceMemory()

        memory.learn_from_text(chunks[0].text, 14)
        self.assertEqual(self.fallback_refs(chunks[:1], memory, 14), [])

        memory.learn_from_text(chunks[1].text, 15)
        self.assertEqual(self.fallback_refs(chunks, memory, 15), ["1 Иоанна 3:7-8"])

    def test_distorted_third_john_range_does_not_emit_gospel_guesses(self) -> None:
        chunks = [
            chunk(4, "Третье послание. Апостол и Иоанна 8-9."),
            chunk(5, "8-9 стих."),
        ]
        memory = ReferenceMemory()

        memory.learn_from_text(chunks[0].text, 4)
        self.assertEqual(self.fallback_refs(chunks[:1], memory, 4), ["3 Иоанна 1:8-9"])

        memory.remember_payload(
            fallback_slide_payloads_from_chunks(
                chunks[:1],
                context_chunks=4,
                reference_memory=memory,
                current_chunk=4,
                chunk_seconds=8,
                memory_seconds=60,
            )[0],
            4,
        )
        memory.learn_from_text(chunks[1].text, 5)
        self.assertEqual(self.fallback_refs(chunks, memory, 5), ["3 Иоанна 1:8-9"])

    def test_same_place_asr_iz_tikh_uses_remembered_reference(self) -> None:
        memory = ReferenceMemory(
            book="1 Иоанна",
            chapter=4,
            updated_chunk=7,
            ref="1 Иоанна 4:5-6",
        )
        chunks = [chunk(13, "Там же прочитаем 17 из тих.")]

        self.assertEqual(self.fallback_refs(chunks, memory, 13), ["1 Иоанна 4:17"])

    def test_range_waits_for_chapter_in_next_chunk(self) -> None:
        chunks = [
            chunk(4, "Отрывок с 7 по 9 стих, 1 послание и уанна в том."),
            chunk(5, "9 стих, 1 послание и у ванов, 2 глава."),
        ]
        memory = ReferenceMemory()

        memory.learn_from_text(chunks[0].text, 4)
        self.assertEqual(self.fallback_refs(chunks[:1], memory, 4), [])

        memory.learn_from_text(chunks[1].text, 5)
        self.assertEqual(self.fallback_refs(chunks, memory, 5), ["1 Иоанна 2:7-9"])

    def test_ner_fragment_prefers_range_later_in_full_context(self) -> None:
        context = (
            "Тих, вторая глава, первого послания Иоанна. "
            "Вторая глава, 5 и 6 стих, первое послание Иоанна."
        )
        payload = resolve_detection_to_slide(
            {
                "text": "Вторая глава, 5 и 6 стих",
                "context": context,
            }
        )

        self.assertEqual(payload.get("ref"), "1 Иоанна 2:5-6")

    def test_asr_ne_imeya_resolves_to_nehemiah(self) -> None:
        context = normalize_asr_for_ner(
            "Книга пророка не имея. Но не имея 6 глава, 4 и 5 стих."
        )
        payload = resolve_detection_to_slide(
            {
                "text": "Неемия 6 глава, 4 и 5 стих",
                "context": context,
            }
        )

        self.assertEqual(payload.get("ref"), "Неемия 6:4-5")

    def test_distorted_nehemiah_book_joins_with_next_chunk(self) -> None:
        chunks = [
            chunk(2, "Книга, парарока, не имею."),
            chunk(3, "Книга, паророка, неемия. 10 глава, 1 и 2 стих."),
        ]
        memory = ReferenceMemory()
        memory.learn_from_text(chunks[0].text, chunks[0].index)
        self.assertEqual((memory.book, memory.chapter), ("Неемия", None))

        memory.learn_from_text(chunks[1].text, chunks[1].index)
        self.assertEqual(self.fallback_refs(chunks, memory, 3), ["Неемия 10:1-2"])

    def test_ordinary_ne_imeya_is_not_changed(self) -> None:
        text = "Он продолжал служить, не имея возможности приблизиться."

        self.assertEqual(normalize_asr_for_ner(text), text)

    def test_nehemiah_chapter_before_book_resolves_in_fallback(self) -> None:
        chunks = [
            chunk(
                57,
                "Давайте откроем пятую главу книги про Рока Неемия 13 и 15 стих.",
            ),
        ]
        memory = ReferenceMemory()
        memory.learn_from_text(chunks[0].text, chunks[0].index)

        self.assertEqual(self.fallback_refs(chunks, memory, 57), ["Неемия 5:13-15"])

    def test_distorted_second_corinthians_waits_for_verses(self) -> None:
        chunks = [
            chunk(97, "Итак, мы еще прочитаем с вами второе Каринфеном, 12 главу."),
            chunk(98, "12 главу, 20 и 21 стихи."),
        ]
        memory = ReferenceMemory()

        memory.learn_from_text(chunks[0].text, chunks[0].index)
        self.assertEqual((memory.book, memory.chapter), ("2 Коринфянам", 12))
        self.assertEqual(self.fallback_refs(chunks[:1], memory, 97), [])

        memory.learn_from_text(chunks[1].text, chunks[1].index)
        self.assertEqual(
            self.fallback_refs(chunks, memory, 98),
            ["2 Коринфянам 12:20-21"],
        )

    def test_explicit_distorted_first_timothy_replaces_corinthians_memory(self) -> None:
        chunks = [
            chunk(48, "Давайте прочитаем первая темофея, шестая глава, пятый стих."),
            chunk(49, "Достая глава, пятый стих."),
        ]
        memory = ReferenceMemory(
            book="1 Коринфянам",
            chapter=8,
            updated_chunk=44,
            ref="1 Коринфянам 8:11",
        )

        memory.learn_from_text(chunks[0].text, chunks[0].index)
        self.assertEqual((memory.book, memory.chapter), ("1 Тимофею", 6))
        self.assertEqual(self.fallback_refs(chunks[:1], memory, 48), ["1 Тимофею 6:5"])

        memory.learn_from_text(chunks[1].text, chunks[1].index)
        self.assertEqual(self.fallback_refs(chunks, memory, 49), ["1 Тимофею 6:5"])

    def test_ner_context_distorted_colossians_is_not_galatians(self) -> None:
        context = (
            "Итак, сегодня мы прочитаем с вами место изписания. "
            "Писание 5 и 6 стих, 4 глава, послание. "
            "Петвертой главы, послание каласианам."
        )
        payload = resolve_detection_to_slide(
            {
                "text": (
                    "5 и 6 стих, 4 глава, послание. "
                    "Петвертой главы, послание каласианам."
                ),
                "context": context,
            }
        )

        self.assertEqual(payload.get("ref"), "Колоссянам 4:5-6")

    def test_distorted_first_corinthians_replaces_stale_ezekiel_memory(self) -> None:
        chunks = [
            chunk(71, "И еще прочитаем из первого послания к Аримфинам."),
            chunk(72, "Четвертая глава. 607 стих."),
        ]
        memory = ReferenceMemory(
            book="Иезекииль",
            chapter=4,
            updated_chunk=70,
            ref="Иезекииль 4:1-5",
        )

        memory.learn_from_text(chunks[0].text, chunks[0].index)
        self.assertEqual((memory.book, memory.chapter), ("1 Коринфянам", None))
        self.assertEqual(self.fallback_refs(chunks[:1], memory, 71), [])

        memory.learn_from_text(chunks[1].text, chunks[1].index)
        self.assertEqual(self.fallback_refs(chunks, memory, 72), ["1 Коринфянам 4:6-7"])

    def test_short_book_chapter_verse_forms_use_direct_processing(self) -> None:
        cases = {
            "Бытие 28.6": "Бытие 28:6",
            "Исход 17.3.": "Исход 17:3",
            "И офф 24,5.": "Иов 24:5",
            "Исфир. Чтель. 4 или 10.": "Есфирь 4:10",
            "Не имею 2.5.": "Неемия 2:5",
            "Причьи 13.8": "Притчи 13:8",
            "Придти 13.8": "Притчи 13:8",
            "Судья 1011.": "Судьи 10:11",
            "БТЕ 24-6": "Бытие 24:6",
            "Левит 910": "Левит 9:10",
            "Первое парлипоминон 17.17": "1 Паралипоменон 17:17",
            "Не имею. 1245": "Неемия 12:45",
            "Не имея 1244": "Неемия 12:44",
            "EOF 18.7": "Иов 18:7",
            "И ов 189.": "Иов 18:9",
            "Иклисиаст 1011": "Екклесиаст 10:11",
            "Неемия 1325.": "Неемия 13:25",
            "Не имея 10-11": "Неемия 10:11",
            "Не имея 5-6": "Неемия 5:6",
            "Не имя 5-8": "Неемия 5:6",
            "Не имею 10-11": "Неемия 10:11",
            "Исайо 54.8": "Исаия 54:8",
            "ISA 56-7": "Исаия 56:7",
            "ISA-45-8": "Исаия 45:8",
            "Исайя 1421": "Исаия 14:21",
            "Исайм 9-3": "Исаия 9:3",
            "Езикиль 33.7": "Иезекииль 33:7",
            "Изикиль 12.4": "Иезекииль 12:4",
            "Иззекиль 41-8": "Иезекииль 41:8",
            "Ези-киль-7-9": "Иезекииль 7:9",
        }

        for index, (text, expected) in enumerate(cases.items(), start=1):
            with self.subTest(text=text):
                memory = ReferenceMemory()
                item = chunk(index, text)
                memory.learn_from_text(text, index)
                self.assertEqual(self.fallback_refs([item], memory, index), [expected])

    def test_short_reference_aliases_do_not_match_ordinary_speech(self) -> None:
        for index, text in enumerate(
            (
                "Я не имею 2,5 миллиона тенге.",
                "Нам нужно придти 13 августа.",
                "И оффлайн встреча начнется в 24 кабинете.",
                "Число 17-18",
                "В отчете EOF 18.70 процента файлов.",
                "Я не имею 1245 тенге.",
                "Компания ISA 45-8 выпустила новый стандарт.",
                "Я не имею 10-11 свободных минут.",
            ),
            start=1,
        ):
            with self.subTest(text=text):
                memory = ReferenceMemory()
                item = chunk(index, text)
                memory.learn_from_text(text, index)
                self.assertEqual(self.fallback_refs([item], memory, index), [])

    def test_incomplete_ner_span_is_queued_once(self) -> None:
        context = (
            "Тих, вторая глава, первого послания Иоанна. "
            "Вторая глава, 5 и 6 стих, первое послание Иоанна."
        )
        detection = {
            "text": "Вторая глава, 5 и 6 стих",
            "context": context,
        }
        payload = resolve_detection_to_slide(detection)
        suggestion = build_ner_incomplete_suggestion(
            detection,
            payload,
            source=".cache/live_scripture_presenter/runs/test/last_run.json",
            chunk_index=7,
        )

        self.assertIsNotNone(suggestion)
        assert suggestion is not None
        self.assertEqual(suggestion["reason"], "ner_incomplete_span")
        self.assertIn("ner_incomplete_span", suggestion["tags"])
        self.assertEqual(suggestion["ref"], "1 Иоанна 2:5-6")
        self.assertIn("первое послание Иоанна", suggestion["span_refs"][0]["text"])

        with TemporaryDirectory() as directory:
            queue_path = Path(directory) / "queue.json"
            self.assertTrue(append_ner_training_suggestion(queue_path, suggestion))
            self.assertFalse(append_ner_training_suggestion(queue_path, suggestion))

        complete_detection = {
            "text": "первое послание Иоанна, вторая глава, 5 и 6 стих",
            "context": context,
        }
        self.assertIsNone(
            build_ner_incomplete_suggestion(
                complete_detection,
                payload,
                source=".cache/live_scripture_presenter/runs/test/last_run.json",
                chunk_index=7,
            )
        )


if __name__ == "__main__":
    unittest.main()
