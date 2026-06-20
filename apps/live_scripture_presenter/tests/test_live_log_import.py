from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory


PROJECT_ROOT = Path(__file__).resolve().parents[3]
TOOLS_DIR = PROJECT_ROOT / "packages" / "bible_parser_core" / "tools"
sys.path.insert(0, str(TOOLS_DIR))

from review_ner_suggestions import (  # noqa: E402
    build_live_log_suggestion,
    live_log_runs,
    parse_chunk_selection,
)


class LiveLogImportTest(unittest.TestCase):
    def test_discovers_dated_runs_and_builds_training_item(self) -> None:
        with TemporaryDirectory() as directory:
            log_path = Path(directory) / "runs" / "20260620_151342" / "last_run.json"
            log_path.parent.mkdir(parents=True)
            log_path.write_text(
                json.dumps(
                    {
                        "chunks": [
                            {"index": 1, "text": "Евангелие от Иоанна.", "started_at": "2026-06-20T15:13:42"},
                            {"index": 2, "text": "Третья глава, шестнадцатый стих."},
                        ]
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            runs = live_log_runs(Path(directory))
            self.assertEqual([(run["date"], run["time"]) for run in runs], [("2026-06-20", "15:13:42")])

            item = build_live_log_suggestion(
                runs[0],
                [1, 2],
                "Евангелие от Иоанна.\nТретья глава, шестнадцатый стих.",
                "Иоанн 3:16",
            )

        self.assertIsNotNone(item)
        assert item is not None
        self.assertEqual(item["ref"], "Иоанн 3:16")
        self.assertEqual(item["live_chunks"], [1, 2])
        start, end, label = item["entities"][0]
        self.assertEqual(label, "BIBLE_REF")
        self.assertEqual(item["text"][start:end], item["span_refs"][0]["text"])

    def test_parses_chunk_ranges(self) -> None:
        available = {1, 2, 3, 4}
        self.assertEqual(parse_chunk_selection("", available, 3), [3])
        self.assertEqual(parse_chunk_selection("1-2, 4", available, 3), [1, 2, 4])
        self.assertEqual(parse_chunk_selection("2-5", available, 3), [])


if __name__ == "__main__":
    unittest.main()
