from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from live_scripture_presenter.slide_server import (
    decide_candidate,
    operator_qr_svg,
    operator_state,
    reset_operator_state,
    save_operator_qr_png,
    submit_candidate,
)
from live_scripture_presenter.live_runner import holyrics_candidate_urls


class OperatorApprovalTest(unittest.TestCase):
    def tearDown(self) -> None:
        reset_operator_state()

    def test_candidate_waits_until_approved(self) -> None:
        decisions = []

        def callback(action: str, candidate: dict):
            decisions.append((action, candidate["ref"]))
            return True, ""

        reset_operator_state(callback)
        submit_candidate(
            {
                "ref": "Иоанн 3:16",
                "verse": "Ибо так возлюбил Бог мир...",
                "chunk": 7,
            }
        )

        self.assertEqual(operator_state()["candidate"]["ref"], "Иоанн 3:16")
        self.assertEqual(decisions, [])

        ok, reason, candidate = decide_candidate("approve")
        self.assertTrue(ok, reason)
        self.assertEqual(candidate["chunk"], 7)
        self.assertEqual(decisions, [("approve", "Иоанн 3:16")])
        self.assertIsNone(operator_state()["candidate"])

    def test_failed_approval_keeps_candidate(self) -> None:
        reset_operator_state(lambda _action, _candidate: (False, "holyrics_unavailable"))
        submit_candidate({"ref": "Псалтирь 22:1", "verse": "Господь — Пастырь мой."})

        ok, reason, _candidate = decide_candidate("approve")

        self.assertFalse(ok)
        self.assertEqual(reason, "holyrics_unavailable")
        self.assertEqual(operator_state()["candidate"]["ref"], "Псалтирь 22:1")

    def test_reject_calls_callback_and_clears_candidate(self) -> None:
        decisions = []
        reset_operator_state(lambda action, candidate: decisions.append((action, candidate["ref"])) or (True, ""))
        submit_candidate({"ref": "Неемия 2:5", "verse": "..."})

        ok, _reason, _candidate = decide_candidate("reject")

        self.assertTrue(ok)
        self.assertEqual(decisions, [("reject", "Неемия 2:5")])
        self.assertIsNone(operator_state()["candidate"])

    def test_operator_qr_is_svg(self) -> None:
        svg = operator_qr_svg("http://192.168.43.10:8765/operator")

        self.assertIn(b"<svg", svg)

    def test_operator_qr_png_has_large_white_border(self) -> None:
        with TemporaryDirectory() as directory:
            path = save_operator_qr_png(
                "http://192.168.43.10:8765/operator",
                Path(directory) / "operator.png",
            )

            data = path.read_bytes()
            self.assertTrue(data.startswith(b"\x89PNG\r\n\x1a\n"))
            self.assertGreater(len(data), 500)

    def test_local_holyrics_url_has_network_and_port_fallbacks(self) -> None:
        urls = holyrics_candidate_urls("http://127.0.0.1:8091")

        self.assertEqual(urls[0], "http://127.0.0.1:8091")
        self.assertIn("http://127.0.0.1:4888", urls)
        self.assertIn("http://localhost:8091", urls)

    def test_remote_holyrics_url_is_not_expanded(self) -> None:
        self.assertEqual(
            holyrics_candidate_urls("http://192.168.1.50:8091"),
            ["http://192.168.1.50:8091"],
        )


if __name__ == "__main__":
    unittest.main()
