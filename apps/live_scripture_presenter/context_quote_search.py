"""Last-resort Bible lookup by the spoken text of a verse."""

from __future__ import annotations

import heapq
import re
from pathlib import Path

from bible_parser_core.parser import DEFAULT_BIBLE
from bible_parser_core.verse_text_search import load_bible_index, normalize_quote_text, score_quote_match


def context_quote_payload(
    texts: list[str],
    *,
    bible_path: Path = DEFAULT_BIBLE,
    context_chunks: int = 2,
    max_verse_window: int = 3,
    min_words: int = 7,
    min_score: float = 86.0,
) -> dict | None:
    """Return one confident verse-text match or ``None`` when the result is ambiguous."""
    selected = [text.strip() for text in texts[-context_chunks:] if text.strip()]
    if not selected:
        return None

    joined = " ".join(selected)
    normalized = normalize_quote_text(joined)
    tokens = normalized.split()
    if len(tokens) < min_words:
        return None

    stop_words = {
        "а", "без", "бы", "в", "во", "вот", "вы", "да", "для", "до", "же",
        "и", "из", "или", "к", "как", "ко", "мы", "на", "не", "но", "о", "об",
        "он", "она", "они", "от", "по", "с", "со", "то", "у", "что", "это", "я",
    }
    windows: list[str] = []
    seen_windows: set[str] = set()
    for source in [*selected, joined]:
        source_tokens = normalize_quote_text(source).split()
        if len(source_tokens) < min_words:
            continue
        width = min(30, len(source_tokens))
        starts = {0, max(0, len(source_tokens) - width)}
        starts.update(range(0, max(1, len(source_tokens) - min_words + 1), 6))
        for start in sorted(starts):
            window = " ".join(source_tokens[start : start + width])
            if len(window.split()) < min_words or window in seen_windows:
                continue
            seen_windows.add(window)
            windows.append(window)

    best_by_ref: dict[str, dict] = {}
    bible_index = load_bible_index(bible_path, max_window=max_verse_window)
    for window in windows:
        window_tokens = set(window.split()) - stop_words
        if len(window_tokens) < 4:
            continue
        shortlist: list[tuple[float, int, int, dict]] = []
        for position, item in enumerate(bible_index):
            candidate_tokens = item["tokens"] - stop_words
            common = len(window_tokens & candidate_tokens)
            required_common = max(4, min(7, len(window_tokens) // 2))
            if common < required_common:
                continue
            overlap = common / max(1, min(len(window_tokens), len(candidate_tokens)))
            entry = (overlap, common, position, item)
            if len(shortlist) < 60:
                heapq.heappush(shortlist, entry)
            elif entry[:3] > shortlist[0][:3]:
                heapq.heapreplace(shortlist, entry)

        for _overlap, _common, _position, item in shortlist:
            exact_fragment = item["norm"] in window
            score = 100.0 if exact_fragment else score_quote_match(window, item["norm"])
            if score < min_score:
                continue
            candidate = {
                "ref": item["ref"],
                "verse": item["text"],
                "source": "live_bible_ref_mvp:quote-context",
                "asr": joined,
                "detected_text": window,
                "quote_score": round(score, 1),
                "_exact_fragment": exact_fragment,
                "_matched_words": len(item["norm"].split()),
            }
            current = best_by_ref.get(item["ref"])
            candidate_rank = (
                int(candidate["_exact_fragment"]),
                candidate["quote_score"],
                candidate["_matched_words"],
            )
            current_rank = (
                int(current["_exact_fragment"]),
                current["quote_score"],
                current["_matched_words"],
            ) if current else (-1, -1.0, -1)
            if current is None or candidate_rank > current_rank:
                best_by_ref[item["ref"]] = candidate

    ranked = sorted(
        best_by_ref.values(),
        key=lambda item: (
            -int(item["_exact_fragment"]),
            -item["quote_score"],
            -item["_matched_words"],
        ),
    )
    if not ranked:
        return None
    best = ranked[0]
    second_score = ranked[1]["quote_score"] if len(ranked) > 1 else 0.0
    if best["quote_score"] < 94.0 and best["quote_score"] - second_score < 5.0:
        return None
    best.pop("_exact_fragment", None)
    best.pop("_matched_words", None)
    return best
