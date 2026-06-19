#!/usr/bin/env python3
"""Interactively promote and edit verified holdout cases."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

CORE_ROOT = Path(__file__).resolve().parents[1]
CORE_SRC = CORE_ROOT / "src"
TOOLS_DIR = Path(__file__).resolve().parent
EVAL_DATA_DIR = CORE_ROOT / "data" / "eval"
PROJECT_ROOT = CORE_ROOT.parents[1]
WINDOW_DIAGNOSE_TOOL = PROJECT_ROOT / "apps" / "live_scripture_presenter" / "tools" / "diagnose_replay_windows.py"

if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
if str(CORE_SRC) not in sys.path:
    sys.path.insert(0, str(CORE_SRC))

try:
    from autocompletion import book_completer
    from prompt_toolkit import prompt
except Exception:  # pragma: no cover - interactive convenience only
    book_completer = None
    prompt = None

from bible_parser_core.parser import parse_live_reference
from annotate_training_unified import (
    clean_pasted_span,
    find_next_unused_span,
    load_json_list,
    normalize_source_path,
    save_json_list,
)


DEFAULT_CANDIDATES = Path(".cache") / "live_case_replay" / "holdout_candidates.json"
DEFAULT_HOLDOUT = EVAL_DATA_DIR / "live_replay_holdout.json"
DEFAULT_MANUAL_TRAINING = EVAL_DATA_DIR / "spacy_train_manual.json"
DEFAULT_STATE = Path(".cache") / "live_case_replay" / "holdout_review_state.json"
DEFAULT_ERROR_ANALYSIS = Path(".cache") / "live_case_replay" / "replay_holdout_error_analysis.json"
REF_RE = re.compile(r"^\s*(.+?)\s+(\d+):(\d+)(?:-(\d+))?\s*$")


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_candidates(path: Path) -> list[dict[str, Any]]:
    data = load_json(path)
    if isinstance(data, dict) and isinstance(data.get("candidates"), list):
        return data["candidates"]
    if isinstance(data, list):
        return data
    raise ValueError(f"Expected holdout candidate report or JSON list: {path}")


def load_holdout(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"metadata": {}, "replay_cases": []}
    data = load_json(path)
    if not isinstance(data, dict) or not isinstance(data.get("replay_cases"), list):
        raise ValueError(f"Expected holdout JSON with replay_cases list: {path}")
    return data


def load_error_analysis_items(path: Path, categories: set[str] | None = None) -> dict[tuple[str, str, str], dict[str, Any]]:
    data = load_json(path)
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        raise ValueError(f"Expected replay error analysis JSON with items list: {path}")
    items = {}
    for item in data["items"]:
        if not isinstance(item, dict):
            continue
        if categories and str(item.get("category") or "") not in categories:
            continue
        items[case_location_key(item)] = item
    return items


def load_state(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"decisions": [], "last_position": 0}
    data = load_json(path)
    if not isinstance(data, dict) or not isinstance(data.get("decisions"), list):
        raise ValueError(f"Expected holdout review state with decisions list: {path}")
    data.setdefault("last_position", 0)
    return data


def file_signature(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()


def case_key(case: dict[str, Any]) -> tuple[str, str, str, str]:
    return (
        str(case.get("source") or ""),
        str(case.get("line") or ""),
        str(case.get("video_id") or ""),
        str(case.get("start") or ""),
    )


def case_location_key(case: dict[str, Any]) -> tuple[str, str, str]:
    return (
        str(case.get("source") or ""),
        str(case.get("line") or ""),
        str(case.get("video_id") or ""),
    )


def case_key_id(case: dict[str, Any]) -> str:
    return "|".join(case_key(case))


def save_decision(
    state_path: Path,
    state: dict[str, Any],
    candidate: dict[str, Any],
    position: int,
    action: str,
    expected_refs: list[str] | None = None,
    answer: str | None = None,
) -> None:
    state["last_position"] = position
    state["updated_at"] = datetime.now().isoformat(timespec="seconds")
    state["decisions"].append(
        {
            "position": position,
            "action": action,
            "key": case_key_id(candidate),
            "source": candidate.get("source"),
            "line": candidate.get("line"),
            "video_id": candidate.get("video_id"),
            "start": candidate.get("start"),
            "suggested_refs": candidate.get("suggested_refs") or [],
            "expected_refs": expected_refs or [],
            "answer": answer,
            "reviewed_at": datetime.now().isoformat(timespec="seconds"),
        }
    )
    write_json(state_path, state)


def save_edit_decision(
    state_path: Path,
    state: dict[str, Any],
    case: dict[str, Any],
    position: int,
    old_refs: list[str],
    new_refs: list[str],
    answer: str | None = None,
) -> None:
    state["last_edit_position"] = position
    state["updated_at"] = datetime.now().isoformat(timespec="seconds")
    state["decisions"].append(
        {
            "position": position,
            "action": "edited",
            "key": case_key_id(case),
            "source": case.get("source"),
            "line": case.get("line"),
            "video_id": case.get("video_id"),
            "start": case.get("start"),
            "old_expected_refs": old_refs,
            "expected_refs": new_refs,
            "answer": answer,
            "reviewed_at": datetime.now().isoformat(timespec="seconds"),
        }
    )
    write_json(state_path, state)


def save_offset_decision(
    state_path: Path,
    state: dict[str, Any],
    case: dict[str, Any],
    position: int,
    old_offset: float | None,
    new_offset: float | None,
    answer: str | None = None,
) -> None:
    state["last_edit_position"] = position
    state["updated_at"] = datetime.now().isoformat(timespec="seconds")
    state["decisions"].append(
        {
            "position": position,
            "action": "audio_offset_edited",
            "key": case_key_id(case),
            "source": case.get("source"),
            "line": case.get("line"),
            "video_id": case.get("video_id"),
            "start": case.get("start"),
            "old_audio_offset": old_offset,
            "audio_offset": new_offset,
            "answer": answer,
            "reviewed_at": datetime.now().isoformat(timespec="seconds"),
        }
    )
    write_json(state_path, state)


def save_edit_progress(
    state_path: Path,
    state: dict[str, Any],
    case: dict[str, Any],
    position: int,
    action: str,
    answer: str | None = None,
) -> None:
    state["last_edit_position"] = position
    state["updated_at"] = datetime.now().isoformat(timespec="seconds")
    state["decisions"].append(
        {
            "position": position,
            "action": action,
            "key": case_key_id(case),
            "source": case.get("source"),
            "line": case.get("line"),
            "video_id": case.get("video_id"),
            "start": case.get("start"),
            "expected_refs": case.get("expected_refs") or [],
            "answer": answer,
            "reviewed_at": datetime.now().isoformat(timespec="seconds"),
        }
    )
    write_json(state_path, state)


def parse_refs(value: str) -> list[str]:
    refs = []
    for raw in value.split(","):
        ref = raw.strip()
        if not ref:
            continue
        if ";" in ref:
            raise ValueError(f"Bad reference separator in {ref!r}. Use comma between references.")
        if not REF_RE.match(ref):
            raise ValueError(f"Bad reference format: {ref!r}. Use e.g. 'Иоанн 3:16' or 'Римлянам 8:28-30'.")
        parsed = parse_live_reference(ref)
        if parsed is None:
            raise ValueError(f"Unknown or ambiguous Bible reference: {ref!r}.")
        ref = parsed.ref
        refs.append(ref)
    return refs


def audio_offset_value(case: dict[str, Any]) -> float | None:
    value = case.get("audio_offset")
    if isinstance(value, int | float):
        return float(value)
    return None


def refresh_case_from_holdout(holdout_path: Path, case: dict[str, Any]) -> bool:
    fresh_holdout = load_holdout(holdout_path)
    key = case_key(case)
    for fresh_case in fresh_holdout["replay_cases"]:
        if case_key(fresh_case) == key:
            case.clear()
            case.update(fresh_case)
            return True
    return False


def run_window_diagnostics_for_case(
    args: argparse.Namespace,
    holdout_path: Path,
    case: dict[str, Any],
    *,
    full_audio: bool,
    offsets: str | None = None,
) -> int:
    if not WINDOW_DIAGNOSE_TOOL.exists():
        print(f"ошибка: не найден diagnostic tool: {WINDOW_DIAGNOSE_TOOL}")
        return 1
    env = os.environ.copy()
    current_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = "packages/bible_parser_core/src:apps"
    if current_pythonpath:
        env["PYTHONPATH"] = f"{env['PYTHONPATH']}{os.pathsep}{current_pythonpath}"
    command = [
        sys.executable,
        str(WINDOW_DIAGNOSE_TOOL),
        "--cases",
        str(holdout_path),
        "--error-analysis",
        str(args.error_analysis),
        "--source",
        str(case.get("source") or ""),
        "--line",
        str(case.get("line") or ""),
        "--video-id",
        str(case.get("video_id") or ""),
        "--limit",
        "1",
        f"--offsets={offsets or args.window_diagnose_offsets}",
        "--download",
        "--apply-audio-offset",
        "--keep-end-fixed",
        "--rerun-diagnosed",
    ]
    if full_audio:
        command.append("--download-full-audio")
        print("запускаю поиск границ текущего фрагмента с полным аудио...", flush=True)
    else:
        print("запускаю экономный поиск границ текущего фрагмента...", flush=True)
    completed = subprocess.run(command, cwd=PROJECT_ROOT, env=env, check=False)
    if completed.returncode == 0:
        refresh_case_from_holdout(holdout_path, case)
    return completed.returncode


def has_reference_cue_near_asr_end(analysis_item: dict[str, Any] | None) -> bool:
    if not analysis_item:
        return False
    text = re.sub(r"\s+", " ", str(analysis_item.get("asr_text") or "").lower()).strip()
    if len(text) < 40:
        return False
    tail_start = max(0, len(text) - 140)
    tail = text[tail_start:]
    cue_patterns = (
        r"\bглав[а-я]*\b",
        r"\bстих[а-я]*\b",
        r"\bпсал[а-я]*\b",
        r"\bпослани[а-я]*\b",
        r"\bевангели[а-я]*\b",
        r"\bкниг[а-я]*\b",
    )
    for pattern in cue_patterns:
        match = re.search(pattern, tail)
        if match and tail_start + match.start() >= int(len(text) * 0.65):
            return True
    return False


def play_segment(path_value: object) -> str:
    if not path_value:
        print("нет segment path для прослушивания")
        return "missing_segment"
    path = Path(str(path_value))
    if not path.exists():
        print(f"segment не найден: {path}")
        return "missing_segment"
    if not shutil.which("ffplay"):
        print("не найден ffplay")
        return "missing_player"
    subprocess.Popen(
        ["ffplay", "-nodisp", "-autoexit", str(path)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    print(f"звук: {path}")
    return "played"


def parse_offset_answer(value: str) -> tuple[str, float | None] | None:
    answer = value.strip()
    lower = answer.casefold()
    if lower in {"ос", "о 0", "offset 0", "offset-clear", "сброс", "сброс offset", "сброс сдвига"}:
        return ("clear", None)

    for prefix in ("о ", "offset ", "сдвиг "):
        if lower.startswith(prefix):
            raw_offset = answer[len(prefix) :].strip().replace(",", ".")
            try:
                offset = float(raw_offset)
            except ValueError as exc:
                raise ValueError("Bad audio offset. Use e.g. 'о -8' or 'о 8'.") from exc
            if offset == 0.0:
                return ("clear", None)
            return ("set", round(offset, 3))
    return None


def short_text(value: object, limit: int) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "..."


def candidate_to_holdout_case(candidate: dict[str, Any], expected_refs: list[str]) -> dict[str, Any]:
    return {
        "source": candidate.get("source"),
        "video_id": candidate.get("video_id"),
        "start": candidate.get("start"),
        "duration": 30.0,
        "expected_refs": expected_refs,
        "line": candidate.get("line"),
        "cluster_lines": candidate.get("cluster_lines") or [],
        "text": candidate.get("text"),
        "manual_review": {
            "reviewed_at": datetime.now().isoformat(timespec="seconds"),
            "source": "holdout_candidates",
            "suggested_refs": candidate.get("suggested_refs") or [],
        },
    }


def print_candidate(position: int, total: int, candidate: dict[str, Any], text_limit: int) -> None:
    print()
    print(f"[{position}/{total}] {candidate.get('source')}:{candidate.get('line')}")
    print(f"video={candidate.get('video_id')} start={candidate.get('start')}")
    print(f"suggested={', '.join(candidate.get('suggested_refs') or []) or '-'}")
    print(f"text: {short_text(candidate.get('text'), text_limit)}")


def print_holdout_case(
    position: int,
    total: int,
    case: dict[str, Any],
    text_limit: int,
    analysis_item: dict[str, Any] | None = None,
) -> None:
    print()
    print(f"[{position}/{total}] {case.get('source')}:{case.get('line')}")
    print(f"video={case.get('video_id')} start={case.get('start')}")
    offset = audio_offset_value(case)
    print(f"audio_offset={offset if offset is not None else '-'}")
    print(f"expected={', '.join(case.get('expected_refs') or []) or '-'}")
    if analysis_item:
        print(f"category={analysis_item.get('category') or '-'} status={analysis_item.get('status') or '-'}")
        print(f"detected={', '.join(analysis_item.get('detected_refs') or []) or '-'}")
        print(f"extra_refs={', '.join(analysis_item.get('extra_refs') or []) or '-'}")
        print(f"segment={analysis_item.get('segment') or '-'}")
        print(f"asr: {short_text(analysis_item.get('asr_text'), text_limit)}")
    manual_review = case.get("manual_review") if isinstance(case.get("manual_review"), dict) else {}
    print(f"suggested={', '.join(manual_review.get('suggested_refs') or []) or '-'}")
    print(f"transcript text: {short_text(case.get('text'), text_limit)}")


def prompt_answer(message: str) -> str:
    if sys.stdin.isatty() and prompt is not None and book_completer is not None:
        return prompt(message, completer=book_completer).strip()
    return input(message).strip()


def prompt_refs(default_refs: list[str], message: str) -> tuple[list[str] | None, str]:
    default = ", ".join(default_refs)
    answer = prompt_answer(message)
    refs = parse_refs(default if not answer else answer)
    return refs, answer


def maybe_edit_saved_case(
    holdout_path: Path,
    holdout: dict[str, Any],
    case: dict[str, Any],
    state_path: Path,
    state: dict[str, Any],
    position: int,
) -> None:
    while True:
        answer = prompt_answer("Enter=дальше, и=исправить refs, у=удалить эту запись: ")
        lower = answer.lower()
        if not lower:
            return
        if lower in {"и", "исправить", "e", "edit"}:
            old_refs = [str(ref) for ref in case.get("expected_refs") or []]
            try:
                new_refs, raw_answer = prompt_refs(
                    old_refs,
                    f"refs [{', '.join(old_refs)}]: ",
                )
            except ValueError as exc:
                print(f"ошибка: {exc}")
                continue
            if not new_refs:
                print("ошибка: refs не могут быть пустыми")
                continue
            case["expected_refs"] = new_refs
            manual_review = case.setdefault("manual_review", {})
            if isinstance(manual_review, dict):
                manual_review["corrected_at"] = datetime.now().isoformat(timespec="seconds")
            write_json(holdout_path, holdout)
            save_edit_decision(state_path, state, case, position, old_refs, new_refs, raw_answer)
            print(f"updated: {', '.join(new_refs)}")
            continue
        if lower in {"у", "удалить", "d", "delete"}:
            try:
                holdout["replay_cases"].remove(case)
            except ValueError:
                pass
            write_json(holdout_path, holdout)
            save_decision(state_path, state, case, position, "deleted_after_accept", answer=answer)
            print("deleted")
            return
        print("не понял ввод")


def prompt_single_ref(default_ref: str, message: str) -> tuple[str | None, str]:
    answer = prompt_answer(message)
    refs = parse_refs(default_ref if not answer else answer)
    if len(refs) != 1:
        raise ValueError("нужна ровно одна ссылка для участка")
    return refs[0], answer


def replace_training_item_for_case(records: list[dict[str, Any]], item: dict[str, Any]) -> tuple[list[dict[str, Any]], bool]:
    source = normalize_source_path(item.get("source"))
    line = item.get("line")
    replaced = False
    kept = []
    for old in records:
        if normalize_source_path(old.get("source")) == source and old.get("line") == line:
            replaced = True
            continue
        kept.append(old)
    kept.append(item)
    return kept, replaced


def add_ner_training_case(
    manual_path: Path,
    case: dict[str, Any],
    analysis_item: dict[str, Any] | None,
    position: int,
    text_limit: int,
) -> bool:
    text = str((analysis_item or {}).get("asr_text") or case.get("text") or "").strip()
    if not text:
        print("ошибка: нет текста для примера обучения")
        return False

    expected_refs = [str(ref) for ref in case.get("expected_refs") or []]
    default_ref = expected_refs[0] if expected_refs else ""
    if not default_ref:
        print("ошибка: у case нет expected_refs")
        return False

    print()
    print("Пример для обучения NER")
    print(f"source={case.get('source')} line={case.get('line')}")
    print(f"text: {short_text(text, text_limit)}")

    while True:
        try:
            ref, _raw_answer = prompt_single_ref(default_ref, f"Основная ссылка [{default_ref}]: ")
        except ValueError as exc:
            print(f"ошибка: {exc}")
            continue
        if ref:
            break

    while True:
        count_raw = prompt_answer("Сколько участков BIBLE_REF? 1-12, о=отмена: ").lower()
        if count_raw in {"о", "отмена", "c", "cancel"}:
            print("отмена")
            return False
        try:
            span_count = int(count_raw)
        except ValueError:
            print("ошибка: введите число")
            continue
        if 1 <= span_count <= 12:
            break
        print("ошибка: введите число от 1 до 12")

    entities = []
    span_refs = []
    for span_index in range(span_count):
        span_ref = ref
        if span_count > 1:
            while True:
                span_ref_raw = prompt_answer(f"Ссылка участка {span_index + 1} [{ref}], о=пропустить: ")
                if span_ref_raw.lower() in {"о", "отмена", "skip", "s"}:
                    print(f"участок {span_index + 1} пропущен")
                    span_ref = ""
                    break
                try:
                    parsed_span_refs = parse_refs(ref if not span_ref_raw else span_ref_raw)
                except ValueError as exc:
                    print(f"ошибка: {exc}")
                    continue
                if len(parsed_span_refs) != 1:
                    print("ошибка: нужна ровно одна ссылка для участка")
                    continue
                span_ref = parsed_span_refs[0]
                break
            if not span_ref:
                continue

        while True:
            selected = clean_pasted_span(prompt_answer(f"Текст участка {span_index + 1}, о=пропустить: "))
            if selected.lower() in {"о", "отмена", "skip", "s"}:
                print(f"участок {span_index + 1} пропущен")
                break
            start = find_next_unused_span(text, selected, entities)
            if start == -1:
                print(f"ошибка: текст не найден: {selected}")
                continue
            end = start + len(selected)
            entities.append([start, end, "BIBLE_REF"])
            span_refs.append({"start": start, "end": end, "label": "BIBLE_REF", "ref": span_ref, "text": selected})
            break

    if not entities:
        print("пример обучения не сохранён: нет участков")
        return False

    item = {
        "text": text,
        "entities": entities,
        "ref": ref,
        "span_refs": span_refs,
        "source": case.get("source"),
        "line": case.get("line"),
        "video_id": case.get("video_id"),
        "start": case.get("start"),
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "source_tool": "review_holdout_candidates.py",
        "replay_category": (analysis_item or {}).get("category"),
        "replay_expected_refs": case.get("expected_refs") or [],
        "replay_detected_refs": (analysis_item or {}).get("detected_refs") or [],
        "replay_segment": (analysis_item or {}).get("segment"),
        "holdout_position": position,
    }

    confirm = prompt_answer("Сохранить пример обучения? Ввод да / н нет: ").lower()
    if confirm in {"н", "нет", "n", "no"}:
        print("отмена")
        return False

    records = load_json_list(manual_path)
    records, replaced = replace_training_item_for_case(records, item)
    save_json_list(manual_path, records)
    print("пример обучения сохранён" + (" с заменой старой записи" if replaced else ""))
    return True


def parse_existing_case_command(answer: str) -> tuple[str, int] | None:
    match = re.match(r"^\s*(и|исправить|e|edit|у|удалить|d|delete)\s+(\d+)\s*$", answer, flags=re.IGNORECASE)
    if not match:
        return None
    raw_action = match.group(1).lower()
    action = "delete" if raw_action in {"у", "удалить", "d", "delete"} else "edit"
    return action, int(match.group(2))


def edit_existing_case_by_position(
    holdout_path: Path,
    holdout: dict[str, Any],
    state_path: Path,
    state: dict[str, Any],
    position: int,
    action: str,
    text_limit: int,
) -> bool:
    cases = holdout["replay_cases"]
    if position < 1 or position > len(cases):
        print(f"ошибка: нет holdout case #{position}; всего {len(cases)}")
        return False
    case = cases[position - 1]
    print_holdout_case(position, len(cases), case, text_limit)

    if action == "delete":
        answer = prompt_answer("Удалить эту запись? да=удалить, Enter=отмена: ")
        if answer.lower() not in {"да", "д", "yes", "y"}:
            print("отмена")
            return False
        removed = cases.pop(position - 1)
        write_json(holdout_path, holdout)
        save_decision(state_path, state, removed, position, "deleted_existing", answer=answer)
        print("deleted")
        return True

    old_refs = [str(ref) for ref in case.get("expected_refs") or []]
    while True:
        try:
            new_refs, raw_answer = prompt_refs(
                old_refs,
                f"refs [{', '.join(old_refs)}]: ",
            )
        except ValueError as exc:
            print(f"ошибка: {exc}")
            continue
        if not new_refs:
            print("ошибка: refs не могут быть пустыми")
            continue
        break
    case["expected_refs"] = new_refs
    manual_review = case.setdefault("manual_review", {})
    if isinstance(manual_review, dict):
        manual_review["corrected_at"] = datetime.now().isoformat(timespec="seconds")
    write_json(holdout_path, holdout)
    save_edit_decision(state_path, state, case, position, old_refs, new_refs, raw_answer)
    print(f"updated: {', '.join(new_refs)}")
    return True


def review(args: argparse.Namespace) -> int:
    candidates = load_candidates(Path(args.candidates))
    holdout_path = Path(args.holdout)
    state_path = Path(args.state)
    holdout = load_holdout(holdout_path)
    state = load_state(state_path)
    existing = {case_key(case) for case in holdout["replay_cases"]}
    skipped = {
        str(decision.get("key"))
        for decision in state["decisions"]
        if decision.get("action") in {"skipped", "rejected_empty"}
    }
    added = 0

    start = max(0, args.start - 1)
    selected = candidates[start:]
    if args.limit:
        selected = selected[: args.limit]

    reviewable_seen = False
    for offset, candidate in enumerate(selected, start=start + 1):
        if case_key(candidate) in existing:
            continue
        if not args.include_skipped and case_key_id(candidate) in skipped:
            continue
        reviewable_seen = True
        print_candidate(offset, len(candidates), candidate, args.text_limit)
        if args.list_only:
            continue

        suggested = candidate.get("suggested_refs") or []
        default = ", ".join(suggested)
        message = (
            "Enter=принять suggested, refs=заменить, п=пропустить, нц=нет цитаты, "
            "и N/у N=исправить/удалить уже добавленный holdout #N, в=выйти: "
        )
        while True:
            answer = prompt_answer(message)
            if answer.lower() in {"в", "выход", "q", "quit", "й"}:
                state["last_position"] = offset
                state["updated_at"] = datetime.now().isoformat(timespec="seconds")
                write_json(state_path, state)
                print(f"added={added}")
                print(f"holdout={holdout_path}")
                print(f"state={state_path}")
                return 0
            if answer.lower() in {"п", "пропустить", "s", "skip"}:
                save_decision(state_path, state, candidate, offset, "skipped", answer=answer)
                skipped.add(case_key_id(candidate))
                expected_refs = []
                break
            if answer.lower() in {"нц", "нет цитаты", "нет", "empty", "reject"}:
                save_decision(state_path, state, candidate, offset, "rejected_empty", answer=answer)
                skipped.add(case_key_id(candidate))
                print("отклонено: нет кода цитаты и нет текста цитаты")
                expected_refs = []
                break

            existing_case_command = parse_existing_case_command(answer)
            if existing_case_command is not None:
                action, case_position = existing_case_command
                action_text = "удалить" if action == "delete" else "исправить"
                confirm = prompt_answer(
                    f"Это команда '{action_text}' для уже добавленного holdout case #{case_position}, "
                    "не для текущего кандидата. Продолжить? да=продолжить, Enter=отмена: "
                )
                if confirm.lower() not in {"да", "д", "yes", "y"}:
                    print("отмена")
                    continue
                changed_existing = edit_existing_case_by_position(
                    holdout_path,
                    holdout,
                    state_path,
                    state,
                    case_position,
                    action,
                    args.text_limit,
                )
                if changed_existing:
                    existing = {case_key(case) for case in holdout["replay_cases"]}
                continue

            try:
                expected_refs = parse_refs(default if not answer else answer)
            except ValueError as exc:
                print(f"ошибка: {exc}")
                continue
            if not expected_refs:
                print("ошибка: нет expected refs")
                continue
            break
        if not expected_refs:
            continue

        case = candidate_to_holdout_case(candidate, expected_refs)
        holdout["replay_cases"].append(case)
        existing.add(case_key(case))
        added += 1
        write_json(holdout_path, holdout)
        save_decision(state_path, state, candidate, offset, "accepted", expected_refs=expected_refs, answer=answer)
        print(f"added: {', '.join(expected_refs)}")
        maybe_edit_saved_case(holdout_path, holdout, case, state_path, state, offset)

    if not reviewable_seen:
        print("new_reviewable_candidates=0")
        print("Все candidates уже есть в holdout или ранее были пропущены.")
        print(
            "Чтобы пересмотреть пропущенные: make holdout-candidates HOLDOUT_CANDIDATES_ARGS=--no-exclude-skipped "
            "&& make holdout-review HOLDOUT_REVIEW_ARGS=--include-skipped"
        )
    print(f"added={added}")
    print(f"holdout={holdout_path}")
    print(f"state={state_path}")
    return 0


def edit_existing(args: argparse.Namespace) -> int:
    holdout_path = Path(args.holdout)
    state_path = Path(args.state)
    holdout = load_holdout(holdout_path)
    state = load_state(state_path)
    cases = holdout["replay_cases"]
    error_items = None
    current_error_signature = None
    if args.only_error_analysis:
        error_analysis_path = Path(args.error_analysis)
        current_error_signature = file_signature(error_analysis_path)
        categories = {category.strip() for category in args.error_category.split(",") if category.strip()}
        error_items = load_error_analysis_items(error_analysis_path, categories or None)
        state["last_error_analysis_signature"] = current_error_signature
    changed = 0
    previous_selected_item: tuple[int, dict[str, Any]] | None = None

    start_position = args.start
    if args.resume_edit_position:
        last_position = int(state.get("last_edit_position") or 0)
        last_signature = str(state.get("last_error_analysis_signature") or "")
        if current_error_signature is not None and last_signature != current_error_signature:
            print("resume disabled: replay error analysis changed, starting from the first current error")
        elif last_position >= start_position:
            start_position = last_position + 1
            print(f"resume_from_position={start_position}")
    start = max(0, start_position - 1)
    selected = list(enumerate(cases[start:], start=start + 1))
    if error_items is not None:
        selected = [(position, case) for position, case in selected if case_location_key(case) in error_items]
    if args.limit:
        selected = selected[: args.limit]
    if not selected and args.resume_edit_position and error_items is not None and start_position > args.start:
        print("resume position is after current error items; restarting current error review from the first error")
        start_position = args.start
        start = max(0, start_position - 1)
        selected = list(enumerate(cases[start:], start=start + 1))
        selected = [(position, case) for position, case in selected if case_location_key(case) in error_items]
        if args.limit:
            selected = selected[: args.limit]

    for position, case in selected:
        analysis_item = error_items.get(case_location_key(case)) if error_items is not None else None
        print_holdout_case(position, len(cases), case, args.text_limit, analysis_item)
        if args.list_only:
            continue
        current_refs = [str(ref) for ref in case.get("expected_refs") or []]
        message = (
            "Enter=оставить, refs=заменить, +=добавить refs, зв=прослушать, "
            "гр=найти границы, грэт=границы экономно, об=в обучение NER, "
            "рпр=редактировать предыдущую разметку, о N=сдвиг аудио, ос=сброс сдвига, п=пропустить, в=выйти: "
        )
        advance_without_ref_change = False
        while True:
            answer = prompt_answer(message)
            lower = answer.lower()
            if lower in {"в", "выход", "q", "quit", "й"}:
                state["last_edit_position"] = position
                state["updated_at"] = datetime.now().isoformat(timespec="seconds")
                write_json(state_path, state)
                print(f"changed={changed}")
                print(f"holdout={holdout_path}")
                print(f"state={state_path}")
                return 0
            if not answer or lower in {"п", "пропустить", "s", "skip"}:
                save_edit_progress(
                    state_path,
                    state,
                    case,
                    position,
                    "kept" if not answer else "skipped_edit",
                    answer=answer,
                )
                previous_selected_item = (position, case)
                advance_without_ref_change = True
                break
            if lower in {"зв", "слушать"}:
                if analysis_item is None:
                    print("прослушивание доступно в режиме --only-error-analysis после replay/analyze")
                else:
                    play_segment(analysis_item.get("segment"))
                continue
            if lower in {"об", "обучить", "training", "ner"}:
                if add_ner_training_case(Path(args.manual_training), case, analysis_item, position, args.text_limit):
                    save_edit_progress(state_path, state, case, position, "ner_training_added", answer=answer)
                continue
            if lower in {"рпр", "редактировать предыдущую разметку", "предыдущую", "prev", "previous"}:
                if previous_selected_item is None:
                    print("предыдущей разметки нет")
                    continue
                previous_position, previous_case = previous_selected_item
                changed_previous = edit_existing_case_by_position(
                    holdout_path,
                    holdout,
                    state_path,
                    state,
                    previous_position,
                    "edit",
                    args.text_limit,
                )
                if changed_previous:
                    changed += 1
                continue
            if lower in {"гр", "границы", "offsets", "диаг", "грэт", "границы экономно", "экономно"}:
                old_offset = audio_offset_value(case)
                offsets = None
                if has_reference_cue_near_asr_end(analysis_item):
                    offsets = args.window_diagnose_tail_offsets
                    print(
                        "похоже, ссылка находится ближе к концу ASR; "
                        f"пробую сначала положительные сдвиги: {offsets}",
                        flush=True,
                    )
                return_code = run_window_diagnostics_for_case(
                    args,
                    holdout_path,
                    case,
                    full_audio=lower not in {"грэт", "границы экономно", "экономно"},
                    offsets=offsets,
                )
                if return_code != 0:
                    print(f"поиск границ завершился с ошибкой: {return_code}")
                    continue
                new_offset = audio_offset_value(case)
                if old_offset != new_offset:
                    changed += 1
                save_edit_progress(state_path, state, case, position, "window_diagnosed", answer=answer)
                print(f"audio_offset={new_offset if new_offset is not None else '-'}")
                continue

            try:
                offset_action = parse_offset_answer(answer)
            except ValueError as exc:
                print(f"ошибка: {exc}")
                continue
            if offset_action is not None:
                action, new_offset = offset_action
                old_offset = audio_offset_value(case)
                if action == "clear":
                    case.pop("audio_offset", None)
                else:
                    case["audio_offset"] = new_offset
                manual_review = case.setdefault("manual_review", {})
                if isinstance(manual_review, dict):
                    manual_review["audio_offset_corrected_at"] = datetime.now().isoformat(timespec="seconds")
                write_json(holdout_path, holdout)
                save_offset_decision(state_path, state, case, position, old_offset, new_offset, answer)
                changed += 1
                print(f"audio_offset={new_offset if new_offset is not None else '-'}")
                previous_selected_item = (position, case)
                advance_without_ref_change = True
                break

            old_refs = list(current_refs)
            try:
                if answer.startswith("+"):
                    additions = parse_refs(answer[1:])
                    new_refs = current_refs + [ref for ref in additions if ref not in current_refs]
                else:
                    new_refs = parse_refs(answer)
            except ValueError as exc:
                print(f"ошибка: {exc}")
                continue
            if not new_refs:
                print("ошибка: refs не могут быть пустыми")
                continue
            break

        if advance_without_ref_change:
            continue

        case["expected_refs"] = new_refs
        manual_review = case.setdefault("manual_review", {})
        if isinstance(manual_review, dict):
            manual_review["corrected_at"] = datetime.now().isoformat(timespec="seconds")
        write_json(holdout_path, holdout)
        save_edit_decision(state_path, state, case, position, old_refs, new_refs, answer)
        changed += 1
        print(f"updated: {', '.join(new_refs)}")
        previous_selected_item = (position, case)
        continue

    print(f"changed={changed}")
    print(f"holdout={holdout_path}")
    print(f"state={state_path}")
    return 0


def edit_single_existing_case(args: argparse.Namespace, position: int, action: str) -> int:
    holdout_path = Path(args.holdout)
    state_path = Path(args.state)
    holdout = load_holdout(holdout_path)
    state = load_state(state_path)
    changed = edit_existing_case_by_position(
        holdout_path,
        holdout,
        state_path,
        state,
        position,
        action,
        args.text_limit,
    )
    print(f"changed={1 if changed else 0}")
    print(f"holdout={holdout_path}")
    print(f"state={state_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Review holdout candidates and append verified cases.")
    parser.add_argument("--candidates", default=str(DEFAULT_CANDIDATES))
    parser.add_argument("--holdout", default=str(DEFAULT_HOLDOUT))
    parser.add_argument("--state", default=str(DEFAULT_STATE))
    parser.add_argument("--manual-training", default=str(DEFAULT_MANUAL_TRAINING), help="Manual spaCy NER training JSON.")
    parser.add_argument("--start", type=int, default=1, help="1-based candidate position to start from.")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--text-limit", type=int, default=900)
    parser.add_argument("--list-only", action="store_true", help="Print candidates without modifying holdout JSON.")
    parser.add_argument("--include-skipped", action="store_true", help="Show candidates previously skipped in this review state.")
    parser.add_argument("--edit-existing", action="store_true", help="Review and edit cases already in holdout JSON.")
    parser.add_argument("--only-error-analysis", action="store_true", help="With --edit-existing, show only cases from replay error analysis.")
    parser.add_argument("--resume-edit-position", action="store_true", help="Resume edit-existing mode after last saved edit position.")
    parser.add_argument("--error-analysis", default=str(DEFAULT_ERROR_ANALYSIS), help="Replay error analysis JSON.")
    parser.add_argument("--error-category", default="", help="Comma-separated error categories to include.")
    parser.add_argument("--window-diagnose-offsets", default="-12,-8,-4,0,4,8,12", help="Offsets for гр/границы diagnostics.")
    parser.add_argument(
        "--window-diagnose-tail-offsets",
        default="12,8,6,4,0,-4,-8,-12",
        help="Offsets for гр/грэт when ASR text has a reference-like cue near the end.",
    )
    parser.add_argument("--edit-case", type=int, default=0, help="Edit one existing holdout case by 1-based position.")
    parser.add_argument("--delete-case", type=int, default=0, help="Delete one existing holdout case by 1-based position.")
    args = parser.parse_args()
    if args.edit_case and args.delete_case:
        parser.error("--edit-case and --delete-case are mutually exclusive")
    if args.edit_case:
        return edit_single_existing_case(args, args.edit_case, "edit")
    if args.delete_case:
        return edit_single_existing_case(args, args.delete_case, "delete")
    if args.edit_existing:
        return edit_existing(args)
    return review(args)


if __name__ == "__main__":
    raise SystemExit(main())
