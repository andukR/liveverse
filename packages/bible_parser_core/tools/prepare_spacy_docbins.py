#!/usr/bin/env python3
"""Convert clean JSON NER annotations to spaCy DocBin train/dev files."""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import spacy
from spacy.tokens import DocBin


CORE_ROOT = Path(__file__).resolve().parents[1]
EVAL_DATA_DIR = CORE_ROOT / "data" / "eval"

DEFAULT_INPUT = EVAL_DATA_DIR / "spacy_train_clean.json"
DEFAULT_OUTPUT_DIR = Path("artifacts") / "training" / "clean_v1"
DEFAULT_TRAIN = DEFAULT_OUTPUT_DIR / "train.spacy"
DEFAULT_DEV = DEFAULT_OUTPUT_DIR / "dev.spacy"
DEFAULT_META = DEFAULT_OUTPUT_DIR / "docbin_report.json"


def load_json_list(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a JSON list")
    return data


def source_key(item: dict[str, Any]) -> str:
    source = item.get("source")
    if isinstance(source, str) and source:
        return Path(source).name
    return f"no-source:{hash(str(item.get('text') or ''))}"


def grouped_train_dev_split(
    data: list[dict[str, Any]],
    dev_ratio: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str], list[str]]:
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in data:
        by_source[source_key(item)].append(item)

    sources = sorted(by_source)
    random.Random(seed).shuffle(sources)

    target_dev = max(1, round(len(data) * dev_ratio)) if data else 0
    dev_sources = []
    dev_count = 0
    for source in sources:
        if dev_count >= target_dev and dev_sources:
            break
        dev_sources.append(source)
        dev_count += len(by_source[source])

    dev_source_set = set(dev_sources)
    train_sources = [source for source in sources if source not in dev_source_set]
    train = [item for source in train_sources for item in by_source[source]]
    dev = [item for source in dev_sources for item in by_source[source]]
    return train, dev, train_sources, dev_sources


def entity_errors(item: dict[str, Any]) -> list[str]:
    text = str(item.get("text") or "")
    errors = []
    for entity in item.get("entities") or []:
        if not isinstance(entity, list) or len(entity) != 3:
            errors.append("bad_shape")
            continue
        start, end, label = entity
        if label != "BIBLE_REF":
            errors.append("bad_label")
        if not (isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= len(text)):
            errors.append("bad_bounds")
    return errors


def create_doc_bin(nlp, data: list[dict[str, Any]], alignment_mode: str) -> tuple[DocBin, Counter[str], Counter[str]]:
    doc_bin = DocBin()
    skipped: Counter[str] = Counter()
    labels: Counter[str] = Counter()

    for item in data:
        text = str(item.get("text") or "")
        if not text.strip():
            skipped["empty_text"] += 1
            continue
        if entity_errors(item):
            skipped.update(entity_errors(item))
            continue

        doc = nlp.make_doc(text)
        ents = []
        for start, end, label in item.get("entities") or []:
            span = doc.char_span(start, end, label=label, alignment_mode=alignment_mode)
            if span is None:
                skipped["unaligned_span"] += 1
                continue
            if any(span.start < old.end and span.end > old.start for old in ents):
                skipped["overlapping_span"] += 1
                continue
            ents.append(span)
            labels[label] += 1
        doc.ents = ents
        doc_bin.add(doc)
    return doc_bin, skipped, labels


def render_report(
    input_path: Path,
    train: list[dict[str, Any]],
    dev: list[dict[str, Any]],
    train_sources: list[str],
    dev_sources: list[str],
    train_skipped: Counter[str],
    dev_skipped: Counter[str],
    train_labels: Counter[str],
    dev_labels: Counter[str],
    args: argparse.Namespace,
) -> dict[str, Any]:
    return {
        "input": str(input_path),
        "train_path": str(args.train_output),
        "dev_path": str(args.dev_output),
        "dev_ratio": args.dev_ratio,
        "seed": args.seed,
        "alignment_mode": args.alignment_mode,
        "summary": {
            "train_records": len(train),
            "dev_records": len(dev),
            "train_sources": len(train_sources),
            "dev_sources": len(dev_sources),
            "train_entities": sum(train_labels.values()),
            "dev_entities": sum(dev_labels.values()),
            "train_negative_records": sum(1 for item in train if not item.get("entities")),
            "dev_negative_records": sum(1 for item in dev if not item.get("entities")),
        },
        "train_labels": dict(train_labels),
        "dev_labels": dict(dev_labels),
        "skipped": {
            "train": dict(train_skipped),
            "dev": dict(dev_skipped),
        },
        "sources": {
            "train": train_sources,
            "dev": dev_sources,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert clean JSON annotations to spaCy DocBin files.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--train-output", default=str(DEFAULT_TRAIN))
    parser.add_argument("--dev-output", default=str(DEFAULT_DEV))
    parser.add_argument("--meta-output", default=str(DEFAULT_META))
    parser.add_argument("--dev-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--alignment-mode", choices=["strict", "contract", "expand"], default="expand")
    args = parser.parse_args()

    input_path = Path(args.input)
    data = load_json_list(input_path)
    train, dev, train_sources, dev_sources = grouped_train_dev_split(data, args.dev_ratio, args.seed)
    nlp = spacy.blank("ru")

    train_doc_bin, train_skipped, train_labels = create_doc_bin(nlp, train, args.alignment_mode)
    dev_doc_bin, dev_skipped, dev_labels = create_doc_bin(nlp, dev, args.alignment_mode)

    train_output = Path(args.train_output)
    dev_output = Path(args.dev_output)
    meta_output = Path(args.meta_output)
    train_output.parent.mkdir(parents=True, exist_ok=True)
    dev_output.parent.mkdir(parents=True, exist_ok=True)
    meta_output.parent.mkdir(parents=True, exist_ok=True)

    train_doc_bin.to_disk(train_output)
    dev_doc_bin.to_disk(dev_output)
    report = render_report(
        input_path,
        train,
        dev,
        train_sources,
        dev_sources,
        train_skipped,
        dev_skipped,
        train_labels,
        dev_labels,
        args,
    )
    meta_output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = report["summary"]
    for key, value in summary.items():
        print(f"{key}={value}")
    print(f"train={train_output}")
    print(f"dev={dev_output}")
    print(f"meta={meta_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
