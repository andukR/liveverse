#!/usr/bin/env python3
"""Train the Bible reference spaCy NER model from prepared DocBin files."""

from __future__ import annotations

import argparse
from pathlib import Path

from spacy.cli.train import train


CORE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = CORE_ROOT / "configs" / "spacy_ner.cfg"
DEFAULT_TRAIN = Path("artifacts") / "training" / "clean_v1" / "train.spacy"
DEFAULT_DEV = Path("artifacts") / "training" / "clean_v1" / "dev.spacy"
DEFAULT_OUTPUT = Path("artifacts") / "models" / "bible_ner_model_clean_v1"


def main() -> int:
    parser = argparse.ArgumentParser(description="Train spaCy NER model for Bible references.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--train", default=str(DEFAULT_TRAIN))
    parser.add_argument("--dev", default=str(DEFAULT_DEV))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--max-steps", type=int, help="Override training.max_steps for quick experiments.")
    parser.add_argument("--eval-frequency", type=int, help="Override training.eval_frequency.")
    args = parser.parse_args()

    overrides = {
        "paths.train": str(Path(args.train)),
        "paths.dev": str(Path(args.dev)),
    }
    if args.max_steps is not None:
        overrides["training.max_steps"] = args.max_steps
    if args.eval_frequency is not None:
        overrides["training.eval_frequency"] = args.eval_frequency

    train(
        Path(args.config),
        output_path=Path(args.output),
        overrides=overrides,
    )
    print(f"model={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
