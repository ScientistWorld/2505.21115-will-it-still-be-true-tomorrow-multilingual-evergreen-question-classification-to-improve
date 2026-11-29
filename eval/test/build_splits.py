#!/usr/bin/env python3
"""Build the gym's evaluation inputs and gold labels from the released splits.

Provenance only: this is how the committed files were produced from the
released EverGreenQA dev and test splits (wide CSVs: one row per question, one
column per language, plus is_evergreen). It never runs at test time.

Every (question, language) pair becomes one row with an opaque random id, and
the rows are shuffled, so a row carries nothing that links it to the other
translations of the same question. A method must classify each question text
on its own; it cannot pool a question's seven translations.

Writes
  data/evergreenqa/test.csv  id, language, text                 (no labels)
  eval/test/gold.csv         id, question_id, language, label   (hidden)
  data/evergreenqa/dev.csv   id, language, text, is_evergreen    (visible)
  eval/train/gold.csv        id, question_id, language, label

Usage
  python eval/test/build_splits.py --raw-test released_test.csv --raw-dev released_dev.csv
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

LANGUAGES = ["Russian", "English", "French", "German", "Hebrew", "Arabic", "Chinese"]
ROOT = Path(__file__).resolve().parents[2]


def build(raw: Path, prefix: str, seed: int, inputs: Path, gold: Path, labelled_inputs: bool) -> None:
    with raw.open(newline="", encoding="utf-8") as handle:
        questions = list(csv.DictReader(handle))
    rng = random.Random(seed)
    rows = []
    for question_id, question in enumerate(questions):
        label = int(question["is_evergreen"])
        for language in LANGUAGES:
            rows.append({"question_id": question_id, "language": language, "text": question[language], "label": label})
    rng.shuffle(rows)
    used: set[str] = set()
    for row in rows:
        while True:
            token = f"{prefix}{rng.getrandbits(32):08x}"
            if token not in used:
                used.add(token)
                row["id"] = token
                break
    with inputs.open("w", newline="", encoding="utf-8") as handle:
        fields = ["id", "language", "text", *(["is_evergreen"] if labelled_inputs else [])]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            out = {"id": row["id"], "language": row["language"], "text": row["text"]}
            if labelled_inputs:
                out["is_evergreen"] = row["label"]
            writer.writerow(out)
    with gold.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "question_id", "language", "label"])
        writer.writeheader()
        for row in sorted(rows, key=lambda r: (r["question_id"], LANGUAGES.index(r["language"]))):
            writer.writerow({k: row[k] for k in ("id", "question_id", "language", "label")})
    print(f"{raw} -> {inputs} ({len(rows)} rows), {gold}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw-test", type=Path, required=True)
    parser.add_argument("--raw-dev", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261129)
    args = parser.parse_args()
    build(args.raw_test, "t", args.seed, ROOT / "data/evergreenqa/test.csv", ROOT / "eval/test/gold.csv", False)
    build(args.raw_dev, "d", args.seed + 1, ROOT / "data/evergreenqa/dev.csv", ROOT / "eval/train/gold.csv", True)


if __name__ == "__main__":
    main()
