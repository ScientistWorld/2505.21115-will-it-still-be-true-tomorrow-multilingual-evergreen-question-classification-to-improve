#!/usr/bin/env python3
"""Majority-class baseline for EverGreenQA.

The paper reports a 0.637 "random baseline" weighted F1 on the test split. On
the released data this is exactly the level of always predicting the majority
class of the training data (evergreen), so this script implements that
predictor. It reads only training labels and writes predictions for the dev
and the unlabelled test split in the evaluator's contract.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


LANGUAGES = ["Russian", "English", "French", "German", "Hebrew", "Arabic", "Chinese"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=Path("data/evergreenqa/train.csv"))
    parser.add_argument("--train-synth", type=Path, default=Path("data/evergreenqa/train_synth.csv"))
    parser.add_argument("--dev", type=Path, default=Path("data/evergreenqa/dev.csv"))
    parser.add_argument("--test", type=Path, default=Path("data/evergreenqa/test.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/majority_baseline"))
    args = parser.parse_args()

    labels = []
    for path in [args.train, args.train_synth]:
        with path.open(newline="", encoding="utf-8") as f:
            labels.extend(int(row["is_evergreen"]) for row in csv.DictReader(f))
    majority_label = Counter(labels).most_common(1)[0][0]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "question_id", "language", "prediction"])
        writer.writeheader()
        for split, path in [("dev", args.dev), ("test", args.test)]:
            with path.open(newline="", encoding="utf-8") as split_file:
                for row in csv.DictReader(split_file):
                    for language in LANGUAGES:
                        writer.writerow(
                            {
                                "split": split,
                                "question_id": int(row["question_id"]),
                                "language": language,
                                "prediction": majority_label,
                            }
                        )
    metadata = {"method": "majority_baseline", "model_params_M": 0.0, "majority_label": majority_label}
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
