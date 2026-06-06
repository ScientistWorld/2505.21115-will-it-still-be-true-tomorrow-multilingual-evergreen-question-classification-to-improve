#!/usr/bin/env python3
"""Majority-class baseline for EvergreenQA.

The paper reports a 0.637 baseline level in the main classifier table. On the
released split this corresponds to always predicting the majority evergreen
class, so scripts/baseline.sh scores this artifact under the paper-aligned
``random_baseline`` key while this file names the computation precisely.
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
    parser.add_argument("--test", type=Path, default=Path("data/evergreenqa/test.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/majority"))
    args = parser.parse_args()

    labels = []
    for path in [args.train, args.train_synth]:
        with path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                labels.append(int(row["is_evergreen"]))
    majority_label = Counter(labels).most_common(1)[0][0]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["language", "text", "label", "prediction", "prob_mutable", "prob_evergreen"],
        )
        writer.writeheader()
        with args.test.open(newline="", encoding="utf-8") as test_file:
            for row in csv.DictReader(test_file):
                label = int(row["is_evergreen"])
                for language in LANGUAGES:
                    writer.writerow(
                        {
                            "language": language,
                            "text": row[language],
                            "label": label,
                            "prediction": majority_label,
                            "prob_mutable": 1.0 if majority_label == 0 else 0.0,
                            "prob_evergreen": 1.0 if majority_label == 1 else 0.0,
                        }
                    )
    metadata = {
        "method": "majority_baseline",
        "model_params_M": 0.0,
        "majority_label": majority_label,
    }
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
