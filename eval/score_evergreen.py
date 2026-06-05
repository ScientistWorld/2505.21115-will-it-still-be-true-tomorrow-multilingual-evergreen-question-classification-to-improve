#!/usr/bin/env python3
"""Score EvergreenQA predictions without importing method code."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

LANGUAGES = ["Russian", "English", "French", "German", "Hebrew", "Arabic", "Chinese"]


def load_predictions(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    required = {"language", "label", "prediction"}
    missing = required - set(rows[0].keys() if rows else [])
    if missing:
        raise ValueError(f"{path} missing columns: {sorted(missing)}")
    return rows


def score_rows(rows: list[dict], metadata: dict) -> dict[str, float]:
    labels = [int(row["label"]) for row in rows]
    preds = [int(row["prediction"]) for row in rows]
    scores: dict[str, float] = {
        "weighted_f1": weighted_f1(labels, preds),
        "accuracy": accuracy(labels, preds),
        "model_params_M": float(metadata.get("model_params_M", 0.0)),
    }
    by_language: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_language[row["language"]].append(row)
    for language in LANGUAGES:
        lang_rows = by_language.get(language, [])
        if not lang_rows:
            continue
        lang_labels = [int(row["label"]) for row in lang_rows]
        lang_preds = [int(row["prediction"]) for row in lang_rows]
        scores[f"weighted_f1_{language}"] = weighted_f1(lang_labels, lang_preds)
    return scores


def accuracy(labels: list[int], preds: list[int]) -> float:
    return sum(int(y == p) for y, p in zip(labels, preds)) / len(labels)


def weighted_f1(labels: list[int], preds: list[int]) -> float:
    total = len(labels)
    score = 0.0
    for cls in sorted(set(labels)):
        tp = sum(1 for y, p in zip(labels, preds) if y == cls and p == cls)
        fp = sum(1 for y, p in zip(labels, preds) if y != cls and p == cls)
        fn = sum(1 for y, p in zip(labels, preds) if y == cls and p != cls)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        support = sum(1 for y in labels if y == cls)
        score += (support / total) * f1
    return score


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--method-name", required=True)
    parser.add_argument("--experiment", default="evergreenqa_multilingual_classification")
    parser.add_argument("--scores", type=Path, default=Path("scoring/scores.json"))
    args = parser.parse_args()

    metadata_path = args.predictions.parent / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    rows = load_predictions(args.predictions)
    method_scores = score_rows(rows, metadata)

    if args.scores.exists():
        scores = json.loads(args.scores.read_text(encoding="utf-8"))
    else:
        scores = {"experiments": {}}
    scores.setdefault("experiments", {}).setdefault(args.experiment, {}).setdefault("results", {})
    scores["experiments"][args.experiment]["results"][args.method_name] = method_scores
    args.scores.parent.mkdir(parents=True, exist_ok=True)
    args.scores.write_text(json.dumps(scores, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(method_scores, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
