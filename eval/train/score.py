#!/usr/bin/env python3
"""Score the visible EvergreenQA train evaluation slice."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


LANGUAGES = ["Russian", "English", "French", "German", "Hebrew", "Arabic", "Chinese"]
EXPERIMENT = "evergreenqa_multilingual_classification"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_gold(path: Path) -> dict[tuple[str, int], dict[str, str]]:
    rows = read_csv(path)
    required = {"source_pos", "language", "text", "label"}
    if rows and (missing := required - set(rows[0])):
        raise ValueError(f"{path} missing columns: {sorted(missing)}")
    gold: dict[tuple[str, int], dict[str, str]] = {}
    for row in rows:
        language = row["language"]
        key = (language, int(row["source_pos"]))
        if key in gold:
            raise ValueError(f"duplicate gold row for {key!r}")
        gold[key] = {"text": row["text"], "label": row["label"]}
    return gold


def load_predictions(path: Path, gold: dict[tuple[str, int], dict[str, str]]) -> list[dict[str, str]]:
    rows = read_csv(path)
    required = {"language", "text", "label", "prediction"}
    if rows and (missing := required - set(rows[0])):
        raise ValueError(f"{path} missing columns: {sorted(missing)}")

    by_key: dict[tuple[str, int], dict[str, str]] = {}
    language_counts: dict[str, int] = defaultdict(int)
    for row in rows:
        language = row["language"]
        key = (language, language_counts[language])
        language_counts[language] += 1
        if key not in gold:
            continue
        if key in by_key:
            raise ValueError(f"{path} has duplicate prediction for {key!r}")
        if row["text"] != gold[key]["text"]:
            raise ValueError(f"{path} text mismatch for {key!r}")
        if row["label"] != gold[key]["label"]:
            raise ValueError(f"{path} label mismatch for {key!r}")
        by_key[key] = row

    missing_keys = sorted(set(gold) - set(by_key), key=lambda item: (item[0], item[1]))
    if missing_keys:
        preview = ", ".join(f"{language}:{index}" for language, index in missing_keys[:3])
        raise ValueError(f"{path} missing {len(missing_keys)} split rows; examples: {preview}")
    return list(by_key.values())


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


def score_rows(rows: list[dict[str, str]], metadata: dict) -> dict[str, float]:
    labels = [int(row["label"]) for row in rows]
    preds = [int(row["prediction"]) for row in rows]
    scores: dict[str, float] = {
        "weighted_f1": weighted_f1(labels, preds),
        "accuracy": sum(int(y == p) for y, p in zip(labels, preds)) / len(labels),
        "model_params_M": float(metadata.get("model_params_M", 0.0)),
    }

    by_language: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_language[row["language"]].append(row)
    for language in LANGUAGES:
        lang_rows = by_language[language]
        labels = [int(row["label"]) for row in lang_rows]
        preds = [int(row["prediction"]) for row in lang_rows]
        scores[f"weighted_f1_{language}"] = weighted_f1(labels, preds)
    return scores


def reference_methods(path: Path) -> set[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return set(payload.get("experiments", {}).get(EXPERIMENT, {}).get("results", {}))


def discover_methods(outputs_dir: Path, checkpoints_dir: Path, existing_scores: Path | None, reference: Path) -> list[str]:
    methods = {
        path.parent.name
        for root in [outputs_dir, checkpoints_dir]
        if root.exists()
        for path in root.glob("*/predictions.csv")
    }
    if existing_scores and existing_scores.exists():
        payload = json.loads(existing_scores.read_text(encoding="utf-8"))
        results = payload.get("experiments", {}).get(EXPERIMENT, {}).get("results", {})
        methods.update(results)
    if reference.exists():
        methods &= reference_methods(reference)
    return sorted(methods)


def prediction_path(method: str, outputs_dir: Path, checkpoints_dir: Path) -> Path:
    candidates = [
        outputs_dir / method / "predictions.csv",
        checkpoints_dir / method / "predictions.csv",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"no predictions.csv found for {method!r}")


def score_method(method: str, outputs_dir: Path, checkpoints_dir: Path, gold: dict[tuple[str, int], dict[str, str]]) -> dict[str, float]:
    predictions = prediction_path(method, outputs_dir, checkpoints_dir)
    metadata_path = predictions.parent / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    return score_rows(load_predictions(predictions, gold), metadata)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--checkpoints-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--gold", type=Path, default=Path("eval/train/gold.csv"))
    parser.add_argument("--reference-scores", type=Path, default=Path("scoring/scores.json"))
    parser.add_argument("--reference", type=Path, default=Path("scoring/reference.json"))
    parser.add_argument("--scores", type=Path, default=Path("scoring/scores_train.json"))
    args = parser.parse_args()

    gold = load_gold(args.gold)
    results = {}
    for method in discover_methods(args.outputs_dir, args.checkpoints_dir, args.reference_scores, args.reference):
        results[method] = score_method(method, args.outputs_dir, args.checkpoints_dir, gold)

    payload = {"experiments": {EXPERIMENT: {"results": results}}}
    args.scores.parent.mkdir(parents=True, exist_ok=True)
    args.scores.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
