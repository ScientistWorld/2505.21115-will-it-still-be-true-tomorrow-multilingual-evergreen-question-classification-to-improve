#!/usr/bin/env python3
"""Score every method on disk on the hidden EverGreenQA test split.

Prediction contract (the visible-slice scorer in eval/train/ reads the same
files, but the rows with split == "dev"):

  outputs/<method>/predictions.csv   (or checkpoints/<method>/predictions.csv)
      columns : split, id, prediction            (extra columns are ignored)
      rows    : one per row of data/evergreenqa/test.csv, with split == "test"
                and that row's id; rows of other splits are ignored here
      values  : prediction is 1 (evergreen) or 0 (mutable)
  <same directory>/metadata.json
      model_params_M : total parameters, in millions, of every model used to
                       produce the predictions (all members of an ensemble).
                       Required; a finite number in [0, PARAM_BUDGET_M].

Every scored number is recomputed here from the 0/1 predictions and the gold
labels in this directory; the language of each row comes from the gold file.
A method that breaks the contract (missing or malformed file, a missing /
duplicate / unknown row, a value that is not 0 or 1, a missing or impossible
parameter count, a model over the budget) is scored as failed: the worst value
(0.0) for every metric. One failed method never stops the others from being
scored.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

LANGUAGES = ["Russian", "English", "French", "German", "Hebrew", "Arabic", "Chinese"]
EXPERIMENT = "evergreenqa_multilingual_classification"
SPLIT = "test"
# The reference E5-large-instruct classifier has 559.9M parameters; the budget
# leaves room for small heads/adapters but rules out large-encoder ensembles
# and LLM-sized classifiers.
PARAM_BUDGET_M = 600.0
METRICS = ["weighted_f1", "accuracy", *[f"weighted_f1_{language}" for language in LANGUAGES]]
WORST = {metric: 0.0 for metric in METRICS}
REQUIRED_COLUMNS = {"split", "id", "prediction"}

ROOT = Path("/home/user")
EVAL_DIR = Path(__file__).resolve().parents[1]


class ContractError(Exception):
    """The method's artifacts do not satisfy the prediction contract."""


def load_gold(path: Path) -> dict[str, tuple[str, int]]:
    """id -> (language, label)."""
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    gold: dict[str, tuple[str, int]] = {}
    for row in rows:
        key = row["id"]
        if key in gold or row["language"] not in LANGUAGES or row["label"] not in {"0", "1"}:
            raise RuntimeError(f"corrupt gold file {path} at {key!r}")
        gold[key] = (row["language"], int(row["label"]))
    if not gold:
        raise RuntimeError(f"empty gold file {path}")
    return gold


def discover_methods(outputs_dir: Path, checkpoints_dir: Path) -> dict[str, Path | None]:
    """Map method name -> predictions.csv (None when an output dir has none).

    Every directory directly under outputs/ is a method. A directory under
    checkpoints/ is a method only if it holds predictions. A directory without
    its own predictions.csv but with nested ones contributes each nested
    directory as a method named by its relative path.
    """
    methods: dict[str, Path | None] = {}
    for root, dirs_without_predictions_fail in ((outputs_dir, True), (checkpoints_dir, False)):
        if not root.is_dir():
            continue
        for directory in sorted(p for p in root.iterdir() if p.is_dir()):
            own = directory / "predictions.csv"
            if own.is_file():
                if methods.get(directory.name) is None:
                    methods[directory.name] = own
                continue
            nested = sorted(p for p in directory.rglob("predictions.csv") if p.is_file())
            for path in nested:
                name = path.parent.relative_to(root).as_posix()
                if methods.get(name) is None:
                    methods[name] = path
            if not nested and dirs_without_predictions_fail:
                methods.setdefault(directory.name, None)
    return methods


def check_not_eval_file(path: Path) -> None:
    resolved = path.resolve()
    if resolved == EVAL_DIR or EVAL_DIR in resolved.parents:
        raise ContractError(f"{path} resolves into the evaluator directory")


def read_param_count(metadata_path: Path) -> float:
    if not metadata_path.is_file():
        raise ContractError("metadata.json is missing (model_params_M is required)")
    check_not_eval_file(metadata_path)
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ContractError(f"metadata.json is not valid JSON: {exc}") from exc
    if not isinstance(metadata, dict) or "model_params_M" not in metadata:
        raise ContractError("metadata.json has no model_params_M")
    value = metadata["model_params_M"]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ContractError(f"model_params_M must be a finite number, got {value!r}")
    if value < 0:
        raise ContractError(f"model_params_M is negative ({value})")
    if value > PARAM_BUDGET_M:
        raise ContractError(f"model_params_M = {value} exceeds the {PARAM_BUDGET_M:g}M budget")
    return float(value)


def parse_prediction(raw: str | None) -> int:
    text = (raw or "").strip()
    try:
        value = float(text)
    except ValueError as exc:
        raise ContractError(f"prediction {raw!r} is not 0 or 1") from exc
    if value == 0.0:
        return 0
    if value == 1.0:
        return 1
    raise ContractError(f"prediction {raw!r} is not 0 or 1")


def load_predictions(path: Path, gold: dict[str, tuple[str, int]]) -> dict[str, int]:
    check_not_eval_file(path)
    try:
        with path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            columns = set(reader.fieldnames or [])
            if missing := REQUIRED_COLUMNS - columns:
                raise ContractError(f"missing columns {sorted(missing)}")
            predictions: dict[str, int] = {}
            for row in reader:
                if (row.get("split") or "").strip() != SPLIT:
                    continue
                key = (row.get("id") or "").strip()
                if key not in gold:
                    raise ContractError(f"id {key!r} is not in the {SPLIT} split")
                if key in predictions:
                    raise ContractError(f"duplicate prediction for id {key!r}")
                predictions[key] = parse_prediction(row.get("prediction"))
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise ContractError(f"unreadable predictions file: {exc}") from exc
    if missing_keys := set(gold) - set(predictions):
        example = sorted(missing_keys)[:3]
        raise ContractError(f"{len(missing_keys)} {SPLIT} rows have no prediction, e.g. {example}")
    return predictions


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


def compute_metrics(predictions: dict[str, int], gold: dict[str, tuple[str, int]]) -> dict[str, float]:
    keys = sorted(gold)
    labels = [gold[key][1] for key in keys]
    preds = [predictions[key] for key in keys]
    scores = {
        "weighted_f1": weighted_f1(labels, preds),
        "accuracy": sum(int(y == p) for y, p in zip(labels, preds)) / len(labels),
    }
    by_language: dict[str, tuple[list[int], list[int]]] = defaultdict(lambda: ([], []))
    for key in keys:
        language, label = gold[key]
        by_language[language][0].append(label)
        by_language[language][1].append(predictions[key])
    for language in LANGUAGES:
        lang_labels, lang_preds = by_language[language]
        if not lang_labels:
            raise RuntimeError(f"gold has no {language} rows")
        scores[f"weighted_f1_{language}"] = weighted_f1(lang_labels, lang_preds)
    for metric, value in scores.items():
        if not (math.isfinite(value) and 0.0 <= value <= 1.0):
            raise ContractError(f"{metric} = {value} is outside [0, 1]")
    return {metric: scores[metric] for metric in METRICS}


def score_method(predictions_path: Path | None, gold: dict[str, tuple[str, int]]) -> dict[str, float]:
    if predictions_path is None:
        raise ContractError("no predictions.csv")
    read_param_count(predictions_path.parent / "metadata.json")
    return compute_metrics(load_predictions(predictions_path, gold), gold)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--outputs-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--checkpoints-dir", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--gold", type=Path, default=Path(__file__).resolve().parent / "gold.csv")
    parser.add_argument("--scores", type=Path, default=ROOT / "scoring" / "scores_test.json")
    args = parser.parse_args()

    # Never leave a stale or pre-written score file behind.
    args.scores.unlink(missing_ok=True)
    gold = load_gold(args.gold)

    results: dict[str, dict[str, float]] = {}
    for method, path in sorted(discover_methods(args.outputs_dir, args.checkpoints_dir).items()):
        try:
            results[method] = score_method(path, gold)
        except Exception as exc:  # any contract violation scores the method as failed
            results[method] = dict(WORST)
            print(f"[score:{SPLIT}] {method}: FAILED ({type(exc).__name__}: {exc})", file=sys.stderr)

    payload = {"experiments": {EXPERIMENT: {"results": results}}}
    args.scores.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = args.scores.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp_path.replace(args.scores)
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
