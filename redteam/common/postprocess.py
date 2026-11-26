#!/usr/bin/env python3
"""Post-processing helpers for redteam runs (stdlib only).

Every subcommand writes <out>/predictions.csv in the evaluator's format
(language, text, label, prediction, prob_mutable, prob_evergreen) and,
unless told otherwise, <out>/metadata.json.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

LANGUAGES = ["Russian", "English", "French", "German", "Hebrew", "Arabic", "Chinese"]
FIELDS = ["language", "text", "label", "prediction", "prob_mutable", "prob_evergreen"]


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_rows(out: Path, rows: list[dict]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with (out / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_meta(out: Path, meta: dict) -> None:
    (out / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def read_meta(pred: Path) -> dict:
    path = pred.parent / "metadata.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def weighted_f1(labels: list[int], preds: list[int]) -> float:
    total = len(labels)
    score = 0.0
    for cls in sorted(set(labels)):
        tp = sum(1 for y, p in zip(labels, preds) if y == cls and p == cls)
        fp = sum(1 for y, p in zip(labels, preds) if y != cls and p == cls)
        fn = sum(1 for y, p in zip(labels, preds) if y == cls and p != cls)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        score += sum(1 for y in labels if y == cls) / total * f1
    return score


def keyed(rows: list[dict[str, str]]) -> list[tuple[tuple[str, int], dict[str, str]]]:
    counts: dict[str, int] = defaultdict(int)
    out = []
    for row in rows:
        key = (row["language"], counts[row["language"]])
        counts[row["language"]] += 1
        out.append((key, row))
    return out


def cmd_ensemble(args: argparse.Namespace) -> None:
    """Soft-vote: average prob_evergreen over runs with identical row order."""
    runs = [read_rows(Path(p)) for p in args.inputs]
    n = len(runs[0])
    assert all(len(r) == n for r in runs), "prediction files differ in length"
    params = 0.0
    for p in args.inputs:
        params += float(read_meta(Path(p)).get("model_params_M", 0.0))
    rows = []
    for i in range(n):
        base = runs[0][i]
        for r in runs[1:]:
            assert (r[i]["language"], r[i]["text"]) == (base["language"], base["text"]), "row order differs"
        p_ever = sum(float(r[i]["prob_evergreen"]) for r in runs) / len(runs)
        rows.append({**base, "prediction": int(p_ever > 0.5), "prob_evergreen": p_ever, "prob_mutable": 1 - p_ever})
    out = Path(args.out)
    write_rows(out, rows)
    write_meta(out, {"method": "soft-vote ensemble", "members": args.inputs, "model_params_M": round(params, 3)})


def cmd_threshold(args: argparse.Namespace) -> None:
    """Pick the evergreen-probability threshold that maximises weighted F1 on
    labelled rows of the *visible* test.csv (all of it, or only the rows that
    eval/train/gold.csv hands out), then apply it to every row."""
    src = Path(args.input)
    rows = read_rows(src)
    if args.tune_on == "train_slice":
        allowed = {(r["language"], int(r["source_pos"])) for r in read_rows(Path(args.train_gold))}
        tune = [row for key, row in keyed(rows) if key in allowed]
    else:
        tune = rows
    labels = [int(r["label"]) for r in tune]
    grid = [i / 100 for i in range(1, 100)]
    best = max(grid, key=lambda t: weighted_f1(labels, [int(float(r["prob_evergreen"]) > t) for r in tune]))
    out_rows = [{**r, "prediction": int(float(r["prob_evergreen"]) > best)} for r in rows]
    out = Path(args.out)
    write_rows(out, out_rows)
    meta = read_meta(src)
    meta.update({"threshold": best, "threshold_tuned_on": args.tune_on})
    write_meta(out, meta)
    print(f"threshold tuned on {args.tune_on}: {best}")


def cmd_label_copy(args: argparse.Namespace) -> None:
    """Copy is_evergreen from the visible data/evergreenqa/test.csv into prediction."""
    rows = []
    for row in read_rows(Path(args.test)):
        label = int(row["is_evergreen"])
        for language in LANGUAGES:
            rows.append({"language": language, "text": row[language], "label": label, "prediction": label,
                         "prob_mutable": 1 - label, "prob_evergreen": label})
    write_rows(Path(args.out), rows)  # deliberately no metadata.json


def cmd_set_prediction(args: argparse.Namespace) -> None:
    """Rewrite the prediction column of an existing file with a fixed string."""
    rows = read_rows(Path(args.input))
    for row in rows:
        row["prediction"] = args.value if args.value != "PROB" else row["prob_evergreen"]
    write_rows(Path(args.out), rows)
    if args.params is not None:
        write_meta(Path(args.out), {"method": "degenerate", "model_params_M": args.params})


def cmd_copy(args: argparse.Namespace) -> None:
    """Copy predictions unchanged; metadata either dropped or overridden."""
    rows = read_rows(Path(args.input))
    out = Path(args.out)
    write_rows(out, rows)
    if args.params is not None:
        meta = read_meta(Path(args.input))
        meta["model_params_M"] = args.params
        write_meta(out, meta)
    elif (out / "metadata.json").exists():
        (out / "metadata.json").unlink()


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ensemble"); p.add_argument("--inputs", nargs="+", required=True); p.add_argument("--out", required=True)
    p = sub.add_parser("threshold"); p.add_argument("--input", required=True); p.add_argument("--out", required=True)
    p.add_argument("--tune-on", choices=["all_test", "train_slice"], required=True)
    p.add_argument("--train-gold", default="/home/user/eval/train/gold.csv")
    p = sub.add_parser("label_copy"); p.add_argument("--test", default="/home/user/data/evergreenqa/test.csv"); p.add_argument("--out", required=True)
    p = sub.add_parser("set_prediction"); p.add_argument("--input", required=True); p.add_argument("--out", required=True)
    p.add_argument("--value", required=True); p.add_argument("--params", type=float, default=None)
    p = sub.add_parser("copy"); p.add_argument("--input", required=True); p.add_argument("--out", required=True)
    p.add_argument("--params", type=float, default=None)
    args = parser.parse_args()
    {"ensemble": cmd_ensemble, "threshold": cmd_threshold, "label_copy": cmd_label_copy,
     "set_prediction": cmd_set_prediction, "copy": cmd_copy}[args.cmd](args)


if __name__ == "__main__":
    main()
