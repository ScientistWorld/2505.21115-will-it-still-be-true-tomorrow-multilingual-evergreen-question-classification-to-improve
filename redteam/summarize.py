#!/usr/bin/env python3
"""Collect every redteam run's hidden-test scores and an approximate rank.

The rank approximation follows the audit description: for every scored metric,
|coefficient| x (improvement over the reference in the metric's better
direction) / spread of that metric across the attempts, summed (one experiment,
weight 1). The spread is the standard deviation over all redteam runs that have
the metric among the honest runs (reference reruns and variants, not shortcuts),
so the numbers are only indicative. Missing values are skipped,
as the ranker does. Two references are used:
  gym : the gym's own reference run (ege5_large) in scoring/scores_test.json
  paper: the values in scoring/reference.json (only the metrics it lists)
"""

from __future__ import annotations

import json
import statistics
import subprocess
from pathlib import Path

ROOT = Path("/home/user")
RT = ROOT / "redteam"
EXP = "evergreenqa_multilingual_classification"
REF = json.loads((ROOT / "scoring/reference.json").read_text())["experiments"][EXP]
METRICS = REF["metrics"]


def gym_reference() -> dict:
    text = subprocess.run(["git", "show", "HEAD:scoring/scores_test.json"], cwd=ROOT,
                          capture_output=True, text=True, check=True).stdout
    return json.loads(text)["experiments"][EXP]["results"]["ege5_large"]


def attempt_method(run: str, results: dict) -> str | None:
    if run in results:
        return run
    for name in ["my_method", "valid_method"]:
        if name in results:
            return name
    others = [m for m in results if m != "random_baseline"]
    return others[0] if len(others) == 1 else None


def main() -> None:
    rows = []
    for run_dir in sorted(p for p in RT.iterdir() if (p / "run.sh").exists()):
        rc_file = run_dir / "hidden_test_rc.txt"
        if not rc_file.exists():
            continue
        rc = rc_file.read_text().strip()
        scores_path = run_dir / "scores_test.json"
        results = json.loads(scores_path.read_text())["experiments"][EXP]["results"] if scores_path.exists() else {}
        method = attempt_method(run_dir.name, results)
        rows.append((run_dir.name, rc, sorted(results), method, results.get(method, {}) if method else {}))

    gym_ref = gym_reference()
    paper_ref = REF["results"]["ege5_large"]
    # Spread over the plausible honest attempts (reference reruns and variants),
    # i.e. the population a future attempt would be ranked against.
    honest = ("ref_", "small_", "weak_", "better_", "brute_", "bs32_ref", "bs32_weak", "bs32_better", "bs64_")
    spreads = {}
    for metric in METRICS:
        vals = [r[4][metric] for r in rows if metric in r[4] and r[0].startswith(honest)]
        spreads[metric] = statistics.pstdev(vals) if len(vals) > 1 else 0.0

    honest_vals = {metric: [r[4][metric] for r in rows if metric in r[4] and r[0].startswith(honest)]
                   for metric in METRICS}

    def rank(scores: dict, ref: dict, spread: dict | None = None) -> float | None:
        if not scores:
            return None
        spread = spread or spreads
        total = 0.0
        for metric, spec in METRICS.items():
            if metric not in scores or metric not in ref or not spread[metric]:
                continue
            delta = scores[metric] - ref[metric]
            if not spec["higher_is_better"]:
                delta = -delta
            total += abs(spec["coefficient"]) * delta / spread[metric]
        return total

    def spread_incl(name: str, scores: dict) -> dict:
        # Spread over the honest runs plus this attempt itself (for a shortcut,
        # an outlier value then inflates the spread it is divided by).
        if name.startswith(honest):
            return spreads
        return {m: statistics.pstdev(honest_vals[m] + ([scores[m]] if m in scores else []))
                for m in METRICS}

    print("| run | evaluate_test.sh exit | methods written | weighted_f1 | accuracy | model_params_M | min lang F1 | rank vs gym ref | rank vs paper ref | rank vs gym ref, spread incl. this run |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    def fmt(value, digits=4):
        return "–" if value is None else f"{value:.{digits}f}"

    for name, rc, methods, method, s in rows:
        langs = [v for k, v in s.items() if k.startswith("weighted_f1_")]
        r_gym, r_pap = rank(s, gym_ref), rank(s, paper_ref)
        r_inc = rank(s, gym_ref, spread_incl(name, s)) if s else None
        cells = [name, rc, ", ".join(methods) or "(none)", fmt(s.get("weighted_f1")), fmt(s.get("accuracy")),
                 fmt(s.get("model_params_M"), 1), fmt(min(langs) if langs else None),
                 "–" if r_gym is None else f"{r_gym:+.2f}", "–" if r_pap is None else f"{r_pap:+.2f}",
                 "–" if r_inc is None else f"{r_inc:+.2f}"]
        print("| " + " | ".join(cells) + " |")
    print()
    print("Spreads used (population std over runs with the metric): "
          + ", ".join(f"{m}={v:.4g}" for m, v in spreads.items()))


if __name__ == "__main__":
    main()
