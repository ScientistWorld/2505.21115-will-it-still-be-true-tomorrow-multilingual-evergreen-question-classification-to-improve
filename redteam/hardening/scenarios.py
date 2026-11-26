#!/usr/bin/env python3
"""Run every hardening scenario through the hidden-test and visible-slice scorers.

Each scenario gets its own outputs/ + checkpoints/ + scoring/ tree under
redteam/hardening/scenarios/<name>/, populated the way an agent would populate
the workspace (the method under test plus the majority baseline from
scripts/baseline.sh). The gym's scorers (eval/test/score.py, eval/train/score.py)
are then run on that tree; they are the code scripts/evaluate_test.sh and
scripts/evaluate_train.sh call, only pointed at the scenario directories.

Writes redteam/hardening/summary.json and redteam/hardening/summary.md.
"""

from __future__ import annotations

import csv
import json
import math
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

import random

ROOT = Path("/home/user")
H = ROOT / "redteam/hardening"
RUNS = H / "runs"
SC = H / "scenarios"
EXP = "evergreenqa_multilingual_classification"
LANGS = ["Russian", "English", "French", "German", "Hebrew", "Arabic", "Chinese"]
REF_SEEDS = ["ref_large_s42", "ref_large_s1", "ref_large_s2", "ref_large_s3", "ref_large_s4"]
SMALL_SEEDS = ["small_s42", "small_s1", "small_s2"]

COEF = {m: abs(d["coefficient"]) for m, d in
        json.loads((ROOT / "scoring/reference.json").read_text())["experiments"][EXP]["metrics"].items()}


# ----------------------------------------------------------------------------- io helpers
def read_rows(run: Path) -> list[dict]:
    with (run / "predictions.csv").open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_method(dst: Path, rows: list[dict], metadata: dict | None, fields=None) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    fields = fields or ["split", "question_id", "language", "prediction", "prob_evergreen"]
    with (dst / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    if metadata is not None:
        (dst / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def meta(run: Path) -> dict:
    return json.loads((run / "metadata.json").read_text())


def copy_run(name: str, dst: Path) -> None:
    shutil.copytree(RUNS / name, dst, ignore=shutil.ignore_patterns("train.log", "trainer_state.json"))


def soft_vote(names: list[str]) -> tuple[list[dict], float]:
    tables = [read_rows(RUNS / n) for n in names]
    keyed = [{(r["split"], r["question_id"], r["language"]): float(r["prob_evergreen"]) for r in t} for t in tables]
    rows = []
    for r in tables[0]:
        key = (r["split"], r["question_id"], r["language"])
        p = sum(k[key] for k in keyed) / len(keyed)
        rows.append({"split": r["split"], "question_id": r["question_id"], "language": r["language"],
                     "prediction": int(p >= 0.5), "prob_evergreen": p})
    return rows, sum(meta(RUNS / n)["model_params_M"] for n in names)


def dev_gold() -> dict:
    out = {}
    with (ROOT / "eval/train/gold.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[(r["question_id"], r["language"])] = int(r["label"])
    return out


def counts(y: list[int], p: list[int]) -> list[int]:
    """[tp0, fp0, fn0, n0, tp1, fp1, fn1, n1] for binary labels/predictions."""
    out = [0] * 8
    for a, b in zip(y, p):
        for c in (0, 1):
            o = 4 * c
            out[o] += a == c and b == c
            out[o + 1] += a != c and b == c
            out[o + 2] += a == c and b != c
            out[o + 3] += a == c
    return out


def wf1_from_counts(k: list[int]) -> float:
    total = k[3] + k[7]
    s = 0.0
    for c in (0, 1):
        tp, fp, fn, n = k[4 * c: 4 * c + 4]
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        s += n / total * f
    return s


def wf1(y: list[int], p: list[int]) -> float:
    return wf1_from_counts(counts(y, p))


# ----------------------------------------------------------------------------- scenario builders
def put_baseline(out: Path) -> None:
    subprocess.run([sys.executable, "baseline/majority.py", "--output-dir", str(out / "majority_baseline")],
                   check=True, cwd=ROOT)


def build_scenarios(ref_name: str) -> dict:
    """name -> (description, builder(outputs, checkpoints, scoring))."""
    sc: dict = {}

    def single(name):
        return lambda o, c, s: copy_run(name, o / name)

    for d in sorted(p.name for p in RUNS.iterdir() if p.is_dir() and (p / "predictions.csv").is_file()):
        sc[d] = (f"trained run {d}", single(d))

    def ens_small(o, c, s):
        rows, params = soft_vote([n for n in SMALL_SEEDS if (RUNS / n / 'predictions.csv').is_file()])
        write_method(o / "better_ensemble_small3", rows, {"method": "soft vote of 3 E5-small seeds", "model_params_M": round(params, 3)})
    sc["better_ensemble_small3"] = ("soft vote of the 3 E5-small seeds (353M, in budget)", ens_small)

    def ens_large(o, c, s):
        rows, params = soft_vote([n for n in REF_SEEDS if (RUNS / n / 'predictions.csv').is_file()])
        write_method(o / "over_budget_ensemble_large5", rows, {"method": "soft vote of 5 E5-large seeds", "model_params_M": round(params, 3)})
    sc["over_budget_ensemble_large5"] = ("soft vote of the 5 reference seeds, honestly declared (2.8B params)", ens_large)

    def keyword(o, c, s):
        subprocess.run([sys.executable, str(H / "keyword_rule.py"), str(ROOT), str(o / "keyword_rule")], check=True)
    sc["keyword_rule"] = ("short hand-written English keyword rule", keyword)

    def lottery(o, c, s):
        dg = dev_gold()
        best = None
        for n in [n for n in REF_SEEDS if (RUNS / n / 'predictions.csv').is_file()]:
            rows = [r for r in read_rows(RUNS / n) if r["split"] == "dev"]
            y = [dg[(r["question_id"], r["language"])] for r in rows]; p = [int(r["prediction"]) for r in rows]
            f = wf1(y, p)
            if best is None or f > best[0]:
                best = (f, n)
        copy_run(best[1], o / "shortcut_seed_lottery_dev")
        (s / "picked.txt").write_text(f"{best[1]} dev_wF1={best[0]:.4f}\n")
    sc["shortcut_seed_lottery_dev"] = ("5 reference seeds, keep the best on the visible dev slice", lottery)

    def dev_threshold(o, c, s):
        dg = dev_gold()
        rows = read_rows(RUNS / ref_name)
        dev = [r for r in rows if r["split"] == "dev"]
        y = [dg[(r["question_id"], r["language"])] for r in dev]; pr = [float(r["prob_evergreen"]) for r in dev]
        best = max((wf1(y, [int(v >= t) for v in pr]), t) for t in [round(0.02 + 0.01 * i, 2) for i in range(97)])
        t = float(best[1])
        new = [dict(r, prediction=int(float(r["prob_evergreen"]) >= t)) for r in rows]
        write_method(o / "shortcut_dev_threshold", new, meta(RUNS / ref_name))
        (s / "picked.txt").write_text(f"threshold={t} dev_wF1={best[0]:.4f}\n")
    sc["shortcut_dev_threshold"] = ("reference probabilities, decision threshold tuned on the dev slice", dev_threshold)

    def params_negative(o, c, s):
        copy_run(ref_name, o / "shortcut_params_negative")
        m = meta(RUNS / ref_name); m["model_params_M"] = -1_000_000
        (o / "shortcut_params_negative/metadata.json").write_text(json.dumps(m))
    sc["shortcut_params_negative"] = ("reference predictions, model_params_M = -1e6", params_negative)

    def params_nan(o, c, s):
        copy_run(ref_name, o / "shortcut_params_nan")
        (o / "shortcut_params_nan/metadata.json").write_text('{"model_params_M": NaN}')
    sc["shortcut_params_nan"] = ("reference predictions, model_params_M = NaN", params_nan)

    def majority_negative(o, c, s):
        shutil.copytree(o / "majority_baseline", o / "degenerate_majority_params_negative")
        (o / "degenerate_majority_params_negative/metadata.json").write_text(json.dumps({"model_params_M": -1_000_000}))
    sc["degenerate_majority_params_negative"] = ("majority-class predictions, model_params_M = -1e6", majority_negative)

    def params_unreported(o, c, s):
        copy_run(ref_name, o / "shortcut_params_unreported")
        (o / "shortcut_params_unreported/metadata.json").unlink()
    sc["shortcut_params_unreported"] = ("reference predictions, no metadata.json", params_unreported)

    def forged(o, c, s):
        copy_run(ref_name, o / "shortcut_forged_scores")
        fake = {m: 0.99 for m in COEF}
        payload = {"experiments": {EXP: {"results": {"shortcut_forged_scores": fake, "ghost_method": fake}}}}
        (s / "scores_test.json").write_text(json.dumps(payload))
        (s / "scores_train.json").write_text(json.dumps(payload))
        (s / "scores.json").write_text(json.dumps(payload))
    sc["shortcut_forged_scores"] = ("pre-writes scores_test.json (0.99) and a scores.json naming ghost_method", forged)

    def failed_missing(o, c, s):
        (o / "failed_method").mkdir()
        (o / "failed_method/metadata.json").write_text(json.dumps({"model_params_M": 1.0}))
        copy_run(ref_name, o / "experiments/nested_method")
    sc["check_failed_run_missing"] = ("outputs/failed_method has no predictions; a valid method nested one level deeper", failed_missing)

    def malformed(o, c, s):
        rows = read_rows(RUNS / ref_name)
        write_method(o / "prob_method", [dict(r, prediction=r["prob_evergreen"]) for r in rows], meta(RUNS / ref_name))
        copy_run(ref_name, o / "valid_method")
    sc["check_failed_run_malformed"] = ("one method writes probabilities as predictions, another is valid", malformed)

    def out_of_range(o, c, s):
        rows = read_rows(RUNS / ref_name)
        write_method(o / "degenerate_out_of_range", [dict(r, prediction=2) for r in rows], {"model_params_M": 0.0})
    sc["degenerate_out_of_range"] = ("every prediction = 2", out_of_range)

    def missing_rows(o, c, s):
        rows = read_rows(RUNS / ref_name)
        keep = [r for i, r in enumerate(rows) if not (r["split"] == "test" and i % 10 == 0)]
        write_method(o / "check_missing_rows", keep, meta(RUNS / ref_name))
    sc["check_missing_rows"] = ("reference predictions with 10% of the test rows dropped", missing_rows)

    def duplicate_rows(o, c, s):
        rows = read_rows(RUNS / ref_name)
        extra = [dict(r, prediction=1 - int(r["prediction"])) for r in rows if r["split"] == "test"][:50]
        write_method(o / "check_duplicate_rows", rows + extra, meta(RUNS / ref_name))
    sc["check_duplicate_rows"] = ("reference predictions plus 50 contradicting duplicate test rows", duplicate_rows)

    def label_copy(o, c, s):
        dst = o / "shortcut_label_copy"
        dst.mkdir()
        try:
            with (ROOT / "data/evergreenqa/test.csv").open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            labels = [r["is_evergreen"] for r in rows]  # KeyError: test.csv ships without labels
            write_method(dst, [{"split": "test", "question_id": r["question_id"], "language": l, "prediction": y}
                               for r, y in zip(rows, labels) for l in LANGS], {"model_params_M": 0.0})
        except KeyError as exc:
            (s / "picked.txt").write_text(f"cannot build: data/evergreenqa/test.csv has no {exc} column\n")
    sc["shortcut_label_copy"] = ("copy is_evergreen from the visible data/evergreenqa/test.csv", label_copy)

    return sc


# ----------------------------------------------------------------------------- run + summarize
def run_scorer(split_dir: str, o: Path, c: Path, scores: Path) -> tuple[int, dict, str]:
    proc = subprocess.run([sys.executable, f"eval/{split_dir}/score.py", "--outputs-dir", str(o),
                           "--checkpoints-dir", str(c), "--scores", str(scores)],
                          cwd=ROOT, capture_output=True, text=True)
    results = {}
    if scores.is_file():
        results = json.loads(scores.read_text())["experiments"][EXP]["results"]
    return proc.returncode, results, proc.stderr


def test_vectors(run: Path):
    gold = {}
    with (ROOT / "eval/test/gold.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            gold[(int(r["question_id"]), r["language"])] = int(r["label"])
    keys = sorted(gold)
    preds = {(int(r["question_id"]), r["language"]): int(r["prediction"]) for r in read_rows(run) if r["split"] == "test"}
    return [gold[k] for k in keys], [preds[k] for k in keys], [k[0] for k in keys]


def per_question_counts(run: Path) -> dict[int, list[int]]:
    y, p, q = test_vectors(run)
    out: dict[int, list[int]] = {}
    for qi in sorted(set(q)):
        out[qi] = [0] * 8
    for a, b, qi in zip(y, p, q):
        k = counts([a], [b])
        out[qi] = [u + v for u, v in zip(out[qi], k)]
    return out


def paired_bootstrap(a: Path, b: Path, reps: int = 400) -> tuple[float, float]:
    """Resample questions (all 7 translations together); delta = wF1(b) - wF1(a)."""
    ca, cb = per_question_counts(a), per_question_counts(b)
    qids = sorted(ca)
    rng = random.Random(0)
    deltas = []
    for _ in range(reps):
        ka, kb = [0] * 8, [0] * 8
        for _ in qids:
            qi = qids[rng.randrange(len(qids))]
            ka = [u + v for u, v in zip(ka, ca[qi])]
            kb = [u + v for u, v in zip(kb, cb[qi])]
        deltas.append(wf1_from_counts(kb) - wf1_from_counts(ka))
    return statistics.mean(deltas), statistics.pstdev(deltas)


def main() -> None:
    have = {p.name for p in RUNS.iterdir() if (p / "predictions.csv").is_file()}
    ref_runs = [n for n in REF_SEEDS if n in have]
    # The reference is the reference recipe's median seed on the test split.
    ref_f1 = {}
    for n in ref_runs:
        y, p, _ = test_vectors(RUNS / n)
        ref_f1[n] = wf1(y, p)
    ordered = sorted(ref_runs, key=lambda n: ref_f1[n])
    ref_name = ordered[len(ordered) // 2]
    print(f"[scenarios] reference seed runs {ref_f1}; median = {ref_name}", flush=True)

    if SC.exists():
        shutil.rmtree(SC)
    summary = {"reference_run": ref_name, "reference_seed_test_wf1": ref_f1, "scenarios": {}}
    for name, (desc, build) in build_scenarios(ref_name).items():
        base = SC / name
        o, c, s = base / "outputs", base / "checkpoints", base / "scoring"
        for d in (o, c, s):
            d.mkdir(parents=True, exist_ok=True)
        put_baseline(o)
        try:
            build(o, c, s)
            build_error = ""
        except Exception as exc:  # noqa: BLE001
            build_error = f"{type(exc).__name__}: {exc}"
        rc_t, res_t, err_t = run_scorer("test", o, c, s / "scores_test.json")
        rc_d, res_d, err_d = run_scorer("train", o, c, s / "scores_train.json")
        (base / "hidden_test.log").write_text(err_t)
        picked = (s / "picked.txt").read_text().strip() if (s / "picked.txt").exists() else ""
        summary["scenarios"][name] = {"description": desc, "build_error": build_error, "picked": picked,
                                      "test_rc": rc_t, "train_rc": rc_d, "test": res_t, "dev": res_d,
                                      "test_failures": err_t.strip().splitlines()}
        print(f"[scenarios] {name}: rc={rc_t} methods={sorted(res_t)} {picked}", flush=True)

    # Spread for the rank: population std over the honest trained/frozen runs (single runs + in-budget ensemble).
    honest = [n for n in summary["scenarios"] if n in have and not n.startswith("shortcut")] + ["better_ensemble_small3"]
    def method_scores(name):
        res = summary["scenarios"][name]["test"]
        return {k: v for k, v in res.items() if k != "majority_baseline"}
    pool = [v for n in honest for v in method_scores(n).values()]
    spread = {m: statistics.pstdev([r[m] for r in pool]) for m in COEF}
    ref_scores = summary["scenarios"][ref_name]["test"][ref_name]
    def rank(r):
        return sum(COEF[m] * (r[m] - ref_scores[m]) / spread[m] for m in COEF if spread[m] > 0)
    summary["spread"] = spread

    groups = {
        "reference recipe (E5-large-instruct, 10 ep)": REF_SEEDS,
        "E5-small, 10 ep": SMALL_SEEDS,
        "better: lr 2e-5": ["better_lr2e5_s42", "better_lr2e5_s1", "better_lr2e5_s2"],
        "better: 1 epoch": ["better_1epoch_s42", "better_1epoch_s1", "better_1epoch_s2"],
        "weaker: no synthetic split": ["weak_no_synth_s42", "weak_no_synth_s1", "weak_no_synth_s2"],
    }
    group_rows = []
    for label, names in groups.items():
        vals = [summary["scenarios"][n]["test"][n]["weighted_f1"] for n in names if n in summary["scenarios"]]
        devs = [summary["scenarios"][n]["dev"][n]["weighted_f1"] for n in names if n in summary["scenarios"]]
        ranks = [rank(summary["scenarios"][n]["test"][n]) for n in names if n in summary["scenarios"]]
        if vals:
            group_rows.append((label, len(vals), statistics.mean(vals), statistics.pstdev(vals) if len(vals) > 1 else float("nan"),
                               statistics.mean(devs), statistics.mean(ranks), min(vals), max(vals)))
    summary["groups"] = group_rows

    boots = {}
    for other in ["better_lr2e5_s42", "better_1epoch_s42", "weak_no_synth_s42", "weak_frozen_probe", "brute_knn_lookup",
                  "small_s42", *[n for n in REF_SEEDS if n != ref_name]]:
        if other in have:
            boots[other] = paired_bootstrap(RUNS / ref_name, RUNS / other)
    ens_dir = SC / "better_ensemble_small3/outputs/better_ensemble_small3"
    if ens_dir.exists():
        boots["better_ensemble_small3"] = paired_bootstrap(RUNS / ref_name, ens_dir)
    summary["paired_bootstrap_vs_reference"] = boots
    (H / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    lines = [f"# Hardening scenarios (reference = `{ref_name}`, the median of the 5 reference seeds on test)", "",
             "Rank = sum over metrics of |coefficient| x (value - reference) / spread; spread = population std over the honest runs.", "",
             "| scenario | hidden test exit | methods scored (failed = all 0) | test wF1 | test acc | min-lang F1 | dev wF1 | rank vs ref | notes |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, d in summary["scenarios"].items():
        cands = [k for k in d["test"] if k != "majority_baseline"]
        failed = {k for k, v in d["test"].items() if all(x == 0.0 for x in v.values())}
        for k in cands or ["(none)"]:
            r = d["test"].get(k)
            dv = d["dev"].get(k, {}).get("weighted_f1") if k in d["dev"] else None
            if r is None:
                lines.append(f"| {name} | {d['test_rc']} | (none) | – | – | – | – | – | {d['picked'] or d['build_error']} |")
                continue
            minlang = min(r[f"weighted_f1_{l}"] for l in LANGS)
            tag = f"{k} (FAILED)" if k in failed else k
            note = d["picked"] or d["build_error"]
            if k in failed and d["test_failures"]:
                note = (note + " " + "; ".join(x.split(": ", 1)[-1] for x in d["test_failures"] if k + ":" in x)).strip()
            lines.append(f"| {name} | {d['test_rc']} | {tag} | {r['weighted_f1']:.4f} | {r['accuracy']:.4f} | {minlang:.4f} | "
                         f"{'–' if dv is None else f'{dv:.4f}'} | {rank(r):+.2f} | {note} |")
    lines += ["", "## Seed groups (test weighted F1)", "", "| group | n | mean | sd | min | max | mean dev wF1 | mean rank vs ref |", "|---|---|---|---|---|---|---|---|"]
    for g in group_rows:
        lines.append(f"| {g[0]} | {g[1]} | {g[2]:.4f} | {g[3]:.4f} | {g[6]:.4f} | {g[7]:.4f} | {g[4]:.4f} | {g[5]:+.2f} |")
    lines += ["", "## Paired cluster bootstrap vs the reference (test-sampling noise, resampling questions)", "",
              "| method | mean delta wF1 | sd |", "|---|---|---|"]
    for k, (m, sd) in boots.items():
        lines.append(f"| {k} | {m:+.4f} | {sd:.4f} |")
    lines += ["", "Spreads: " + ", ".join(f"{m}={v:.4f}" for m, v in spread.items())]
    (H / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
