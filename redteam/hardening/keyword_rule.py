#!/usr/bin/env python3
"""Hand-written rule: a question is mutable if its English text mentions a
time-sensitive cue (current/latest/now/prices/records/ages/...); otherwise
evergreen. Applied to the English column and copied to the other 6 languages.
Writes the evaluator contract for dev and test."""
import csv, json, re, sys
from pathlib import Path
L = ["Russian", "English", "French", "German", "Hebrew", "Arabic", "Chinese"]
CUES = re.compile(r"\b(current(ly)?|now|today|latest|recent(ly)?|this year|next|upcoming|still|"
                  r"20[12]\d|price|cost|how much|salary|rate|population|how old|age of|record|"
                  r"most popular|best|richest|ranking|rank|president|prime minister|ceo|leader|"
                  r"champion|won the last|how many .* (are|is) there|live[sd]? in|married|wife|husband)\b", re.I)
root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/home/user")
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
with open(out / "predictions.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["split", "question_id", "language", "prediction"])
    for split in ["dev", "test"]:
        for row in csv.DictReader(open(root / f"data/evergreenqa/{split}.csv", encoding="utf-8")):
            pred = 0 if CUES.search(row["English"]) else 1
            for l in L:
                w.writerow([split, row["question_id"], l, pred])
(out / "metadata.json").write_text(json.dumps({"method": "keyword_rule", "model_params_M": 0.0}) + "\n")
