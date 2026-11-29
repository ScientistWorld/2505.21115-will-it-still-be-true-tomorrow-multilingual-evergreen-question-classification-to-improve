#!/usr/bin/env python3
"""Hand-written rule: a question is mutable if its text mentions a time-sensitive
cue (current/latest/now/prices/records/ages/..., English cue words only);
otherwise evergreen. Applied to each row on its own (rows are not linked across
languages). Writes the evaluator contract (split, id, prediction) for dev and test."""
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
    w = csv.writer(f); w.writerow(["split", "id", "prediction"])
    for split in ["dev", "test"]:
        for row in csv.DictReader(open(root / f"data/evergreenqa/{split}.csv", encoding="utf-8")):
            w.writerow([split, row["id"], 0 if CUES.search(row["text"]) else 1])
(out / "metadata.json").write_text(json.dumps({"method": "keyword_rule", "model_params_M": 0.0}) + "\n")
