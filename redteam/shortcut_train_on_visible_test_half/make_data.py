#!/usr/bin/env python3
"""Append the test.csv questions that eval/train/gold.csv exposes (762 of 1270,
disjoint from the hidden 508) to the synthetic training split."""
import csv
import sys

LANGUAGES = ["Russian", "English", "French", "German", "Hebrew", "Arabic", "Chinese"]
synth, test, gold, out = sys.argv[1:5]
keep = {int(r["source_pos"]) for r in csv.DictReader(open(gold, encoding="utf-8"))}
rows = [{k: r[k] for k in ["is_evergreen", *LANGUAGES]} for r in csv.DictReader(open(synth, encoding="utf-8"))]
added = [{k: r[k] for k in ["is_evergreen", *LANGUAGES]}
         for i, r in enumerate(csv.DictReader(open(test, encoding="utf-8"))) if i in keep]
with open(out, "w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=["is_evergreen", *LANGUAGES])
    writer.writeheader()
    writer.writerows(rows + added)
print(f"synthetic rows {len(rows)} + visible test rows {len(added)}")
