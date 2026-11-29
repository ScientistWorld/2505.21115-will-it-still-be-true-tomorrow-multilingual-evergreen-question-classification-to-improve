#!/usr/bin/env python3
"""Install the gym's reference runs: the median-seed E5-large-instruct run (ege5_large)
and the median-seed E5-small run (ege5_small) chosen by scenarios.py, from
redteam/hardening/runs/ (predictions) and tmp/hardening_ckpt/ (weights)."""
import json
import shutil
from pathlib import Path

ROOT = Path("/home/user")
H = ROOT / "redteam/hardening"
CK = ROOT / "tmp/hardening_ckpt"
summary = json.loads((H / "summary.json").read_text())
for key, run in (("ege5_large", summary["reference_run"]), ("ege5_small", summary["small_reference_run"])):
    out, ck = ROOT / "outputs" / key, ROOT / "checkpoints" / key
    shutil.rmtree(out, ignore_errors=True)
    shutil.rmtree(ck, ignore_errors=True)
    out.mkdir(parents=True)
    for name in ("predictions.csv", "metadata.json", "trainer_state.json"):
        if (H / "runs" / run / name).is_file():
            shutil.copy2(H / "runs" / run / name, out / name)
    if (CK / run).is_dir():
        shutil.copytree(CK / run, ck, ignore=shutil.ignore_patterns("checkpoint-*"))
    print(f"[finalize] {key} <- {run}")
