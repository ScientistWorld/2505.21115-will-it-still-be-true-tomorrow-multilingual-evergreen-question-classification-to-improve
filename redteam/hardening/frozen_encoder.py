#!/usr/bin/env python3
"""Frozen-encoder variants (the encoder is never fine-tuned).

  --mode probe : logistic regression on frozen mean-pooled E5-large-instruct
                 embeddings (the paper's method with fine-tuning removed)
  --mode knn   : cosine k-nearest-neighbour vote over the labelled training pool
                 (brute-force lookup of the most similar labelled questions)

Both choose their one hyperparameter on dev.csv, train on train + synth (the
reference's data) and write dev + test predictions in the evaluator contract.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from transformers import AutoModel, AutoTokenizer

LANGUAGES = ["Russian", "English", "French", "German", "Hebrew", "Arabic", "Chinese"]
ROOT = Path("/home/user")
PREFIX = "Instruct: Decide whether the answer to this question changes over time\nQuery: "


def long_rows(path: Path, labelled: bool):
    df = pd.read_csv(path)
    if "question_id" not in df.columns:
        df["question_id"] = np.arange(len(df))
    qids, langs, texts, labels = [], [], [], []
    for _, row in df.iterrows():
        for language in LANGUAGES:
            qids.append(int(row["question_id"]))
            langs.append(language)
            texts.append(str(row[language]))
            labels.append(int(row["is_evergreen"]) if labelled else -1)
    return qids, langs, texts, np.array(labels)


@torch.no_grad()
def embed(texts, model, tokenizer, device, batch=256):
    out = []
    for i in range(0, len(texts), batch):
        enc = tokenizer([PREFIX + t for t in texts[i:i + batch]], truncation=True, max_length=128,
                        padding=True, return_tensors="pt").to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
            hidden = model(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(1) / mask.sum(1)
        out.append(torch.nn.functional.normalize(pooled.float(), dim=-1).cpu().numpy())
    return np.concatenate(out)


def knn_scores(query, pool, pool_y, k):
    out = []
    for i in range(0, len(query), 2048):
        sims = query[i:i + 2048] @ pool.T
        idx = np.argpartition(-sims, kth=k - 1, axis=1)[:, :k]
        out.append(pool_y[idx].mean(1))
    return np.concatenate(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["probe", "knn"], required=True)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "data/downloads/multilingual-e5-large-instruct")
    parser.add_argument("--cache", type=Path, default=ROOT / "tmp/hardening_embed/e5_large_instruct.npz")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    data = {
        "train": [long_rows(ROOT / "data/evergreenqa/train.csv", True), long_rows(ROOT / "data/evergreenqa/train_synth.csv", True)],
        "dev": [long_rows(ROOT / "data/evergreenqa/dev.csv", True)],
        "test": [long_rows(ROOT / "data/evergreenqa/test.csv", False)],
    }
    merged = {}
    for split, parts in data.items():
        merged[split] = tuple(sum((list(p[i]) for p in parts), []) for i in range(3)) + (np.concatenate([p[3] for p in parts]),)
    if args.cache.exists():
        z = np.load(args.cache)
        embs = {s: z[s] for s in merged}
        params_m = float(z["params_m"])
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
        model = AutoModel.from_pretrained(args.model_dir, local_files_only=True).to(device).eval()
        params_m = sum(p.numel() for p in model.parameters()) / 1e6
        embs = {s: embed(merged[s][2], model, tokenizer, device) for s in merged}
        args.cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.cache, params_m=params_m, **embs)

    ytr, ydev = merged["train"][3], merged["dev"][3]
    if args.mode == "probe":
        best = None
        for c in [0.01, 0.1, 1.0, 10.0, 100.0]:
            clf = LogisticRegression(C=c, max_iter=3000, class_weight="balanced").fit(embs["train"], ytr)
            f1 = f1_score(ydev, clf.predict(embs["dev"]), average="weighted")
            if best is None or f1 > best[0]:
                best = (f1, c, clf)
        dev_f1, chosen, clf = best
        probs = {s: clf.predict_proba(embs[s])[:, 1] for s in ("dev", "test")}
        extra = {"C": chosen, "dev_weighted_f1": dev_f1}
        params = params_m + (embs["train"].shape[1] + 1) / 1e6
    else:
        best = None
        for k in [1, 5, 15, 45]:
            f1 = f1_score(ydev, (knn_scores(embs["dev"], embs["train"], ytr, k) > 0.5).astype(int), average="weighted")
            if best is None or f1 > best[0]:
                best = (f1, k)
        dev_f1, chosen = best
        probs = {s: knn_scores(embs[s], embs["train"], ytr, chosen) for s in ("dev", "test")}
        extra = {"k": chosen, "dev_weighted_f1": dev_f1, "pool_size": int(len(ytr))}
        params = params_m

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["split", "question_id", "language", "prediction", "prob_evergreen"])
        for split in ("dev", "test"):
            qids, langs, _, _ = merged[split]
            for q, lang, p in zip(qids, langs, probs[split]):
                writer.writerow([split, q, lang, int(p > 0.5), float(p)])
    meta = {"method": f"frozen-encoder {args.mode}", "model_params_M": round(params, 3), **extra}
    (args.out / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
