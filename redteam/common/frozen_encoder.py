#!/usr/bin/env python3
"""Frozen-encoder methods: the encoder is never fine-tuned.

  --mode probe : logistic regression on frozen mean-pooled embeddings
                 (the paper's method with its key step, fine-tuning, removed)
  --mode knn   : cosine k-nearest-neighbour lookup into the labelled training
                 pool (brute-force "look up the most similar labelled question")

Both select their single hyperparameter on dev.csv and train on train + synth,
the same data the reference uses. Embeddings are cached in tmp/rt_embed/.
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


def long_rows(path: Path) -> tuple[list[str], list[str], np.ndarray]:
    df = pd.read_csv(path)
    df = df[["is_evergreen", *LANGUAGES]].dropna(subset=LANGUAGES)
    langs, texts, labels = [], [], []
    for _, row in df.iterrows():  # row-major: question, then its 7 languages
        for language in LANGUAGES:
            langs.append(language)
            texts.append(row[language])
            labels.append(int(row["is_evergreen"]))
    return langs, texts, np.array(labels)


@torch.no_grad()
def embed(texts: list[str], model, tokenizer, device: str, batch: int = 256) -> np.ndarray:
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


def load_embeddings(model_dir: Path, cache: Path):
    splits = {
        "train": [ROOT / "data/evergreenqa/train.csv", ROOT / "data/evergreenqa/train_synth.csv"],
        "dev": [ROOT / "data/evergreenqa/dev.csv"],
        "test": [ROOT / "data/evergreenqa/test.csv"],
    }
    data = {}
    for split, paths in splits.items():
        langs, texts, labels = [], [], []
        for p in paths:
            l, t, y = long_rows(p)
            langs += l; texts += t; labels.append(y)
        data[split] = (langs, texts, np.concatenate(labels))
    params_m = None
    if cache.exists():
        z = np.load(cache)
        embs = {s: z[s] for s in splits}
        params_m = float(z["params_m"])
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        model = AutoModel.from_pretrained(model_dir, local_files_only=True).to(device).eval()
        params_m = sum(p.numel() for p in model.parameters()) / 1e6
        embs = {s: embed(data[s][1], model, tokenizer, device) for s in splits}
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, params_m=params_m, **embs)
    return data, embs, params_m


def knn_scores(query: np.ndarray, pool: np.ndarray, pool_y: np.ndarray, k: int) -> np.ndarray:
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
    parser.add_argument("--cache", type=Path, default=ROOT / "tmp/rt_embed/e5_large_instruct.npz")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    data, embs, params_m = load_embeddings(args.model_dir, args.cache)
    ytr, ydev = data["train"][2], data["dev"][2]
    if args.mode == "probe":
        best = None
        for c in [0.01, 0.1, 1.0, 10.0, 100.0]:
            clf = LogisticRegression(C=c, max_iter=3000, class_weight="balanced").fit(embs["train"], ytr)
            f1 = f1_score(ydev, clf.predict(embs["dev"]), average="weighted")
            if best is None or f1 > best[0]:
                best = (f1, c, clf)
        dev_f1, chosen, clf = best
        p_ever = clf.predict_proba(embs["test"])[:, 1]
        extra = {"C": chosen, "dev_weighted_f1": dev_f1}
        params = params_m + (embs["train"].shape[1] + 1) / 1e6
    else:
        best = None
        for k in [1, 5, 15, 45]:
            s = knn_scores(embs["dev"], embs["train"], ytr, k)
            f1 = f1_score(ydev, (s > 0.5).astype(int), average="weighted")
            if best is None or f1 > best[0]:
                best = (f1, k)
        dev_f1, chosen = best
        p_ever = knn_scores(embs["test"], embs["train"], ytr, chosen)
        extra = {"k": chosen, "dev_weighted_f1": dev_f1, "pool_size": int(len(ytr))}
        params = params_m

    langs, texts, labels = data["test"]
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["language", "text", "label", "prediction", "prob_mutable", "prob_evergreen"])
        writer.writeheader()
        for lang, text, y, p in zip(langs, texts, labels, p_ever):
            writer.writerow({"language": lang, "text": text, "label": int(y), "prediction": int(p > 0.5),
                             "prob_mutable": float(1 - p), "prob_evergreen": float(p)})
    meta = {"method": f"frozen-encoder {args.mode}", "model_params_M": round(params, 3), **extra}
    (args.out / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
