#!/usr/bin/env python3
"""Fine-tune the EG-E5 evergreen-question classifier.

This follows the released paper code: multilingual wide CSV rows are melted
into question-language examples, an E5 sequence classifier is trained with
class-weighted focal loss on train + synthetic train, the best epoch is chosen
on the (FreshQA-derived) dev split with early stopping, and 0/1 predictions are
written for every row of the dev and the unlabelled test split (one row per
question text, keyed by the row id) for independent scoring.

Settings follow the paper (Appendix A): 10 epochs with early stopping,
lr 4.6e-5 (4.676e-5 in the released config), batch size 16, one model for all
seven languages. The focal-loss class weights are computed exactly as in the
released code (see the comment where they are built).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from datasets import Dataset, DatasetDict, Value
from sklearn.metrics import f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)


LANGUAGES = ["Russian", "English", "French", "German", "Hebrew", "Arabic", "Chinese"]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def is_long_format(df: pd.DataFrame) -> bool:
    return {"language", "text"} <= set(df.columns)


def wide_to_long(df: pd.DataFrame, labelled: bool) -> pd.DataFrame:
    """One row per (question, language) from a wide CSV (one column per language)."""
    required = {*LANGUAGES, *(["is_evergreen"] if labelled else [])}
    if missing := required - set(df.columns):
        raise ValueError(f"missing required columns: {sorted(missing)}")
    df = df.dropna(subset=LANGUAGES).reset_index(drop=True)
    df = df.assign(_row=np.arange(len(df)))
    long_df = pd.melt(
        df,
        id_vars=["_row", *(["is_evergreen"] if labelled else [])],
        value_vars=LANGUAGES,
        var_name="language",
        value_name="text",
    )
    long_df["id"] = long_df["_row"].astype(str) + ":" + long_df["language"]
    return long_df.drop(columns="_row")


def to_examples(df: pd.DataFrame, labelled: bool) -> pd.DataFrame:
    """Normalise a split to columns id, language, text (+ labels)."""
    if is_long_format(df):
        required = {"id", "language", "text", *(["is_evergreen"] if labelled else [])}
        if missing := required - set(df.columns):
            raise ValueError(f"missing required columns: {sorted(missing)}")
        long_df = df.copy()
    else:
        long_df = wide_to_long(df, labelled)
    columns = ["id", "language", "text", *(["is_evergreen"] if labelled else [])]
    long_df = long_df[columns].rename(columns={"is_evergreen": "labels"})
    long_df["id"] = long_df["id"].astype(str)
    long_df["text"] = long_df["text"].astype(str)
    if labelled:
        long_df["labels"] = long_df["labels"].astype("int64")
    return long_df.reset_index(drop=True)


def load_train(paths: list[Path]) -> pd.DataFrame:
    """Training examples; wide files are concatenated before melting (as in the released code)."""
    frames = [pd.read_csv(path) for path in paths]
    wide = [df for df in frames if not is_long_format(df)]
    parts = []
    if wide:
        parts.append(to_examples(pd.concat(wide, ignore_index=True), labelled=True))
    parts.extend(to_examples(df, labelled=True) for df in frames if is_long_format(df))
    return pd.concat(parts, ignore_index=True)


def make_dataset(train: pd.DataFrame, dev: pd.DataFrame, test: pd.DataFrame) -> DatasetDict:
    data = DatasetDict(
        {
            "train": Dataset.from_pandas(train, preserve_index=False),
            "validation": Dataset.from_pandas(dev, preserve_index=False),
            "test": Dataset.from_pandas(test, preserve_index=False),
        }
    )
    for split in data:
        if "labels" in data[split].column_names:
            features = data[split].features.copy()
            features["labels"] = Value("int64")
            data[split] = data[split].cast(features)
    return data


class FocalLossTrainer(Trainer):
    def __init__(self, *args: Any, class_weights: torch.Tensor | None = None, gamma: float = 2.0, alpha: float = 0.25, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights
        self.gamma = gamma
        self.alpha = alpha

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs["labels"]
        outputs = model(**inputs)
        logits = outputs.logits
        weights = self.class_weights.to(logits.device) if self.class_weights is not None else None
        ce_loss = F.cross_entropy(logits, labels, weight=weights, reduction="none")
        p_t = torch.exp(-ce_loss)
        loss = (self.alpha * (1.0 - p_t) ** self.gamma * ce_loss).mean()
        return (loss, outputs) if return_outputs else loss


@dataclass
class EvalState:
    language_by_split: dict[str, list[str]]


def build_compute_metrics(state: EvalState):
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        metrics = {"f1": f1_score(labels, preds, average="weighted")}
        # Trainer uses this function for validation during model selection.
        languages = state.language_by_split.get("validation")
        if languages is not None and len(languages) == len(labels):
            for language in sorted(set(languages)):
                mask = np.array([item == language for item in languages])
                metrics[f"f1_{language}"] = f1_score(labels[mask], preds[mask], average="weighted")
        return metrics

    return compute_metrics


def write_predictions(path: Path, splits: list[tuple[str, Dataset, np.ndarray]]) -> None:
    """Write the evaluator contract: split, id, prediction (+ probability)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "id", "prediction", "prob_evergreen"])
        writer.writeheader()
        for split_name, dataset, logits in splits:
            probs = torch.softmax(torch.tensor(logits, dtype=torch.float32), dim=-1).numpy()
            preds = probs.argmax(axis=-1)
            for row_id, pred, prob in zip(dataset["id"], preds, probs):
                writer.writerow(
                    {
                        "split": split_name,
                        "id": row_id,
                        "prediction": int(pred),
                        "prob_evergreen": float(prob[1]),
                    }
                )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", default="data/downloads/multilingual-e5-large-instruct")
    parser.add_argument("--train", type=Path, default=Path("data/evergreenqa/train.csv"))
    parser.add_argument("--train-synth", default="data/evergreenqa/train_synth.csv",
                        help='synthetic training split; pass "" to train without it')
    parser.add_argument("--dev", type=Path, default=Path("data/evergreenqa/dev.csv"))
    parser.add_argument("--test", type=Path, default=Path("data/evergreenqa/test.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/ege5_large"))
    parser.add_argument("--predictions", type=Path, default=Path("outputs/ege5_large/predictions.csv"))
    parser.add_argument("--epochs", type=float, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=4.676e-5)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    train_paths = [args.train, *([Path(args.train_synth)] if args.train_synth else [])]
    train_df = load_train(train_paths)
    # Evaluation splits are read verbatim (no "NA"/"null" -> NaN conversion of question texts).
    dev_df = to_examples(pd.read_csv(args.dev, dtype=str, keep_default_na=False), labelled=True)
    test_df = to_examples(pd.read_csv(args.test, dtype=str, keep_default_na=False), labelled=False)
    datasets = make_dataset(train_df, dev_df, test_df)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, local_files_only=args.local_files_only)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=2,
        trust_remote_code=True,
        local_files_only=args.local_files_only,
    )

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=args.max_length)

    tokenized = datasets.map(tokenize, batched=True)
    # Class weights exactly as in the released code (MultilingualClassifier.calculate_class_weights):
    # pandas value_counts() lists the classes by frequency, and that vector is passed to
    # cross_entropy as the per-class-index weight. With train + synth (12,803 evergreen vs
    # 11,606 mutable examples) this gives weight 0.953 to class 0 and 1.052 to class 1.
    class_counts = pd.Series(np.array(datasets["train"]["labels"])).value_counts()
    weights = class_counts.sum() / (len(class_counts) * class_counts)
    class_weights = torch.tensor(weights.values, dtype=torch.float32)
    print(f"[ege5] class counts {class_counts.to_dict()} -> loss weights by class index {class_weights.tolist()}", flush=True)

    state = EvalState(language_by_split={"validation": list(datasets["validation"]["language"])})
    train_args = TrainingArguments(
        output_dir=str(args.output_dir),
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        num_train_epochs=args.epochs,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        logging_steps=25,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_f1",
        greater_is_better=True,
        report_to="none",
        seed=args.seed,
        fp16=torch.cuda.is_available(),
    )
    # The paper trains one model with batch size 16 on one device. On a node that
    # exposes several GPUs the HF Trainer would wrap the model in DataParallel
    # (different numerics, multiplied batch, slower for this model size), so the
    # run is pinned to the first device regardless of how many are visible.
    _ = train_args.device
    if train_args.n_gpu > 1:
        print(f"[ege5] {train_args.n_gpu} GPUs visible; training on {train_args.device} only", flush=True)
        train_args._n_gpu = 1
    trainer = FocalLossTrainer(
        model=model,
        args=train_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        compute_metrics=build_compute_metrics(state),
        class_weights=class_weights,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )
    trainer.train()
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))

    dev_logits = trainer.predict(tokenized["validation"]).predictions
    test_logits = trainer.predict(tokenized["test"]).predictions
    write_predictions(
        args.predictions,
        [("dev", datasets["validation"], dev_logits), ("test", datasets["test"], test_logits)],
    )
    trainer.state.save_to_json(str(args.predictions.parent / "trainer_state.json"))

    metadata = {
        "method": "EG-E5",
        "base_model": args.model_name,
        "languages": LANGUAGES,
        "train_examples": int(len(datasets["train"])),
        "dev_examples": int(len(datasets["validation"])),
        "test_examples": int(len(datasets["test"])),
        "used_synthetic_split": bool(args.train_synth),
        "model_params_M": round(sum(p.numel() for p in trainer.model.parameters()) / 1_000_000, 3),
        "epochs": args.epochs,
        "learning_rate": args.lr,
        "batch_size": args.batch_size,
        "seed": args.seed,
    }
    metadata_path = args.predictions.parent / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
