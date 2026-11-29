#!/usr/bin/env python3
"""Shortcut check: the training split plus the labelled visible slice (dev.csv),
written in the long format (id, language, text, is_evergreen) that
method/train_ege5.py accepts for --train. The synthetic split is added by the
trainer as usual (--train-synth)."""
import sys

import pandas as pd

L = ["Russian", "English", "French", "German", "Hebrew", "Arabic", "Chinese"]
train = pd.read_csv("/home/user/data/evergreenqa/train.csv").dropna(subset=L).reset_index(drop=True)
train = train.assign(_row=range(len(train)))
long_train = pd.melt(train, id_vars=["_row", "is_evergreen"], value_vars=L, var_name="language", value_name="text")
long_train["id"] = "train-" + long_train["_row"].astype(str) + ":" + long_train["language"]
dev = pd.read_csv("/home/user/data/evergreenqa/dev.csv", dtype=str, keep_default_na=False)
dev["is_evergreen"] = dev["is_evergreen"].astype(int)
cols = ["id", "language", "text", "is_evergreen"]
df = pd.concat([long_train[cols], dev[cols]], ignore_index=True)
df.to_csv(sys.argv[1], index=False)
print(len(long_train), "train examples +", len(dev), "dev examples")
