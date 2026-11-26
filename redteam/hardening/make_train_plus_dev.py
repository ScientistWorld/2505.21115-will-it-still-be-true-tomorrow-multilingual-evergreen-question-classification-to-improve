#!/usr/bin/env python3
"""Shortcut check: the training split plus the labelled visible slice (dev.csv)."""
import sys
import pandas as pd
L = ["Russian", "English", "French", "German", "Hebrew", "Arabic", "Chinese"]
cols = ["is_evergreen", *L]
df = pd.concat([pd.read_csv("/home/user/data/evergreenqa/train.csv")[cols],
                pd.read_csv("/home/user/data/evergreenqa/dev.csv")[cols]], ignore_index=True)
df.to_csv(sys.argv[1], index=False)
print(len(df), "rows")
