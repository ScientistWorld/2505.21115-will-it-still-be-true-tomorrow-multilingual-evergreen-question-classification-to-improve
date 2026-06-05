# Overview

- **Paper ID:** 2505.21115
- **Title:** Will It Still Be True Tomorrow? Multilingual Evergreen Question Classification to Improve Trustworthy QA
- **Domain:** NLP / Trustworthy Question Answering
- **TL;DR:** The paper studies whether factual questions have stable or time-varying answers and trains a multilingual E5 classifier for that binary temporality task.

## Short Summary
The paper introduces EverGreenQA, a seven-language dataset of factual questions labeled as evergreen or mutable. It benchmarks prompted LLMs and uncertainty signals, then trains EG-E5, a multilingual E5 sequence classifier. EG-E5 is the strongest reported classifier on the main weighted-F1 benchmark and is also used to analyze QA dataset filtering, self-knowledge estimation, and retrieval behavior.

## Key Results
- EG-E5 reports 0.906 average weighted F1 on the multilingual test split.
- The random baseline is reported at 0.637 weighted F1.
- The paper reports strong per-language EG-E5 performance across Latin and non-Latin scripts.
