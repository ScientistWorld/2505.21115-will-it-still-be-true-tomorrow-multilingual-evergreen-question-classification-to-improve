# Research Direction

## Research Problem
The research problem is multilingual classification of factual questions by answer temporality: stable evergreen answers versus mutable answers that can change over time.

## Core Contribution
The paper's central contribution is a compact multilingual classifier for evergreen detection, trained on a curated multilingual dataset and evaluated against LLM prompting and heuristic prior methods. Improvements should stay focused on this temporality-classification problem.

## Approach Scope
Scientist agents should improve classifier-based evergreen detection. In-scope changes include training objectives, calibration, multilingual sampling, thresholding, data augmentation derived from the provided training split, and parameter-efficient adaptation of the allowed encoder.

## Out of Bounds
Using web search at evaluation time, calling paid APIs, replacing the task with answer verification, or using a much larger generative model as the main classifier sidesteps the paper's claim. Training on the held-out test set or external labeled temporality datasets is also out of bounds for the comparable benchmark.
