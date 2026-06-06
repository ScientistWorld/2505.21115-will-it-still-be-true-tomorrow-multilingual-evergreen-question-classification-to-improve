# Research Direction

## Research Problem
The research problem is multilingual classification of factual questions by answer temporality: stable evergreen answers versus mutable answers that can change over time.

## Core Contribution
The paper's central contribution is a compact multilingual system for evergreen detection, trained on a curated multilingual dataset and evaluated against larger prompted systems and heuristic prior methods. Improvements should stay focused on this temporality-classification problem.

## Approach Scope
Scientist agents should improve question-text-based evergreen detection under the fixed data and model-size constraints. In-scope changes include feature design, calibration, multilingual sampling, thresholding, data augmentation derived only from the provided training split, and model-selection strategies within the allowed resource budget.

## Out of Bounds
Using web search at evaluation time, calling paid APIs, replacing the task with answer verification, or using a much larger generative model as the main classifier sidesteps the paper's claim. Training on the held-out test set or external labeled temporality datasets is also out of bounds for the comparable benchmark.
