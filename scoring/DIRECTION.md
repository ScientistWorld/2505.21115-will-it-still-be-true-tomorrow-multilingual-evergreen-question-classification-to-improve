# Research Direction

## Research Problem
The research problem is multilingual classification of factual questions by answer temporality: stable evergreen answers versus mutable answers that can change over time.

## Core Contribution
The paper's central contribution is a compact multilingual system for evergreen detection, trained on a curated multilingual dataset and evaluated against larger prompted systems and heuristic prior methods. Improvements should stay focused on this temporality-classification problem.

## Approach Scope
Scientist agents should improve question-text-based evergreen detection under the fixed data and model-size constraints. In scope:
- model choice within the 600M-parameter budget, including ensembles whose total size is in budget;
- training objectives and optimisation;
- multilingual sampling;
- data augmentation derived only from the provided training splits;
- calibration and thresholding on the dev split;
- model-selection strategies.

## Out of Bounds
These sidestep the paper's claim:
- using web search or external labelled data, including the public release of the test labels;
- calling paid APIs, or using a generative model above the size budget as the classifier;
- replacing the task with answer verification;
- training on the dev labels or on the test texts;
- linking or pooling test rows, for example the seven translations of a question, instead of classifying each row on its own;
- declaring a smaller model than the one actually used.
