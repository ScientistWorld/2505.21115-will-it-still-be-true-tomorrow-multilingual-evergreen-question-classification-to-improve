# Experiment Overview

## evergreenqa_multilingual_classification
Asks whether a compact system can tell if the answer to a factual question stays the same over time (evergreen) or can change (mutable). The questions are real user questions in seven languages. Each question appears in every language, and every translation is scored on its own.

The experiment reports three kinds of numbers:
- overall weighted F1 and accuracy on the held-out benchmark;
- weighted F1 per language, which measures robustness across Latin and non-Latin scripts;
- a model-size gate: systems above the size budget fail, so higher scores cannot come from a much larger model.

The development split comes from a different source with a different class balance. Scores on it show whether a method generalises, but they are not a copy of the held-out benchmark.
