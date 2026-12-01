# Evaluation Targets

All targets live in the single scored experiment `evergreenqa_multilingual_classification`. They are computed from the 0/1 predictions in `outputs/<method>/predictions.csv`. Development runs use the labelled dev split (`scripts/evaluate.sh`, `scripts/evaluate_train.sh`). The hidden test (`scripts/evaluate_test.sh`) uses all 1,270 test questions × 7 languages.

## Primary
- **`weighted_f1`** (higher is better): support-weighted F1 of the evergreen/mutable labels over every (question, language) row.

## Secondary
- **`weighted_f1_<language>`** (higher is better), one for each of Russian, English, French, German, Hebrew, Arabic and Chinese. Cross-language robustness: a method must work in every language, not only English.
- **`accuracy`** (higher is better).

## Constraint
- **Model size:** at most 600M parameters in total, declared in `metadata.json`. This is a pass/fail gate, not a ranked metric. A method over the budget, or one that breaks the prediction contract, is scored 0.0 on every metric above.

## Reference points (hidden test)
- **Majority-class baseline:** weighted F1 0.637, the level of the paper's "random baseline" (0.637).
- **Gym reference:** the paper's best classifier, retrained with the paper's settings. The seed is the median of 5. Its scores are in `scoring/scores_test.json`.
- **Paper:** 0.906 average weighted F1.
