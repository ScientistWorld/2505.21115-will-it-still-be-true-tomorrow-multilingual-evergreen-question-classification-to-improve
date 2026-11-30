# Evaluation

## Metrics
- **Primary metric:** weighted F1 for binary evergreen (1) vs mutable (0) classification, over every (question, language) row of the test split. Each class is weighted by its support.
- **Per-language weighted F1:** for Russian, English, French, German, Hebrew, Arabic and Chinese.
- **Accuracy:** secondary.

Model size is a hard constraint. A method must declare at most 600M parameters in total, across all models it uses, or it is scored as failed (0.0 on every metric).

## Data and protocol
- **`data/evergreenqa/train.csv` and `train_synth.csv`:** wide CSVs, one row per question with one column per language, labelled. These are the training data.
- **`data/evergreenqa/dev.csv`:** long format (`id, language, text, is_evergreen`), labelled. A validation split from a different source, with about 33% evergreen.
- **`data/evergreenqa/test.csv`:** long format (`id, language, text`), unlabelled. 1,270 questions × 7 languages = 8,890 rows, about 75% evergreen. The ids are opaque and the rows shuffled, so each row stands on its own.

A method writes `outputs/<method>/predictions.csv` with columns `split, id, prediction`. It has one row for every row of `dev.csv` (`split=dev`) and of `test.csv` (`split=test`), and `prediction` is 0 or 1. It also writes `outputs/<method>/metadata.json` with `{"model_params_M": <total parameters in millions>}`.

- **`scripts/evaluate.sh` / `scripts/evaluate_train.sh`:** score the dev rows of every method on disk.
- **Hidden test:** scores the test rows with the same metrics.

Neither script trains a model or imports from `method/`.

## Baselines and Targets
- **Majority class:** always predicting the majority class gives weighted F1 0.638 on the test split. This is the level of the paper's reported "random baseline", 0.637.
- **Paper's best system:** 0.906 average weighted F1 on the multilingual test split. Per language: 0.910 Russian, 0.913 English, 0.909 French, 0.910 German, 0.904 Hebrew, 0.900 Arabic and 0.897 Chinese.
- **Gym reference:** that system, retrained here at the paper's settings. Its scores are in `scoring/scores_test.json`.
