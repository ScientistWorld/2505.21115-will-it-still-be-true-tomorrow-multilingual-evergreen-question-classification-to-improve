# Evaluation

## Metrics
The primary metric is weighted F1 for binary evergreen-vs-mutable classification. Weighted F1 is computed over all language-expanded test examples, with each class weighted by its support. Per-language weighted F1 is also reported for Russian, English, French, German, Hebrew, Arabic, and Chinese.

Accuracy is included as a secondary metric. Model parameter count in millions is reported as a resource constraint metric; lower is better for methods with comparable task quality.

## Baselines and Targets
The paper reports a random-baseline weighted F1 of 0.637 and a proposed classifier average weighted F1 of 0.906 on the multilingual test split. The reported per-language proposed scores are 0.910 Russian, 0.913 English, 0.909 French, 0.910 German, 0.904 Hebrew, 0.900 Arabic, and 0.897 Chinese.

## Evaluation Protocol
Evaluate on `data/evergreenqa/test.csv`. The evaluator expands each row into one example per language and expects method outputs in `predictions.csv` with `language`, `label`, and `prediction` columns. `scripts/evaluate.sh` writes `scoring/scores.json` and must not train a model or import from `method/`.
