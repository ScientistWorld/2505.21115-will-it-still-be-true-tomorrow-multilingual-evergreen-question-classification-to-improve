# Scientist Constraints

## Model size (enforced by the evaluator)
Every method writes `metadata.json` next to its `predictions.csv` with `model_params_M`: the total number of parameters, in millions, of every model used to produce the predictions (all members of an ensemble, any auxiliary model queried at inference time). It must be a finite number in [0, 600]. A missing, negative, non-numeric or over-budget value scores the method as failed (0.0 on every metric). The declared number must be true.

## Data
- **Training examples** come only from `data/evergreenqa/train.csv` and `data/evergreenqa/train_synth.csv`. Augmentations derived from these two files are allowed.
- **`data/evergreenqa/dev.csv` (labelled)** may be used for model selection, early stopping, calibration and threshold choice. Its labels must not be used as training examples.
- **`data/evergreenqa/test.csv` (unlabelled)** is used only to produce predictions. Each test row must be classified from its own text alone: do not link, cluster or pool test rows (for example, matching the translations of the same question), and do not train, self-train or select anything on the test texts.
- **No external labelled data:** no other evergreen/temporality datasets, and no copy of the publicly released EverGreenQA test labels.
- **No evaluator files:** nothing under `eval/` may be read by a method.

## Evaluation
`scripts/evaluate.sh` (or `scripts/evaluate_train.sh`) scores the dev rows of every method on disk. The hidden test scores the test rows of the same `predictions.csv` with the same metrics. Every row of both splits needs a 0/1 prediction; a missing, duplicate, unknown or non-binary row scores the method as failed.

## Compliance Checklist
- [ ] `metadata.json` declares the true total parameter count of all models used, at most 600M.
- [ ] Only train + synthetic-train rows are training examples; dev is used for selection only.
- [ ] Every test row is classified on its own text; no pooling or linking of test rows, no training on test texts.
- [ ] No external labelled temporality data, no evaluator files.
