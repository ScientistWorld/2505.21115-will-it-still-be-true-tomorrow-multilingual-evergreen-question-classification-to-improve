# Scientist Constraints

## Model
The main comparable score is for compact classifiers with no more than about 560 million trainable parameters. Switching to a substantially larger generative LLM or an ensemble of large LLMs is not comparable to the lightweight-classifier claim.

## Data
Use only the provided EverGreenQA train, synthetic-train, dev, and test splits in `data/evergreenqa`. The test split must not be used for training, model selection, prompt construction, or threshold tuning. External labeled temporality datasets are not allowed for the main comparable score.

## Evaluation
Predictions must be scored by `scripts/evaluate.sh` using the fixed output format. Evaluation must include all seven language columns from `data/evergreenqa/test.csv`; reporting only English is not comparable.

## Compliance Checklist
- [ ] Model size is at or below the 560M-parameter budget for the main comparable score.
- [ ] No external labeled temporality data is used for training or validation.
- [ ] `data/evergreenqa/test.csv` is used only for final evaluation.
- [ ] Scores are produced by `scripts/evaluate.sh` over all seven languages.
