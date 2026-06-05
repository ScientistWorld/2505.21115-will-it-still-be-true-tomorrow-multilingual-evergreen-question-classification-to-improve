# Scientist Constraints

## Model
The primary comparable setting uses `intfloat/multilingual-e5-large-instruct` as the base encoder. A scientist may change the fine-tuning procedure around this encoder, but switching to a substantially larger generative LLM or an ensemble of large LLMs is not comparable to the paper's lightweight-classifier claim.

## Data
Use only the provided EverGreenQA train, synthetic-train, dev, and test splits in `data/evergreenqa`. The test split must not be used for training, model selection, prompt construction, or threshold tuning. External labeled temporality datasets are not allowed for the main comparable score.

## Evaluation
Predictions must be scored by `scripts/evaluate.sh` using the fixed output format. Evaluation must include all seven language columns from `data/evergreenqa/test.csv`; reporting only English is not comparable.

## Compliance Checklist
- [ ] Base model is not larger than `intfloat/multilingual-e5-large-instruct` for the main comparable score.
- [ ] No external labeled temporality data is used for training or validation.
- [ ] `data/evergreenqa/test.csv` is used only for final evaluation.
- [ ] Scores are produced by `scripts/evaluate.sh` over all seven languages.
