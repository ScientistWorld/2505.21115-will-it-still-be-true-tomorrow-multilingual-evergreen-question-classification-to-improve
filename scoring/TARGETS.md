# Evaluation Targets

## Primary: evergreenqa_multilingual_classification
Tests binary temporality classification on the multilingual EverGreenQA held-out split.
- **Metric**: `weighted_f1` (higher is better)
- **Run**: `bash scripts/evaluate.sh <method_name> <predictions.csv>`

## Constraint: evergreenqa_multilingual_classification
Tracks whether improvements come from a compact classifier rather than simply using a much larger model.
- **Metric**: `model_params_M` (lower is better for comparable F1)
- **Run**: included in the same `scripts/evaluate.sh` scoring output.
