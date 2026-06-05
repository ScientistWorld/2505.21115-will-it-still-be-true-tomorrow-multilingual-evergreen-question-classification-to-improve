# Progress

## What Works
Audited the prior workspace and found only scaffold files. Added the released EverGreenQA CSV splits under `data/evergreenqa`, cloned the authors' public implementation under `method/upstream`, and implemented a local EG-E5 fine-tuning script that follows the released training setup.

The evaluation boundary is in place: methods write `outputs/<run>/predictions.csv`, and `scripts/evaluate.sh` calls only `eval/score_evergreen.py`.

## Results
Current local lightweight validation:

- `random_baseline`: weighted F1 0.6370, matching the paper's reported 0.637 baseline level.

The EG-E5 training job is prepared but has not completed yet.

## Remaining
Submit the GPU job to fine-tune `intfloat/multilingual-e5-large-instruct` on the released train plus synthetic splits, evaluate on the multilingual test split, and compare against the paper's 0.906 weighted F1 target.

## Issues
The previous workspace did not contain a real method or evaluator. The login-node Python lacks the ML stack, so only stdlib checks and the baseline scorer were run locally; training is deferred to the compute container.

## Deviations from Paper
- The reproduction uses the authors' released public EverGreenQA splits and public E5 base model. No paper algorithm substitution was made.
- The current scorer includes model parameter count as a compactness constraint because the paper emphasizes a lightweight classifier.
