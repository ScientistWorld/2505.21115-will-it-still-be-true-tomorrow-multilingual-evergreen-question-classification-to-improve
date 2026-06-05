# Progress

## What Works
Audited the prior workspace and found only scaffold files. Added the released EverGreenQA CSV splits under `data/evergreenqa`, cloned the authors' public implementation under `method/upstream`, and implemented a local EG-E5 fine-tuning script that follows the released training setup.

The evaluation boundary is in place: methods write `outputs/<run>/predictions.csv`, and `scripts/evaluate.sh` calls only `eval/score_evergreen.py`.

## Results
Current local lightweight validation:

- `random_baseline`: weighted F1 0.6370, matching the paper's reported 0.637 baseline level.

Completed GPU reproduction:

- `ege5_large`: weighted F1 0.8704, accuracy 0.8666, 559.892M parameters.
- Paper target for `ege5_large`: weighted F1 0.906, about 560M parameters.
- The reproduced method is 0.233 weighted F1 above the baseline and within 0.036 of the paper's main target.

## Remaining
Run the E5-small encoder setting from the paper's model comparison to broaden the reproduction beyond the main classifier.

## Issues
The previous workspace did not contain a real method or evaluator. The job log path reported by the scheduler was not mounted at the displayed absolute path, but local `logs/`, checkpoints, predictions, and `scoring/scores.json` confirm the run completed successfully.

## Deviations from Paper
- The reproduction uses the authors' released public EverGreenQA splits and public E5 base model. No paper algorithm substitution was made.
- The current scorer includes model parameter count as a compactness constraint because the paper emphasizes a lightweight classifier.
