# Paper's Method

## Key Contribution
The paper introduces EverGreenQA, a multilingual dataset for evergreen question classification, and EG-E5, a lightweight multilingual classifier that outperforms prompted LLMs and prior temporality heuristics on this task.

## Approach
EG-E5 fine-tunes a multilingual E5 encoder as a binary sequence classifier.
- The released training pipeline converts multilingual rows into language-specific text examples and trains one classifier across all seven languages.
- It trains on the released train plus synthetic training split, validates each epoch on the dev split (FreshQA-derived), and keeps the epoch with the best dev weighted F1.

Settings, from the paper's Appendix A and the released code:
- model `intfloat/multilingual-e5-large-instruct`;
- 10 epochs with early stopping (patience 3);
- learning rate 4.676e-5, batch size 16, warmup 500, weight decay 0.01, max length 128, fp16;
- focal loss (gamma 2, alpha 0.25) with per-class weights computed as in the released code.

`method/train_ege5.py` implements this. `scripts/method.sh` runs it.

## Main Claims
Primary claim: a fine-tuned multilingual E5 classifier can identify evergreen questions better than general-purpose prompted LLMs and prior methods while remaining lightweight.

Secondary claims: evergreen probability helps self-knowledge estimation, QA datasets contain non-trivial mutable-question fractions, and evergreen predictions correlate strongly with GPT-4o retrieval behavior.
