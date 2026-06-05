# Paper's Method

## Key Contribution
The paper introduces EverGreenQA, a multilingual dataset for evergreen question classification, and EG-E5, a lightweight multilingual classifier that outperforms prompted LLMs and prior temporality heuristics on this task.

## Approach
EG-E5 fine-tunes a multilingual E5 encoder as a binary sequence classifier. The released training pipeline converts multilingual rows into language-specific text examples, trains one classifier across all seven languages, uses the released train plus synthetic training split, validates on the dev split, and evaluates weighted F1 on the held-out test split.

The reported best model uses `intfloat/multilingual-e5-large-instruct`, learning rate 4.676e-5, batch size 16, warmup 500, weight decay 0.01, early stopping, and focal loss with class weighting.

## Main Claims
Primary claim: a fine-tuned multilingual E5 classifier can identify evergreen questions better than general-purpose prompted LLMs and prior methods while remaining lightweight.

Secondary claims: evergreen probability helps self-knowledge estimation, QA datasets contain non-trivial mutable-question fractions, and evergreen predictions correlate strongly with GPT-4o retrieval behavior.
