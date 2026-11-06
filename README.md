# Will It Still Be True Tomorrow? Multilingual Evergreen Question Classification to Improve Trustworthy QA

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2505.21115"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2505.21115-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2505.21115](https://arxiv.org/abs/2505.21115) |
|:---|:---|
| **Domain** | NLP / Trustworthy Question Answering |
| **TL;DR** | The paper studies whether factual questions have stable or time-varying answers and trains a multilingual E5 classifier for that binary temporality task. |

## Summary

The paper introduces EverGreenQA, a seven-language dataset of factual questions labeled as evergreen or mutable. It benchmarks prompted LLMs and uncertainty signals, then trains EG-E5, a multilingual E5 sequence classifier. EG-E5 is the strongest reported classifier on the main weighted-F1 benchmark and is also used to analyze QA dataset filtering, self-knowledge estimation, and retrieval behavior.

## Problem

Given a factual user question in one of several languages, predict whether its answer is temporally stable or likely to change over time. The label space is binary: evergreen questions have answers that almost never change, while mutable questions have answers that can change over several years or less.

## The paper's method

The paper introduces EverGreenQA, a multilingual dataset for evergreen question classification, and EG-E5, a lightweight multilingual classifier that outperforms prompted LLMs and prior temporality heuristics on this task.

## Key results of the paper

- EG-E5 reports 0.906 average weighted F1 on the multilingual test split.
- The random baseline is reported at 0.637 weighted F1.
- The paper reports strong per-language EG-E5 performance across Latin and non-Latin scripts.

## Run it

```bash
pip install sciworld
sw research 2505.21115 --mode innovate --agent claude-code
sw evaluate 2505.21115
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

