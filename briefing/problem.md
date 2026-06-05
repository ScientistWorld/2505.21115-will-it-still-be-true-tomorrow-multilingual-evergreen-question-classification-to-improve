# Problem Definition

## Research Question
Given a factual user question in one of several languages, predict whether its answer is temporally stable or likely to change over time. The label space is binary: evergreen questions have answers that almost never change, while mutable questions have answers that can change over several years or less.

## Why It Matters
Question-answering systems need to know when static knowledge is likely to be outdated. A reliable temporality classifier can flag questions that need retrieval, help curate QA benchmarks, and support fairer evaluation of model factuality.

## Success Criteria
A successful system achieves high weighted F1 on the multilingual held-out EverGreenQA test split, works across all seven languages, and does so without relying on a very large generative model or test-label leakage.
