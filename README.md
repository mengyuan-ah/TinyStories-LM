# Standard Transformer LM from scratch
A standard Transformer language model project from scratch based on [cs336_spring2025_assignment1_basics.pdf](./cs336_spring2025_assignment1_basics.pdf)

## What's included
1. Byte-pair encoding (BPE) tokenizer and trained results
2. Transformer language model (LM)
3. The cross-entropy loss function and the AdamW optimizer
4. The training loop, with support for serializing and loading model and optimizer state
5. Component tests

## Run tests
```
uv run pytest
```

## Data
TinyStories from Huggingface [here](https://huggingface.co/datasets/roneneldan/TinyStories)