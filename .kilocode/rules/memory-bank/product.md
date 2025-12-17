# Product Context

## Why this project exists
nanoGPT is a repository designed to be the simplest, fastest way to train and finetune medium-sized GPT models. It serves as an educational resource and a practical starting point for researchers and hobbyists interested in Large Language Models (LLMs). It prioritizes simplicity and readability of code ("teeth over education" compared to minGPT) while still being performant enough to reproduce GPT-2 results.

## Problems it solves
- **Complexity of LLM Training**: Mainstream libraries can be overly complex and abstract. nanoGPT provides a transparent, hackable implementation in essentially two files (`train.py` and `model.py`).
- **Resource Accessibility**: It allows training smaller models on consumer hardware (even CPUs or MacBooks) while scaling up to reproduce GPT-2 on GPU nodes.
- **Educational Gap**: It bridges the gap between theoretical understanding of Transformers and practical implementation of training loops, data loading, and model definition.

## How it should work
- **Training**: Users can train models from scratch on custom datasets (e.g., Shakespeare, OpenWebText).
- **Finetuning**: Users can load pretrained GPT-2 weights (from OpenAI) and finetune them on new data.
- **Inference/Sampling**: Users can generate text samples from trained or pretrained models.
- **Configuration**: The project uses a simple configuration system where parameters in `train.py` can be overridden by config files or command-line arguments.

## User experience goals
- **Simplicity**: The codebase should remain small (approx. 300 lines for the model, 300 for training), readable, and free of heavy abstractions.
- **Hackability**: Users should feel comfortable modifying the code to experiment with new ideas.
- **Performance**: Despite simplicity, it should support modern optimizations like PyTorch 2.0 compilation, Flash Attention, and DDP (Distributed Data Parallel) for efficient training.
- **Out-of-the-box Functionality**: It should be easy to get started with minimal setup, providing working examples for common datasets.