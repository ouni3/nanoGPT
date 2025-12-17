# System Architecture

## System Overview
nanoGPT is a lightweight, hackable implementation of GPT (Generative Pre-trained Transformer) models using PyTorch. The system is designed around two main files: `train.py` for training and `model.py` for the model definition. It supports training from scratch, finetuning, and inference, with a focus on code readability and simplicity.

## Core Components

### 1. Model Definition (`model.py`)
The heart of the project, defining the GPT architecture.
- **`GPT` Class**: The main model class, inheriting from `nn.Module`.
    - Handles embedding layers (`wte`, `wpe`), dropout, transformer blocks, and the final layer norm.
    - `from_pretrained()`: Class method to load OpenAI's GPT-2 weights.
    - `configure_optimizers()`: Setup for AdamW optimizer, separating weight decay for 2D parameters.
    - `generate()`: Inference loop for text generation.
- **`Block` Class**: Represents a single Transformer block.
    - Contains `LayerNorm`, `CausalSelfAttention`, and `MLP`.
- **`CausalSelfAttention` Class**: Implements multi-head self-attention with causal masking.
    - Supports Flash Attention (if available in PyTorch 2.0) or standard manual attention.
- **`MLP` Class**: Feed-forward network with GELU activation.
- **`GPTConfig` Data Class**: Stores hyperparameters (vocab size, block size, n_layer, etc.).

### 2. Training Pipeline (`train.py`)
Manages the training process, including data loading, model instantiation, and optimization.
- **Configuration**: Uses global variables as configuration, overridden by `configurator.py`.
- **Data Loading**: Loads pre-tokenized binary files (`train.bin`, `val.bin`) using `numpy.memmap` for efficiency.
- **Initialization**: Can initialize from scratch, resume from a checkpoint, or load pretrained GPT-2 weights.
- **Training Loop**:
    - Supports Distributed Data Parallel (DDP) for multi-GPU training.
    - Uses mixed precision (bfloat16/float16) with `torch.amp`.
    - Implements gradient accumulation.
    - Logs metrics to WandB (optional) and console.
    - Saves checkpoints to `out_dir`.

### 3. Configuration System (`configurator.py`)
A lightweight configuration mechanism.
- Parses command-line arguments and configuration files (Python scripts in `config/`).
- Overrides global variables in the calling script (`train.py`, `sample.py`) using `exec()`.

### 4. Data Preparation (`data/`)
Scripts to prepare datasets for training.
- **`prepare.py`**: Tokenizes raw text data using `tiktoken` (for BPE) or character-level mapping.
- Saves data as raw binary files (`train.bin`, `val.bin`) containing sequences of integer token IDs.
- Examples: `data/shakespeare_char`, `data/openwebtext`.

### 5. Inference (`sample.py`)
Script for generating text from trained models.
- Loads a model from a checkpoint or pretrained weights.
- Encodes the prompt, runs the `generate()` method, and decodes the output.

## Data Flow
1. **Raw Data** -> `prepare.py` -> **Tokenized Binary Data** (`.bin`)
2. **Configuration** (`config/*.py` + CLI args) -> `configurator.py` -> **Runtime Config**
3. **Runtime Config** + **Binary Data** -> `train.py` -> **Model Checkpoints** (`.pt`)
4. **Model Checkpoint** / **Prompt** -> `sample.py` -> **Generated Text**

## Directory Structure
- `assets/`: Images for README.
- `config/`: Configuration files for different training runs (e.g., `train_gpt2.py`, `finetune_shakespeare.py`).
- `data/`: Dataset directories with preparation scripts.
- `model.py`: GPT model definition.
- `train.py`: Training script.
- `sample.py`: Sampling script.
- `bench.py`: Benchmarking script.
- `configurator.py`: Config parsing utility.