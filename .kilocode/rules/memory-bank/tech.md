# Technical Stack

## Core Technologies
- **Python**: Primary programming language (3.x).
- **PyTorch**: Deep learning framework.
    - Uses `torch.nn` for model components.
    - Uses `torch.optim` for optimization (AdamW).
    - Uses `torch.distributed` for multi-GPU training (DDP).
    - Uses `torch.compile` (PyTorch 2.0) for JIT compilation.
    - Uses `torch.amp` for mixed precision training.
- **NumPy**: Used for memory-mapped data loading and array manipulation.

## Dependencies
- **`torch`**: The deep learning library.
- **`numpy`**: Scientific computing.
- **`transformers`**: HuggingFace library, used for loading pretrained GPT-2 weights and tokenizers (optional for training, needed for weight loading).
- **`datasets`**: HuggingFace datasets library (used in `prepare.py` for OpenWebText).
- **`tiktoken`**: OpenAI's fast BPE tokenizer (used in `prepare.py`).
- **`wandb`**: Weights & Biases for experiment tracking (optional).
- **`tqdm`**: Progress bars.

## Development Environment
- **Hardware**:
    - Supports CUDA-enabled GPUs (recommended: NVIDIA A100 for large models).
    - Supports Apple Silicon (MPS) via `--device=mps`.
    - Supports CPU (slower, for testing/debugging).
- **Operating System**: Linux (preferred for DDP), macOS, Windows (with limitations on `torch.compile`).

## Technical Constraints & Design Choices
- **Minimal Abstraction**: The project intentionally avoids heavy boilerplate or complex trainer classes to remain educational and hackable.
- **Configuration via `exec()`**: Uses `configurator.py` to inject variables into the global scope. This is non-standard but simplifies the codebase by avoiding nested config objects.
- **Binary Data Format**: Uses raw `uint16` binary files for datasets to enable fast memory-mapped loading without parsing overhead.
- **Flash Attention**: Leverages PyTorch 2.0's scaled dot product attention for performance when available.