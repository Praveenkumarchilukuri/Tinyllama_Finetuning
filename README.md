# TinyLlama LoRA Fine-Tuning Pipeline

End-to-end pipeline for fine-tuning, optimizing, and deploying a small language model locally.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-red)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-yellow)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Overview

This project demonstrates a complete LLM fine-tuning workflow using industry-standard tools:

1. **Fine-Tune** TinyLlama 1.1B using LoRA adapters (99% parameter reduction)
2. **Track** experiments with Weights & Biases
3. **Optimize** via GGUF conversion and Q4_K_M quantization (3x size reduction)
4. **Deploy** locally with FastAPI and streaming support

## Architecture

```
                    Training Pipeline
    ┌──────────────────────────────────────────────┐
    │                                              │
    │   dataset.json ──> prepare_data.py           │
    │        │                │                    │
    │        └──> format_instruction()             │
    │                    │                         │
    │              train.py (SFTTrainer)           │
    │              │        │        │             │
    │          QLoRA    LoRA r=16   W&B            │
    │              │        │      Tracking        │
    │              └────────┘                      │
    │                   │                          │
    │          LoRA Adapter Weights                │
    └──────────────┬───────────────────────────────┘
                   │
                   ▼
    ┌──────────────────────────────────────────────┐
    │          Optimization Pipeline               │
    │                                              │
    │   Merge LoRA ──> HF Model ──> GGUF ──> Q4   │
    │   (~2.2 GB)              (~2.2 GB)  (~700MB) │
    └──────────────┬───────────────────────────────┘
                   │
                   ▼
    ┌──────────────────────────────────────────────┐
    │          Deployment                          │
    │                                              │
    │   GGUF Model ──> llama.cpp ──> FastAPI       │
    │                                  │           │
    │                    POST /generate             │
    │                    POST /generate/stream      │
    │                    GET  /health               │
    └──────────────────────────────────────────────┘
```

## Project Structure

```
Tinyllama Finetuning/
├── data/
│   └── dataset.json              # 50 instruction-response training pairs
├── training/
│   ├── config.py                 # All hyperparameters & configurations
│   ├── prepare_data.py           # Dataset loading & chat template formatting
│   └── train.py                  # LoRA fine-tuning with SFTTrainer
├── models/
│   ├── convert_to_gguf.py        # Merge LoRA + GGUF conversion guide
│   └── README.md                 # Quantization methods explained
├── api/
│   ├── server.py                 # FastAPI + streaming inference API
│   └── schemas.py                # Pydantic request/response models
├── utils/
│   ├── logger.py                 # Colored logging with file output
│   └── helpers.py                # Timer, GPU utils, parameter counting
├── requirements.txt              # Training dependencies
├── requirements-api.txt          # API deployment dependencies
├── setup_guide.md                # Detailed setup instructions
└── README.md                     # This file
```

## Quick Start

### 1. Setup Environment

```bash
# Create virtual environment
conda create -n tinyllama python=3.11 -y
conda activate tinyllama

# Install PyTorch (adjust for your CUDA version)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install dependencies
pip install -r requirements.txt
```

### 2. Train the Model

```bash
# Preview dataset
python training/prepare_data.py

# Start LoRA fine-tuning (with W&B tracking)
wandb login
python training/train.py
```

### 3. Optimize

```bash
# Merge LoRA and get GGUF conversion instructions
python models/convert_to_gguf.py
```

### 4. Deploy API

```bash
pip install -r requirements-api.txt
set MODEL_PATH=outputs/gguf/tinyllama-finetuned-Q4_K_M.gguf
uvicorn api.server:app --host 0.0.0.0 --port 8000
```

### 5. Test

```bash
# Standard request
curl -X POST http://localhost:8000/generate ^
  -H "Content-Type: application/json" ^
  -d "{\"prompt\": \"What is machine learning?\", \"max_tokens\": 256}"

# Streaming request
curl -X POST http://localhost:8000/generate/stream ^
  -H "Content-Type: application/json" ^
  -d "{\"prompt\": \"Explain neural networks\", \"max_tokens\": 256}" -N
```

## Key Technical Details

### LoRA Configuration

| Parameter       | Value   | Purpose                                    |
|-----------------|---------|---------------------------------------------|
| Rank (r)        | 16      | Adapter dimensionality                      |
| Alpha           | 32      | Scaling factor (2x rank)                    |
| Dropout         | 0.05    | Regularization                              |
| Target Modules  | All 7   | q/k/v/o/gate/up/down projections            |
| Trainable Params| ~8-10M  | vs ~1.1B total (99%+ reduction)             |

### Training Configuration

| Parameter              | Value          |
|------------------------|----------------|
| Base Model             | TinyLlama 1.1B Chat v1.0 |
| Quantization (training)| QLoRA (NF4)    |
| Epochs                 | 3              |
| Effective Batch Size   | 16 (4 x 4 accumulation) |
| Learning Rate          | 2e-4 (cosine)  |
| Optimizer              | Paged AdamW 32-bit |
| Max Sequence Length     | 512 tokens     |

### Quantization Results

| Format   | Size     | Quality Impact | Use Case           |
|----------|----------|----------------|--------------------|
| FP16     | ~2.2 GB  | None           | Baseline           |
| Q4_K_M   | ~700 MB  | Minimal (~2-5%)| Recommended deploy |

## API Reference

### POST /generate

Standard single-response generation.

**Request:**
```json
{
  "prompt": "Explain what an API is",
  "max_tokens": 256,
  "temperature": 0.7,
  "top_p": 0.9,
  "top_k": 40
}
```

**Response:**
```json
{
  "response": "An API (Application Programming Interface) is...",
  "tokens_used": 142,
  "latency_ms": 89.3,
  "model": "tinyllama-finetuned-Q4_K_M.gguf"
}
```

### POST /generate/stream

Server-Sent Events (SSE) streaming for real-time token output.

**Request:** Same as `/generate`

**Response:** Stream of SSE events:
```
data: {"token": "An", "index": 1}
data: {"token": " API", "index": 2}
data: {"token": " is", "index": 3}
...
data: {"done": true, "total_tokens": 142, "latency_ms": 89.3}
```

### GET /health

```json
{
  "status": "healthy",
  "model_loaded": true,
  "model_path": "outputs/gguf/tinyllama-finetuned-Q4_K_M.gguf"
}
```

## Experiment Tracking (W&B)

The pipeline automatically tracks with Weights & Biases:

- **Training loss** (per step)
- **Validation loss** (per evaluation)
- **Learning rate** schedule
- **GPU memory** usage
- **All hyperparameters** for reproducibility

View your experiments at [wandb.ai](https://wandb.ai) after training.

## Extending the Project

### Custom Dataset

Replace `data/dataset.json` with your own data using the Alpaca format:

```json
[
  {
    "instruction": "Your task description",
    "input": "Optional context (can be empty string)",
    "output": "Expected response"
  }
]
```

### Adjusting LoRA

Edit `training/config.py`:
- Increase `r` (32, 64) for more capacity
- Reduce `r` (4, 8) for faster training
- Adjust `target_modules` to target fewer layers

### Different Base Model

Change `model_name` in `training/config.py` to use any HuggingFace causal LM model.

## License

This project is open source under the MIT License.

## Acknowledgments

- [TinyLlama](https://github.com/jzhang38/TinyLlama) for the base model
- [HuggingFace](https://huggingface.co/) for Transformers, PEFT, and TRL
- [llama.cpp](https://github.com/ggerganov/llama.cpp) for GGUF format and inference
- [Weights & Biases](https://wandb.ai) for experiment tracking
