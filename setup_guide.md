# Setup Guide — TinyLlama LoRA Fine-Tuning Pipeline

Step-by-step instructions for setting up and running the complete pipeline.

---

## Table of Contents

1. [Prerequisites](#prerequisites)
2. [Local Setup (Windows with GPU)](#local-setup-windows)
3. [Google Colab Setup](#google-colab-setup)
4. [Running the Pipeline](#running-the-pipeline)
5. [API Deployment](#api-deployment)
6. [Troubleshooting](#troubleshooting)

---

## Prerequisites

- **Python**: 3.10 or 3.11 (recommended)
- **GPU**: NVIDIA GPU with at least 6GB VRAM (for QLoRA training)
- **CUDA**: 11.8 or 12.1+
- **OS**: Windows 10/11, Linux, or macOS (Apple Silicon supported for inference)
- **Weights & Biases**: Free account at [wandb.ai](https://wandb.ai)

---

## Local Setup (Windows)

### 1. Create a Virtual Environment

```bash
# Using conda (recommended)
conda create -n tinyllama python=3.11 -y
conda activate tinyllama

# Or using venv
python -m venv venv
venv\Scripts\activate
```

### 2. Install PyTorch with CUDA

```bash
# For CUDA 12.1 (check your version with: nvidia-smi)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# For CUDA 11.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### 3. Install Training Dependencies

```bash
pip install -r requirements.txt
```

### 4. Login to Weights & Biases

```bash
wandb login
# Paste your API key from https://wandb.ai/authorize
```

### 5. Verify GPU Access

```bash
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"None\"}')"
```

---

## Google Colab Setup

### 1. Enable GPU Runtime

- Go to **Runtime > Change runtime type > T4 GPU**

### 2. Install Dependencies (run in a Colab cell)

```python
!pip install -q torch transformers peft trl datasets bitsandbytes accelerate wandb scipy sentencepiece
```

### 3. Mount Google Drive (to save models)

```python
from google.colab import drive
drive.mount('/content/drive')
```

### 4. Clone or Upload Project

```python
# Option A: Clone from GitHub
!git clone https://github.com/YOUR_USERNAME/tinyllama-finetune.git
%cd tinyllama-finetune

# Option B: Upload files manually via Colab file browser
```

### 5. Login to W&B

```python
import wandb
wandb.login()
```

---

## Running the Pipeline

### Step 1: Preview the Dataset

```bash
python training/prepare_data.py
```

This will:
- Load and format the 50 instruction-response examples
- Show train/validation split (45/5)
- Display a sample formatted example

### Step 2: Start Training

```bash
python training/train.py
```

This will:
- Initialize W&B experiment tracking (opens in browser)
- Load TinyLlama with 4-bit quantization
- Apply LoRA adapters (~99% parameter reduction)
- Train for 3 epochs with evaluation
- Save LoRA adapter to `outputs/lora-adapter/`

**Expected training time:**
| Hardware        | Estimated Time |
|-----------------|----------------|
| T4 (Colab)      | ~10-15 min     |
| RTX 3060 (12GB) | ~5-10 min      |
| RTX 3080 (10GB) | ~3-5 min       |

### Step 3: Merge LoRA & Convert to GGUF

```bash
# Merge LoRA adapter into base model
python models/convert_to_gguf.py
```

Follow the printed instructions for GGUF conversion using llama.cpp.

### Step 4: Install llama.cpp (for GGUF conversion)

```bash
# Clone llama.cpp
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp

# Build (Windows with cmake)
cmake -B build
cmake --build build --config Release

# Install Python conversion requirements
pip install -r requirements.txt
cd ..
```

### Step 5: Convert and Quantize

```bash
# Convert merged model to GGUF (FP16)
python llama.cpp/convert_hf_to_gguf.py outputs/merged-model/ --outfile outputs/gguf/tinyllama-finetuned-f16.gguf --outtype f16

# Quantize to Q4_K_M
llama.cpp/build/bin/Release/llama-quantize outputs/gguf/tinyllama-finetuned-f16.gguf outputs/gguf/tinyllama-finetuned-Q4_K_M.gguf Q4_K_M
```

---

## API Deployment

### 1. Install API Dependencies

```bash
pip install -r requirements-api.txt
```

**Note for Windows**: `llama-cpp-python` may require Visual Studio Build Tools.
Install with CUDA support:

```bash
# With CUDA support (recommended if you have an NVIDIA GPU)
set CMAKE_ARGS=-DGGML_CUDA=on
pip install llama-cpp-python --force-reinstall --no-cache-dir

# CPU only
pip install llama-cpp-python
```

### 2. Start the API Server

```bash
# Set the model path (use your quantized GGUF model)
set MODEL_PATH=outputs/gguf/tinyllama-finetuned-Q4_K_M.gguf

# Start FastAPI server
uvicorn api.server:app --host 0.0.0.0 --port 8000
```

### 3. Test the API

**Health check:**
```bash
curl http://localhost:8000/health
```

**Generate response:**
```bash
curl -X POST http://localhost:8000/generate ^
  -H "Content-Type: application/json" ^
  -d "{\"prompt\": \"Explain what machine learning is in simple terms.\", \"max_tokens\": 256, \"temperature\": 0.7}"
```

**Streaming response:**
```bash
curl -X POST http://localhost:8000/generate/stream ^
  -H "Content-Type: application/json" ^
  -d "{\"prompt\": \"What is transfer learning?\", \"max_tokens\": 256}" ^
  -N
```

### 4. Interactive API Docs

Open http://localhost:8000/docs in your browser for the Swagger UI.

---

## Troubleshooting

### CUDA Out of Memory

- Reduce `per_device_train_batch_size` in `training/config.py` (try 2 or 1)
- Reduce `max_seq_length` (try 256)
- Ensure `gradient_checkpointing` is enabled (saves ~40% memory)

### bitsandbytes Installation Issues (Windows)

```bash
# Install the Windows-compatible version
pip install bitsandbytes-windows
# Or use the latest version which has native Windows support
pip install bitsandbytes>=0.43.0
```

### llama-cpp-python Build Fails

```bash
# Ensure you have cmake installed
pip install cmake

# On Windows, install Visual Studio Build Tools:
# https://visualstudio.microsoft.com/visual-cpp-build-tools/
# Select "Desktop development with C++"

# Then install with CUDA
set CMAKE_ARGS=-DGGML_CUDA=on
pip install llama-cpp-python --force-reinstall --no-cache-dir
```

### W&B Connection Issues

```bash
# Run in offline mode
set WANDB_MODE=offline
python training/train.py

# Sync later
wandb sync outputs/logs/wandb/
```

### Import Errors

Make sure you're running from the project root directory:
```bash
cd "d:\Projects\Tinyllama Finetuning"
python training/train.py
```
