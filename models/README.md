# Model Optimization Guide

## Overview

This guide explains the model optimization pipeline: merging LoRA adapters,
converting to GGUF format, and applying quantization for efficient local deployment.

## Pipeline Flow

```
LoRA Adapter + Base Model
        |
        v
    Merge Weights
        |
        v
  Full HF Model (FP16, ~2.2GB)
        |
        v
  Convert to GGUF (FP16)
        |
        v
  Quantize (Q4_K_M, ~700MB)
        |
        v
  Deploy with llama.cpp
```

## What is GGUF?

**GGUF** (GPT-Generated Unified Format) is a binary format designed by the
llama.cpp project for efficient model storage and inference. Key benefits:

- **Single file**: Entire model in one `.gguf` file (weights + metadata)
- **Memory-mapped**: Can be loaded via mmap for fast startup
- **Quantization-ready**: Supports multiple quantization levels
- **Cross-platform**: Works on CPU, CUDA, Metal, and more

## Quantization Explained

Quantization reduces the numerical precision of model weights, trading
minimal quality loss for significant size and speed improvements.

### How It Works

| Precision | Bits per Weight | Example           |
|-----------|-----------------|-------------------|
| FP32      | 32 bits         | Original training |
| FP16      | 16 bits         | Half precision    |
| INT8      | 8 bits          | 2x smaller        |
| INT4      | 4 bits          | 4x smaller        |

### Quantization Methods

| Method   | Size (1.1B) | Quality  | Speed   | Recommended For           |
|----------|-------------|----------|---------|---------------------------|
| F16      | ~2.2 GB     | Highest  | Slowest | Baseline / quality testing |
| Q8_0     | ~1.2 GB     | Excellent| Fast    | When quality is critical   |
| Q5_K_M   | ~800 MB     | Great    | Faster  | Good balance               |
| **Q4_K_M** | **~700 MB** | **Good** | **Fast** | **Recommended default** |
| Q4_0     | ~650 MB     | Decent   | Fastest | Maximum speed              |
| Q3_K_M   | ~550 MB     | Lower    | Fastest | Memory-constrained envs    |

### Why Q4_K_M is Recommended

- **K-quant methods** use importance-based quantization (more important weights
  get higher precision), resulting in better quality than uniform quantization
- **Q4_K_M** specifically uses 4-bit quantization with medium importance grouping,
  providing the best trade-off between quality and size for most use cases
- Benchmarks show Q4_K_M retains ~95-98% of FP16 quality for most tasks

## Running the Conversion

### Step 1: Merge LoRA Adapter

```bash
python models/convert_to_gguf.py
```

This will:
1. Load the LoRA adapter from `outputs/lora-adapter/`
2. Merge it with the base TinyLlama model
3. Save the full model to `outputs/merged-model/`
4. Print GGUF conversion instructions

### Step 2: Convert to GGUF

Requires llama.cpp tools (see instructions printed by Step 1).

### Step 3: Deploy

```bash
# Set the model path
set MODEL_PATH=outputs/gguf/tinyllama-finetuned-Q4_K_M.gguf

# Start the API server
uvicorn api.server:app --host 0.0.0.0 --port 8000
```

## Performance Expectations

For TinyLlama 1.1B with Q4_K_M quantization:

| Hardware         | Tokens/sec | First Token Latency |
|------------------|------------|---------------------|
| RTX 3060 (12GB)  | ~80-120    | ~50-100ms           |
| RTX 3080 (10GB)  | ~100-150   | ~30-80ms            |
| M1 MacBook Pro   | ~40-60     | ~100-200ms          |
| CPU (8 cores)    | ~10-20     | ~200-500ms          |

*These are approximate values; actual performance depends on context length,
batch size, and system configuration.*
