"""
Common utility functions for the TinyLlama fine-tuning pipeline.

Provides helper functions for timing, GPU monitoring, model size
calculations, and other shared functionality.
"""

import os
import time
import torch
from contextlib import contextmanager
from typing import Optional


# ─── Timer Context Manager ──────────────────────────────────────────────────

class Timer:
    """Context manager for timing code blocks.

    Usage:
        with Timer("Training"):
            train()
        # Prints: Training completed in 45.3s

        # Or use as a simple timer:
        timer = Timer("Inference")
        timer.start()
        # ... do work ...
        elapsed = timer.stop()
    """

    def __init__(self, name: str = "Operation"):
        self.name = name
        self.start_time = None
        self.elapsed = None

    def start(self):
        """Start the timer."""
        self.start_time = time.time()
        return self

    def stop(self) -> float:
        """Stop the timer and return elapsed seconds."""
        if self.start_time is None:
            raise RuntimeError("Timer was not started")
        self.elapsed = time.time() - self.start_time
        return self.elapsed

    def __enter__(self):
        self.start()
        print(f"[Timer] {self.name} started...")
        return self

    def __exit__(self, *args):
        self.stop()
        if self.elapsed < 60:
            print(f"[Timer] {self.name} completed in {self.elapsed:.1f}s")
        elif self.elapsed < 3600:
            minutes = self.elapsed / 60
            print(f"[Timer] {self.name} completed in {minutes:.1f}m")
        else:
            hours = self.elapsed / 3600
            print(f"[Timer] {self.name} completed in {hours:.1f}h")


# ─── GPU / Device Utilities ────────────────────────────────────────────────

def get_device_info() -> str:
    """Get a human-readable string describing the current compute device.

    Returns:
        String with device name and memory info.
    """
    if torch.cuda.is_available():
        device_name = torch.cuda.get_device_name(0)
        total_mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        return f"CUDA: {device_name} ({total_mem:.1f} GB VRAM)"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "Apple MPS (Metal Performance Shaders)"
    else:
        return "CPU (no GPU detected)"


def get_gpu_memory_usage() -> Optional[dict]:
    """Get current GPU memory usage.

    Returns:
        Dictionary with allocated, reserved, and total memory in GB,
        or None if CUDA is not available.
    """
    if not torch.cuda.is_available():
        return None

    return {
        "allocated_gb": torch.cuda.memory_allocated() / (1024**3),
        "reserved_gb": torch.cuda.memory_reserved() / (1024**3),
        "total_gb": torch.cuda.get_device_properties(0).total_memory / (1024**3),
    }


def print_gpu_memory(label: str = ""):
    """Print current GPU memory usage to console.

    Args:
        label: Optional label to prefix the output.
    """
    mem = get_gpu_memory_usage()
    if mem is None:
        print(f"[GPU{' - ' + label if label else ''}] No CUDA device available")
        return

    prefix = f"[GPU - {label}]" if label else "[GPU]"
    print(
        f"{prefix} Allocated: {mem['allocated_gb']:.2f} GB | "
        f"Reserved: {mem['reserved_gb']:.2f} GB | "
        f"Total: {mem['total_gb']:.2f} GB"
    )


# ─── Model Utilities ───────────────────────────────────────────────────────

def print_trainable_parameters(model) -> dict:
    """Print and return the number of trainable vs total parameters.

    This demonstrates the efficiency of LoRA — typically showing
    a ~99% reduction in trainable parameters.

    Args:
        model: A PyTorch model (typically a PEFT model).

    Returns:
        Dictionary with total, trainable, and percentage.
    """
    total_params = 0
    trainable_params = 0

    for _, param in model.named_parameters():
        total_params += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()

    trainable_pct = 100 * trainable_params / total_params if total_params > 0 else 0
    reduction_pct = 100 - trainable_pct

    print("\n" + "=" * 60)
    print("Model Parameter Summary")
    print("=" * 60)
    print(f"  Total parameters:     {total_params:>15,}")
    print(f"  Trainable parameters: {trainable_params:>15,}")
    print(f"  Trainable %:          {trainable_pct:>14.2f}%")
    print(f"  Parameter reduction:  {reduction_pct:>14.2f}%")
    print("=" * 60 + "\n")

    return {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "trainable_pct": trainable_pct,
        "reduction_pct": reduction_pct,
    }


def get_model_size_mb(model_path: str) -> float:
    """Calculate the total size of a saved model directory in MB.

    Args:
        model_path: Path to the model directory.

    Returns:
        Total size in megabytes.
    """
    total_size = 0
    for dirpath, _, filenames in os.walk(model_path):
        for filename in filenames:
            filepath = os.path.join(dirpath, filename)
            total_size += os.path.getsize(filepath)
    return total_size / (1024 * 1024)


# ─── Seed Setting ──────────────────────────────────────────────────────────

def set_seed(seed: int = 42):
    """Set random seed for reproducibility across all libraries.

    Args:
        seed: Random seed value.
    """
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        # Ensure deterministic behavior (may reduce performance)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    print(f"[Seed] Random seed set to {seed}")
