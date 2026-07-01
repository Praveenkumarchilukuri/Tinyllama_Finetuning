"""
Configuration module for TinyLlama LoRA fine-tuning pipeline.

Centralizes all hyperparameters, model settings, LoRA configuration,
training arguments, and Weights & Biases integration settings.
"""

from dataclasses import dataclass, field
from typing import List, Optional
import os
import torch


@dataclass
class ModelConfig:
    """Base model configuration."""
    # Model identifier on HuggingFace Hub
    model_name: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    # Maximum sequence length for tokenization
    max_seq_length: int = 512
    # Whether to use 4-bit quantization during training (QLoRA)
    use_4bit: bool = True
    # Quantization type for 4-bit (fp4 or nf4)
    bnb_4bit_quant_type: str = "nf4"
    # Whether to use double quantization (reduces memory further)
    use_double_quant: bool = True
    # Compute dtype for 4-bit base models
    bnb_4bit_compute_dtype: str = "bfloat16"


@dataclass
class LoRAConfig:
    """LoRA (Low-Rank Adaptation) configuration.

    These parameters control the LoRA adapter that gets injected into
    the base model. Only these adapter weights are trained, reducing
    trainable parameters by ~99%.
    """
    # LoRA rank — lower = fewer parameters, higher = more capacity
    r: int = 16
    # LoRA alpha — scaling factor (typically 2x rank)
    lora_alpha: int = 32
    # Dropout probability for LoRA layers
    lora_dropout: float = 0.05
    # Bias configuration: "none", "all", or "lora_only"
    bias: str = "none"
    # Task type for PEFT
    task_type: str = "CAUSAL_LM"
    # Target modules to apply LoRA adapters to
    # Targeting all linear projections in the transformer for best results
    target_modules: List[str] = field(default_factory=lambda: [
        "q_proj",   # Query projection
        "k_proj",   # Key projection
        "v_proj",   # Value projection
        "o_proj",   # Output projection
        "gate_proj", # Gate projection (MLP)
        "up_proj",   # Up projection (MLP)
        "down_proj", # Down projection (MLP)
    ])


@dataclass
class TrainingConfig:
    """Training hyperparameters for the SFTTrainer."""
    # Number of training epochs
    num_train_epochs: int = 3
    # Batch size per device
    per_device_train_batch_size: int = 4
    # Batch size for evaluation
    per_device_eval_batch_size: int = 4
    # Gradient accumulation steps (effective batch = batch_size * grad_accum)
    gradient_accumulation_steps: int = 4
    # Learning rate (2e-4 is a good default for LoRA)
    learning_rate: float = 2e-4
    # Weight decay for regularization
    weight_decay: float = 0.01
    # Warmup ratio (fraction of total steps for linear warmup)
    warmup_ratio: float = 0.03
    # Learning rate scheduler type
    lr_scheduler_type: str = "cosine"
    # Maximum gradient norm for clipping
    max_grad_norm: float = 0.3
    # Logging frequency (in steps)
    logging_steps: int = 10
    # Save checkpoint frequency (in steps)
    save_steps: int = 100
    # Evaluation frequency (in steps)
    eval_steps: int = 50
    # Evaluation strategy
    eval_strategy: str = "steps"
    # Save strategy
    save_strategy: str = "steps"
    # Maximum number of checkpoints to keep
    save_total_limit: int = 3
    # Load the best model at the end of training
    load_best_model_at_end: bool = True
    # Metric for selecting the best model
    metric_for_best_model: str = "eval_loss"
    # Enable gradient checkpointing (saves memory at cost of speed)
    gradient_checkpointing: bool = True
    # Optimizer
    optim: str = "paged_adamw_32bit"
    # Seed for reproducibility
    seed: int = 42
    # Group sequences by length for efficient batching
    group_by_length: bool = True

    @property
    def fp16(self) -> bool:
        """Use fp16 if CUDA is available but bf16 is not supported."""
        if torch.cuda.is_available():
            return not torch.cuda.is_bf16_supported()
        return False

    @property
    def bf16(self) -> bool:
        """Use bf16 if supported (Ampere+ GPUs)."""
        if torch.cuda.is_available():
            return torch.cuda.is_bf16_supported()
        return False


@dataclass
class WandbConfig:
    """Weights & Biases experiment tracking configuration."""
    # Enable W&B logging
    enabled: bool = True
    # W&B project name
    project: str = "tinyllama-lora-finetune"
    # Run name (will be auto-generated if None)
    run_name: Optional[str] = "tinyllama-lora-general-qa"
    # W&B entity (username or team name, None for default)
    entity: Optional[str] = None
    # Tags for organizing runs
    tags: List[str] = field(default_factory=lambda: [
        "tinyllama", "lora", "fine-tuning", "general-qa"
    ])
    # Log model artifacts to W&B
    log_model: bool = False


@dataclass
class PathConfig:
    """File and directory paths."""
    # Base project directory
    base_dir: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    @property
    def data_path(self) -> str:
        """Path to training dataset."""
        return os.path.join(self.base_dir, "data", "dataset.json")

    @property
    def output_dir(self) -> str:
        """Directory for training outputs (checkpoints, final model)."""
        return os.path.join(self.base_dir, "outputs")

    @property
    def lora_output_dir(self) -> str:
        """Directory for saved LoRA adapter weights."""
        return os.path.join(self.output_dir, "lora-adapter")

    @property
    def merged_model_dir(self) -> str:
        """Directory for merged (base + LoRA) model."""
        return os.path.join(self.output_dir, "merged-model")

    @property
    def gguf_model_dir(self) -> str:
        """Directory for GGUF quantized models."""
        return os.path.join(self.output_dir, "gguf")

    @property
    def logs_dir(self) -> str:
        """Directory for training logs."""
        return os.path.join(self.output_dir, "logs")


# ─── Convenience: instantiate all configs ───────────────────────────────────

model_config = ModelConfig()
lora_config = LoRAConfig()
training_config = TrainingConfig()
wandb_config = WandbConfig()
paths = PathConfig()
