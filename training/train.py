"""
Main fine-tuning script for TinyLlama with LoRA adapters.

This script:
1. Initializes Weights & Biases experiment tracking
2. Loads TinyLlama with 4-bit quantization (QLoRA)
3. Applies LoRA adapters to reduce trainable parameters by ~99%
4. Trains using SFTTrainer from the TRL library
5. Saves the trained LoRA adapter weights
"""

import os
import sys
import torch
import wandb
from datetime import datetime

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training.config import (
    model_config,
    lora_config,
    training_config,
    wandb_config,
    paths,
)
from training.prepare_data import prepare_datasets, get_tokenizer
from utils.logger import get_logger
from utils.helpers import print_trainable_parameters, get_device_info, Timer

logger = get_logger(__name__)


def setup_wandb():
    """Initialize Weights & Biases experiment tracking.

    Logs all configuration parameters for reproducibility.
    Gracefully disables W&B if not logged in or WANDB_DISABLED is set.
    """
    if not wandb_config.enabled or os.environ.get("WANDB_DISABLED", "").lower() == "true":
        os.environ["WANDB_DISABLED"] = "true"
        logger.info("W&B logging is disabled")
        return

    # Check if W&B is logged in before attempting init
    try:
        if not wandb.api.api_key:
            logger.warning("W&B API key not found. Run 'wandb login' to enable tracking.")
            logger.warning("Continuing without W&B logging...")
            os.environ["WANDB_DISABLED"] = "true"
            wandb_config.enabled = False
            return
    except Exception:
        pass  # api_key check may fail in some wandb versions, proceed to init

    # Initialize W&B run
    wandb.init(
        project=wandb_config.project,
        name=wandb_config.run_name or f"run-{datetime.now().strftime('%Y%m%d-%H%M%S')}",
        entity=wandb_config.entity,
        tags=wandb_config.tags,
        config={
            # Model config
            "model_name": model_config.model_name,
            "max_seq_length": model_config.max_seq_length,
            "use_4bit": model_config.use_4bit,
            # LoRA config
            "lora_r": lora_config.r,
            "lora_alpha": lora_config.lora_alpha,
            "lora_dropout": lora_config.lora_dropout,
            "lora_target_modules": lora_config.target_modules,
            # Training config
            "num_epochs": training_config.num_train_epochs,
            "batch_size": training_config.per_device_train_batch_size,
            "gradient_accumulation": training_config.gradient_accumulation_steps,
            "learning_rate": training_config.learning_rate,
            "lr_scheduler": training_config.lr_scheduler_type,
            "warmup_ratio": training_config.warmup_ratio,
            "weight_decay": training_config.weight_decay,
            "optimizer": training_config.optim,
        },
    )
    logger.info(f"W&B initialized: project={wandb_config.project}, run={wandb.run.name}")


def load_model_and_tokenizer():
    """Load TinyLlama with 4-bit quantization and prepare for LoRA training.

    Returns:
        Tuple of (model, tokenizer).
    """
    logger.info(f"Loading model: {model_config.model_name}")

    # ─── Step 1: Configure 4-bit quantization (QLoRA) ───────────────────
    bnb_config = None
    if model_config.use_4bit:
        compute_dtype = getattr(torch, model_config.bnb_4bit_compute_dtype)
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=model_config.bnb_4bit_quant_type,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=model_config.use_double_quant,
        )
        logger.info("4-bit quantization enabled (QLoRA mode)")

    # ─── Step 2: Load base model ────────────────────────────────────────
    model = AutoModelForCausalLM.from_pretrained(
        model_config.model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )

    # Disable caching for gradient checkpointing compatibility
    model.config.use_cache = False
    model.config.pretraining_tp = 1

    # ─── Step 3: Prepare model for k-bit training ───────────────────────
    if model_config.use_4bit:
        model = prepare_model_for_kbit_training(model)
        logger.info("Model prepared for k-bit training")

    # ─── Step 4: Load tokenizer ─────────────────────────────────────────
    tokenizer = get_tokenizer()

    logger.info("Model and tokenizer loaded successfully")
    return model, tokenizer


def apply_lora(model):
    """Apply LoRA adapters to the base model.

    This freezes the original model weights and adds small trainable
    matrices to the target modules, reducing trainable parameters by ~99%.

    Args:
        model: The base model to add LoRA adapters to.

    Returns:
        PEFT model with LoRA adapters applied.
    """
    logger.info("Applying LoRA configuration...")

    # Create LoRA configuration
    peft_config = LoraConfig(
        r=lora_config.r,
        lora_alpha=lora_config.lora_alpha,
        lora_dropout=lora_config.lora_dropout,
        bias=lora_config.bias,
        task_type=lora_config.task_type,
        target_modules=lora_config.target_modules,
    )

    # Apply LoRA adapters to model
    model = get_peft_model(model, peft_config)

    # Log trainable parameters
    print_trainable_parameters(model)

    return model, peft_config


def create_training_args():
    """Create HuggingFace TrainingArguments from config.

    Returns:
        TrainingArguments instance.
    """
    os.makedirs(paths.output_dir, exist_ok=True)
    os.makedirs(paths.logs_dir, exist_ok=True)

    args = TrainingArguments(
        output_dir=paths.output_dir,
        num_train_epochs=training_config.num_train_epochs,
        per_device_train_batch_size=training_config.per_device_train_batch_size,
        per_device_eval_batch_size=training_config.per_device_eval_batch_size,
        gradient_accumulation_steps=training_config.gradient_accumulation_steps,
        learning_rate=training_config.learning_rate,
        weight_decay=training_config.weight_decay,
        warmup_ratio=training_config.warmup_ratio,
        lr_scheduler_type=training_config.lr_scheduler_type,
        max_grad_norm=training_config.max_grad_norm,
        logging_steps=training_config.logging_steps,
        logging_dir=paths.logs_dir,
        save_steps=training_config.save_steps,
        eval_steps=training_config.eval_steps,
        eval_strategy=training_config.eval_strategy,
        save_strategy=training_config.save_strategy,
        save_total_limit=training_config.save_total_limit,
        load_best_model_at_end=training_config.load_best_model_at_end,
        metric_for_best_model=training_config.metric_for_best_model,
        gradient_checkpointing=training_config.gradient_checkpointing,
        optim=training_config.optim,
        fp16=training_config.fp16,
        bf16=training_config.bf16,
        seed=training_config.seed,
        report_to="wandb" if wandb_config.enabled else "none",
        run_name=wandb_config.run_name,
    )

    logger.info("Training arguments created")
    return args


def train():
    """Execute the full training pipeline.

    Steps:
        1. Setup W&B tracking
        2. Load model & tokenizer
        3. Apply LoRA adapters
        4. Prepare datasets
        5. Create SFTTrainer and train
        6. Save LoRA adapter weights
    """
    logger.info("=" * 60)
    logger.info("Starting TinyLlama LoRA Fine-Tuning Pipeline")
    logger.info("=" * 60)

    # Print device info
    device_info = get_device_info()
    logger.info(f"Device: {device_info}")

    with Timer("Total training pipeline"):

        # Step 1: Initialize experiment tracking
        setup_wandb()

        # Step 2: Load model and tokenizer
        with Timer("Model loading"):
            model, tokenizer = load_model_and_tokenizer()

        # Step 3: Create LoRA config (SFTTrainer will apply it to the model)
        logger.info("Creating LoRA configuration...")
        peft_config = LoraConfig(
            r=lora_config.r,
            lora_alpha=lora_config.lora_alpha,
            lora_dropout=lora_config.lora_dropout,
            bias=lora_config.bias,
            task_type=lora_config.task_type,
            target_modules=lora_config.target_modules,
        )
        logger.info(f"  LoRA rank: {lora_config.r}, alpha: {lora_config.lora_alpha}")
        logger.info(f"  Target modules: {lora_config.target_modules}")

        # Step 4: Prepare datasets
        with Timer("Data preparation"):
            train_dataset, eval_dataset = prepare_datasets()

        # Step 5: Create training arguments
        training_args = create_training_args()

        # Step 6: Initialize SFTTrainer
        #   SFTTrainer will apply LoRA adapters to the base model internally
        logger.info("Initializing SFTTrainer...")
        trainer = SFTTrainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=tokenizer,
            peft_config=peft_config,
        )

        # Log trainable parameters after SFTTrainer applied LoRA
        print_trainable_parameters(trainer.model)

        # Step 7: Train!
        logger.info("Starting training...")
        train_result = trainer.train()

        # Step 8: Log final metrics
        metrics = train_result.metrics
        logger.info(f"Training completed!")
        logger.info(f"  Total steps: {metrics.get('total_flos', 'N/A')}")
        logger.info(f"  Training loss: {metrics.get('train_loss', 'N/A'):.4f}")
        logger.info(f"  Training runtime: {metrics.get('train_runtime', 'N/A'):.1f}s")

        # Log to W&B
        if wandb_config.enabled and wandb.run:
            wandb.log({"final_train_loss": metrics.get("train_loss", 0)})

        # Step 9: Save the trained LoRA adapter
        logger.info(f"Saving LoRA adapter to: {paths.lora_output_dir}")
        os.makedirs(paths.lora_output_dir, exist_ok=True)
        trainer.model.save_pretrained(paths.lora_output_dir)
        tokenizer.save_pretrained(paths.lora_output_dir)
        logger.info("LoRA adapter saved successfully!")

        # Step 10: Run final evaluation
        logger.info("Running final evaluation...")
        eval_metrics = trainer.evaluate()
        logger.info(f"  Eval loss: {eval_metrics.get('eval_loss', 'N/A'):.4f}")

        if wandb_config.enabled and wandb.run:
            wandb.log({"final_eval_loss": eval_metrics.get("eval_loss", 0)})

        # Step 11: Save training summary
        summary = {
            "model": model_config.model_name,
            "lora_r": lora_config.r,
            "lora_alpha": lora_config.lora_alpha,
            "epochs": training_config.num_train_epochs,
            "learning_rate": training_config.learning_rate,
            "final_train_loss": metrics.get("train_loss", None),
            "final_eval_loss": eval_metrics.get("eval_loss", None),
            "training_runtime_seconds": metrics.get("train_runtime", None),
            "adapter_path": paths.lora_output_dir,
        }

        import json
        summary_path = os.path.join(paths.output_dir, "training_summary.json")
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        logger.info(f"Training summary saved to: {summary_path}")

    # Cleanup W&B
    if wandb_config.enabled and wandb.run:
        wandb.finish()
        logger.info("W&B run finished")

    logger.info("=" * 60)
    logger.info("Fine-tuning pipeline completed successfully!")
    logger.info(f"LoRA adapter saved at: {paths.lora_output_dir}")
    logger.info("=" * 60)


if __name__ == "__main__":
    train()
