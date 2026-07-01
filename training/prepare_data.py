"""
Data preparation module for TinyLlama LoRA fine-tuning.

Loads the instruction-response dataset from JSON, formats it using
the TinyLlama chat template, and returns tokenized HuggingFace datasets
ready for training.
"""

import json
from typing import Dict, List, Tuple

from datasets import Dataset
from transformers import AutoTokenizer

# Import project configuration
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training.config import model_config, paths


# ─── Chat Template ──────────────────────────────────────────────────────────

# TinyLlama uses the ChatML template format
SYSTEM_PROMPT = (
    "You are a helpful, knowledgeable, and concise AI assistant. "
    "Answer questions accurately and provide clear explanations."
)

# ChatML special tokens
SYS_TAG = "<|system|>"
USER_TAG = "<|user|>"
ASST_TAG = "<|assistant|>"
EOS = "</s>"


def format_instruction(sample: Dict[str, str]) -> str:
    """Format a single instruction-response pair into TinyLlama chat format.

    Uses the ChatML template that TinyLlama was pre-trained with.

    Args:
        sample: Dictionary with instruction, input, and output keys.

    Returns:
        Formatted string ready for tokenization.
    """
    # Build the user message from instruction + optional input
    user_message = sample["instruction"]
    if sample.get("input", "").strip():
        user_message += f"\n\nContext:\n{sample['input']}"

    # Format using ChatML template
    formatted = (
        f"{SYS_TAG}\n{SYSTEM_PROMPT}{EOS}\n"
        f"{USER_TAG}\n{user_message}{EOS}\n"
        f"{ASST_TAG}\n{sample['output']}{EOS}"
    )
    return formatted


def load_dataset_from_json(data_path: str = None) -> Dataset:
    """Load the instruction-response dataset from a JSON file.

    Args:
        data_path: Path to the JSON dataset file. Defaults to config path.

    Returns:
        HuggingFace Dataset object.
    """
    if data_path is None:
        data_path = paths.data_path

    print(f"Loading dataset from: {data_path}")

    with open(data_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    print(f"Loaded {len(raw_data)} examples")

    # Convert to HuggingFace Dataset
    dataset = Dataset.from_list(raw_data)
    return dataset


def format_dataset(dataset: Dataset) -> Dataset:
    """Apply chat template formatting to the entire dataset.

    Args:
        dataset: Raw HuggingFace Dataset with instruction/input/output columns.

    Returns:
        Dataset with added 'text' column containing formatted chat strings.
    """
    def _apply_template(example):
        example["text"] = format_instruction(example)
        return example

    formatted = dataset.map(_apply_template)
    print(f"Formatted {len(formatted)} examples with chat template")
    return formatted


def prepare_datasets(
    data_path: str = None,
    test_size: float = 0.1,
    seed: int = 42
) -> Tuple[Dataset, Dataset]:
    """Full data preparation pipeline: load, format, and split.

    Args:
        data_path: Path to JSON dataset. Defaults to config path.
        test_size: Fraction of data to use for validation (default: 10%).
        seed: Random seed for reproducible splits.

    Returns:
        Tuple of (train_dataset, eval_dataset).
    """
    # Step 1: Load raw data
    dataset = load_dataset_from_json(data_path)

    # Step 2: Format with chat template
    dataset = format_dataset(dataset)

    # Step 3: Train/validation split
    split = dataset.train_test_split(test_size=test_size, seed=seed)
    train_dataset = split["train"]
    eval_dataset = split["test"]

    print(f"\nDataset split:")
    print(f"  Training examples:   {len(train_dataset)}")
    print(f"  Validation examples: {len(eval_dataset)}")

    # Step 4: Preview a formatted example
    separator = "=" * 60
    print(f"\n{separator}")
    print("Sample formatted example:")
    print(separator)
    print(train_dataset[0]["text"][:500])
    print("...")

    return train_dataset, eval_dataset


def get_tokenizer() -> AutoTokenizer:
    """Load and configure the tokenizer for TinyLlama.

    Returns:
        Configured AutoTokenizer instance.
    """
    tokenizer = AutoTokenizer.from_pretrained(
        model_config.model_name,
        trust_remote_code=True,
    )

    # Set padding token (TinyLlama uses eos_token for padding)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Pad on the right for causal LM training
    tokenizer.padding_side = "right"

    return tokenizer


# ─── CLI: Preview data preparation ─────────────────────────────────────────

if __name__ == "__main__":
    print("Running data preparation pipeline...\n")
    train_ds, eval_ds = prepare_datasets()

    print(f"\nFull formatted example:")
    print("=" * 60)
    print(train_ds[0]["text"])
