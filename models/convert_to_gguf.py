"""
Model conversion and quantization script.

This script handles two steps:
1. Merge LoRA adapter weights back into the base model
2. Provide instructions for GGUF conversion and quantization

The GGUF conversion requires llama.cpp tools which must be installed separately.
"""

import os
import sys
import argparse
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training.config import model_config, paths
from utils.logger import get_logger
from utils.helpers import Timer, get_model_size_mb

logger = get_logger(__name__)


def merge_lora_adapter(
    adapter_path: str = None,
    output_path: str = None,
):
    """Merge LoRA adapter weights back into the base model.

    This creates a full-size model with the LoRA modifications baked in,
    which can then be converted to GGUF format.

    Args:
        adapter_path: Path to saved LoRA adapter. Defaults to config path.
        output_path: Path to save merged model. Defaults to config path.
    """
    from peft import AutoPeftModelForCausalLM
    from transformers import AutoTokenizer

    if adapter_path is None:
        adapter_path = paths.lora_output_dir
    if output_path is None:
        output_path = paths.merged_model_dir

    logger.info("=" * 60)
    logger.info("Step 1: Merging LoRA adapter into base model")
    logger.info("=" * 60)
    logger.info(f"  Adapter path: {adapter_path}")
    logger.info(f"  Output path:  {output_path}")

    with Timer("LoRA merge"):
        # Load the LoRA model
        logger.info("Loading LoRA adapter model...")
        model = AutoPeftModelForCausalLM.from_pretrained(
            adapter_path,
            device_map="auto",
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
        )

        # Merge LoRA weights into the base model
        logger.info("Merging LoRA weights...")
        model = model.merge_and_unload()

        # Save the merged model
        logger.info(f"Saving merged model to: {output_path}")
        os.makedirs(output_path, exist_ok=True)
        model.save_pretrained(output_path, safe_serialization=True)

        # Save tokenizer alongside the model
        logger.info("Saving tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(adapter_path)
        tokenizer.save_pretrained(output_path)

    # Report model size
    size_mb = get_model_size_mb(output_path)
    logger.info(f"Merged model size: {size_mb:.1f} MB")

    logger.info("\nMerge completed successfully!")
    return output_path


def print_gguf_instructions(merged_model_path: str = None):
    """Print step-by-step instructions for GGUF conversion and quantization.

    GGUF conversion requires llama.cpp tools. This function prints the
    exact commands needed.
    """
    if merged_model_path is None:
        merged_model_path = paths.merged_model_dir

    gguf_dir = paths.gguf_model_dir
    os.makedirs(gguf_dir, exist_ok=True)

    print("\n" + "=" * 70)
    print("Step 2: GGUF Conversion & Quantization Instructions")
    print("=" * 70)

    print("""
Prerequisites:
  1. Clone llama.cpp:
     git clone https://github.com/ggerganov/llama.cpp
     cd llama.cpp

  2. Build llama.cpp:
     # Linux/Mac:
     make
     # Windows (with cmake):
     cmake -B build
     cmake --build build --config Release

  3. Install Python requirements for conversion:
     pip install -r requirements.txt
""")

    print(f"""
Step 2a: Convert to GGUF format (FP16):
  python llama.cpp/convert_hf_to_gguf.py \
    {merged_model_path} \
    --outfile {os.path.join(gguf_dir, 'tinyllama-finetuned-f16.gguf')} \
    --outtype f16

Step 2b: Quantize to Q4_K_M (recommended - best quality/size balance):
  ./llama.cpp/build/bin/llama-quantize \
    {os.path.join(gguf_dir, 'tinyllama-finetuned-f16.gguf')} \
    {os.path.join(gguf_dir, 'tinyllama-finetuned-Q4_K_M.gguf')} \
    Q4_K_M
""")

    print("""
Quantization Options (from highest to lowest quality):
  ┌──────────────┬──────────┬────────────┬──────────────────────────────┐
  │ Method       │ ~Size    │ Quality    │ Use Case                     │
  ├──────────────┼──────────┼────────────┼──────────────────────────────┤
  │ F16          │ ~2.2 GB  │ Highest    │ No quality loss              │
  │ Q8_0         │ ~1.2 GB  │ Very High  │ Nearly lossless              │
  │ Q5_K_M       │ ~800 MB  │ High       │ Good balance                 │
  │ Q4_K_M       │ ~700 MB  │ Good       │ Recommended for deployment   │
  │ Q4_0         │ ~650 MB  │ Decent     │ Fastest inference            │
  │ Q3_K_M       │ ~550 MB  │ Lower      │ Minimum viable quality       │
  └──────────────┴──────────┴────────────┴──────────────────────────────┘

Why quantize?
  - Reduces model size by 3-4x (from ~2.2GB to ~700MB)
  - Speeds up inference (fewer bytes to load from memory)
  - Enables deployment on CPU-only machines
  - Minimal quality loss with Q4_K_M quantization
""")


def main():
    parser = argparse.ArgumentParser(
        description="Merge LoRA adapters and prepare for GGUF conversion"
    )
    parser.add_argument(
        "--adapter-path",
        type=str,
        default=None,
        help="Path to LoRA adapter directory",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default=None,
        help="Path to save merged model",
    )
    parser.add_argument(
        "--merge-only",
        action="store_true",
        help="Only merge, skip printing GGUF instructions",
    )
    args = parser.parse_args()

    # Step 1: Merge LoRA into base model
    merged_path = merge_lora_adapter(args.adapter_path, args.output_path)

    # Step 2: Print GGUF conversion instructions
    if not args.merge_only:
        print_gguf_instructions(merged_path)


if __name__ == "__main__":
    main()
