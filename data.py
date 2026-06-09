"""
Data loading, preprocessing, and tokenization pipeline for VulnSentry.
"""

import re
import torch
from datasets import load_dataset
from transformers import AutoTokenizer

from config import config


# =============================================================================
# Preprocessing
# =============================================================================

def remove_comments(source_code: str) -> str:
    """Remove C-style comments (// and /* */) from source code."""
    pattern = r"//.*?$|/\*.*?\*/"
    cleaned_code = re.sub(pattern, "", source_code, flags=re.DOTALL | re.MULTILINE)
    return cleaned_code


def _preprocess_example(example):
    """Apply comment removal to a single example."""
    if config.remove_comments:
        example["code"] = remove_comments(example["code"])
    return example


# =============================================================================
# Tokenization
# =============================================================================

def _tokenize_batch(examples, tokenizer):
    """Tokenize a batch of examples.

    Note: we do NOT move tensors to device here; the Trainer handles that.
    """
    tokenized = tokenizer(
        examples["code"],
        padding="max_length",
        truncation=True,
        max_length=config.max_length,
    )
    tokenized["labels"] = examples["label"]
    return tokenized


# =============================================================================
# Main Pipeline
# =============================================================================

def load_and_preprocess_dataset():
    """
    Load the dataset from HuggingFace, preprocess, tokenize, and split.

    Returns:
        (train_dataset, test_dataset): tokenized HuggingFace Dataset objects.

    Handles two dataset formats:
      1. Single-split (e.g. BigVul): entire dataset in one split → manual split.
      2. Pre-split (e.g. RealVul): dataset already has 'train' and 'test' splits.
    """
    print(f"Loading dataset: {config.dataset_name}")

    raw_dataset = load_dataset(config.dataset_name, split=config.dataset_split)

    # Preprocess: remove comments
    print("Preprocessing (removing comments)...")
    processed_dataset = raw_dataset.map(_preprocess_example)

    # Load tokenizer (tied to encoder)
    print(f"Loading tokenizer for: {config.encoder_name}")
    tokenizer = AutoTokenizer.from_pretrained(config.encoder_name, trust_remote_code=True)

    # Tokenize
    print("Tokenizing...")
    tokenized_dataset = processed_dataset.map(
        lambda batch: _tokenize_batch(batch, tokenizer),
        batched=True,
    )

    # Split into train/test
    print(f"Splitting dataset (test_size={config.test_size}, seed={config.seed})...")
    split_dataset = tokenized_dataset.train_test_split(
        test_size=config.test_size,
        seed=config.seed,
    )

    train_dataset = split_dataset["train"]
    test_dataset = split_dataset["test"]

    print(f"Train samples: {len(train_dataset)}, Test samples: {len(test_dataset)}")
    return train_dataset, test_dataset, tokenizer


def load_presplit_dataset():
    """
    Load a dataset that already has train/test splits (e.g. RealVul).

    Returns:
        (train_dataset, test_dataset, tokenizer)
    """
    print(f"Loading pre-split dataset: {config.dataset_name}")

    raw_dataset = load_dataset(config.dataset_name)

    # Preprocess each split
    train_raw = raw_dataset["train"].map(_preprocess_example)
    test_raw = raw_dataset["test"].map(_preprocess_example)

    # Tokenizer
    print(f"Loading tokenizer for: {config.encoder_name}")
    tokenizer = AutoTokenizer.from_pretrained(config.encoder_name, trust_remote_code=True)

    # Tokenize
    print("Tokenizing train split...")
    train_dataset = train_raw.map(
        lambda batch: _tokenize_batch(batch, tokenizer),
        batched=True,
    )
    print("Tokenizing test split...")
    test_dataset = test_raw.map(
        lambda batch: _tokenize_batch(batch, tokenizer),
        batched=True,
    )

    print(f"Train samples: {len(train_dataset)}, Test samples: {len(test_dataset)}")
    return train_dataset, test_dataset, tokenizer
