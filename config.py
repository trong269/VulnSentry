"""
Configuration loader for VulnSentry.

Loads all parameters from a .env file using python-dotenv,
parsing each value to the correct type.
"""

import os
from dataclasses import dataclass, field
from dotenv import load_dotenv

# Load .env file from the project root
load_dotenv()


def _bool(value: str) -> bool:
    """Parse a string to boolean."""
    return value.strip().lower() in ("true", "1", "yes")


# =============================================================================
# Config Dataclass
# =============================================================================

@dataclass
class Config:
    """All VulnSentry configuration parameters, loaded from .env."""

    # --- Dataset ---
    dataset_name: str = field(
        default_factory=lambda: os.getenv("DATASET_NAME", "trong269/BigVul_Dataset")
    )
    dataset_split: str = field(
        default_factory=lambda: os.getenv("DATASET_SPLIT", "train")
    )
    test_size: float = field(
        default_factory=lambda: float(os.getenv("TEST_SIZE", "0.2"))
    )
    seed: int = field(
        default_factory=lambda: int(os.getenv("SEED", "42"))
    )
    max_length: int = field(
        default_factory=lambda: int(os.getenv("MAX_LENGTH", "512"))
    )
    remove_comments: bool = field(
        default_factory=lambda: _bool(os.getenv("REMOVE_COMMENTS", "True"))
    )

    # --- Encoder ---
    encoder_name: str = field(
        default_factory=lambda: os.getenv("ENCODER_NAME", "microsoft/codebert-base")
    )

    # --- Model Architecture ---
    d_model: int = field(
        default_factory=lambda: int(os.getenv("D_MODEL", "768"))
    )
    num_heads: int = field(
        default_factory=lambda: int(os.getenv("NUM_HEADS", "8"))
    )
    d_p: int = field(
        default_factory=lambda: int(os.getenv("D_P", "512"))
    )
    d_pbar: int = field(
        default_factory=lambda: int(os.getenv("D_PBAR", "1024"))
    )
    dropout_rate: float = field(
        default_factory=lambda: float(os.getenv("DROPOUT_RATE", "0.5"))
    )
    num_label: int = field(
        default_factory=lambda: int(os.getenv("NUM_LABEL", "2"))
    )
    freeze_encoder: bool = field(
        default_factory=lambda: _bool(os.getenv("FREEZE_ENCODER", "False"))
    )
    fan_num_layers: int = field(
        default_factory=lambda: int(os.getenv("FAN_NUM_LAYERS", "3"))
    )
    dyt_init_alpha: float = field(
        default_factory=lambda: float(os.getenv("DYT_INIT_ALPHA", "0.5"))
    )

    # --- Loss ---
    acpce_scaling_factor: float = field(
        default_factory=lambda: float(os.getenv("ACPCE_SCALING_FACTOR", "2.0"))
    )

    # --- Training ---
    output_dir: str = field(
        default_factory=lambda: os.getenv("OUTPUT_DIR", "./VulnSentry")
    )
    per_device_train_batch_size: int = field(
        default_factory=lambda: int(os.getenv("PER_DEVICE_TRAIN_BATCH_SIZE", "8"))
    )
    per_device_eval_batch_size: int = field(
        default_factory=lambda: int(os.getenv("PER_DEVICE_EVAL_BATCH_SIZE", "8"))
    )
    gradient_accumulation_steps: int = field(
        default_factory=lambda: int(os.getenv("GRADIENT_ACCUMULATION_STEPS", "12"))
    )
    learning_rate: float = field(
        default_factory=lambda: float(os.getenv("LEARNING_RATE", "1e-5"))
    )
    num_train_epochs: int = field(
        default_factory=lambda: int(os.getenv("NUM_TRAIN_EPOCHS", "10"))
    )
    warmup_ratio: float = field(
        default_factory=lambda: float(os.getenv("WARMUP_RATIO", "0.01"))
    )
    lr_scheduler_type: str = field(
        default_factory=lambda: os.getenv("LR_SCHEDULER_TYPE", "cosine")
    )
    logging_steps: int = field(
        default_factory=lambda: int(os.getenv("LOGGING_STEPS", "25"))
    )
    save_strategy: str = field(
        default_factory=lambda: os.getenv("SAVE_STRATEGY", "epoch")
    )
    eval_strategy: str = field(
        default_factory=lambda: os.getenv("EVAL_STRATEGY", "epoch")
    )
    optim: str = field(
        default_factory=lambda: os.getenv("OPTIM", "adamw_torch")
    )
    weight_decay: float = field(
        default_factory=lambda: float(os.getenv("WEIGHT_DECAY", "0.01"))
    )
    metric_for_best_model: str = field(
        default_factory=lambda: os.getenv("METRIC_FOR_BEST_MODEL", "f1")
    )
    greater_is_better: bool = field(
        default_factory=lambda: _bool(os.getenv("GREATER_IS_BETTER", "True"))
    )
    fp16: bool = field(
        default_factory=lambda: _bool(os.getenv("FP16", "False"))
    )
    load_best_model_at_end: bool = field(
        default_factory=lambda: _bool(os.getenv("LOAD_BEST_MODEL_AT_END", "True"))
    )


# Singleton config instance
config = Config()
