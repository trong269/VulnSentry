"""
Training script for VulnSentry vulnerability detection model.

Usage:
    python train.py
"""

import json
import os
import torch
from transformers import AutoModel, AutoTokenizer, TrainingArguments, Trainer

from config import config
from data import load_and_preprocess_dataset, load_presplit_dataset
from model import VulnSentryModel
from utils import compute_metrics, collate_fn


def main():
    # --- Device ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # --- Load Data ---
    # Automatically detect whether the dataset has pre-split train/test
    # Known pre-split datasets: realvul/RealVul
    if "realvul" in config.dataset_name.lower():
        train_dataset, test_dataset, tokenizer = load_presplit_dataset()
    else:
        train_dataset, test_dataset, tokenizer = load_and_preprocess_dataset()

    # --- Load Encoder ---
    print(f"Loading encoder: {config.encoder_name}")
    encoder = AutoModel.from_pretrained(config.encoder_name, trust_remote_code=True).to(device)

    # --- Create Model ---
    print("Building VulnSentry model...")
    model = VulnSentryModel(
        encoder=encoder,
        d_model=config.d_model,
        num_heads=config.num_heads,
        d_p=config.d_p,
        d_pbar=config.d_pbar,
        dropout_rate=config.dropout_rate,
        num_label=config.num_label,
        freeze_encoder=config.freeze_encoder,
        acpce_scaling_factor=config.acpce_scaling_factor,
        fan_num_layers=config.fan_num_layers,
    ).to(device)

    num_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {num_params:,}")

    # --- Training Arguments ---
    training_args = TrainingArguments(
        output_dir=config.output_dir,
        eval_strategy=config.eval_strategy,
        save_strategy=config.save_strategy,
        per_device_train_batch_size=config.per_device_train_batch_size,
        per_device_eval_batch_size=config.per_device_eval_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        num_train_epochs=config.num_train_epochs,
        warmup_ratio=config.warmup_ratio,
        lr_scheduler_type=config.lr_scheduler_type,
        logging_strategy="steps",
        logging_steps=config.logging_steps,
        optim=config.optim,
        weight_decay=config.weight_decay,
        metric_for_best_model=config.metric_for_best_model,
        greater_is_better=config.greater_is_better,
        load_best_model_at_end=config.load_best_model_at_end,
        fp16=config.fp16,
        seed=config.seed,
    )

    # --- Trainer ---
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        tokenizer=tokenizer,
        data_collator=collate_fn,
        compute_metrics=compute_metrics,
    )

    # --- Train ---
    print("Starting training...")
    trainer.train()

    # --- Save Model ---
    save_path = os.path.join(config.output_dir, "VulnSentry.pt")
    os.makedirs(config.output_dir, exist_ok=True)
    torch.save(model.state_dict(), save_path)
    print(f"Model saved to: {save_path}")

    # Save a config snapshot for reproducibility
    config_path = os.path.join(config.output_dir, "config.json")
    config_dict = {k: v for k, v in vars(config).items() if not k.startswith("_")}
    with open(config_path, "w") as f:
        json.dump(config_dict, f, indent=2)
    print(f"Config saved to: {config_path}")

    print("Training complete.")


if __name__ == "__main__":
    main()
