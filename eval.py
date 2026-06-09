"""
Evaluation script for VulnSentry vulnerability detection model.

Usage:
    python eval.py                          # uses default checkpoint path
    python eval.py --checkpoint /path/to/model.pt
"""

import argparse
import json
import os
import torch
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

from config import config
from data import load_and_preprocess_dataset, load_presplit_dataset
from model import VulnSentryModel
from utils import collate_fn, inference


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate VulnSentry model")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to model checkpoint (.pt file). "
             "Defaults to OUTPUT_DIR/VulnSentry.pt from .env config.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Batch size for evaluation (default: 32).",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # --- Device ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # --- Checkpoint path ---
    if args.checkpoint:
        checkpoint_path = args.checkpoint
    else:
        checkpoint_path = os.path.join(config.output_dir, "VulnSentry.pt")
    print(f"Loading checkpoint: {checkpoint_path}")

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"Checkpoint not found at {checkpoint_path}. "
            "Run train.py first or specify a path with --checkpoint."
        )

    # --- Load Data (only test split needed) ---
    if "realvul" in config.dataset_name.lower():
        _, test_dataset, tokenizer = load_presplit_dataset()
    else:
        _, test_dataset, tokenizer = load_and_preprocess_dataset()

    # --- Load Encoder ---
    print(f"Loading encoder: {config.encoder_name}")
    encoder = AutoModel.from_pretrained(config.encoder_name, trust_remote_code=True).to(device)

    # --- Build Model & Load Weights ---
    print("Building model and loading weights...")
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

    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    print("Model loaded successfully.")

    # --- DataLoader ---
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, collate_fn=collate_fn)

    # --- Run Inference ---
    print("Running inference...")
    y_pred, y_true = inference(model, test_loader, device)
    print(f"Inference complete. {len(y_pred)} samples evaluated.")

    # --- Classification Report ---
    print("\n" + "=" * 60)
    print("Classification Report")
    print("=" * 60)
    print(classification_report(y_true=y_true, y_pred=y_pred))

    # --- Confusion Matrix ---
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_true=y_true, y_pred=y_pred, cmap="Blues", ax=ax,
    )
    ax.set_title("VulnSentry - Confusion Matrix")

    cm_path = os.path.join(config.output_dir, "confusion_matrix.png")
    os.makedirs(config.output_dir, exist_ok=True)
    plt.savefig(cm_path, dpi=150, bbox_inches="tight")
    print(f"\nConfusion matrix saved to: {cm_path}")
    plt.close()


if __name__ == "__main__":
    main()
