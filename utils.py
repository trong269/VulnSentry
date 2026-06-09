"""
Utility functions for training and evaluation.
"""

import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from tqdm import tqdm


def compute_metrics(eval_pred):
    """Compute classification metrics from eval predictions."""
    y_pred = np.argmax(eval_pred.predictions, axis=-1)
    y_true = eval_pred.label_ids
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
    }


def collate_fn(batch):
    """Convert a batch of dataset dicts into tensor dict for the model."""
    input_ids = torch.tensor([item["input_ids"] for item in batch])
    attention_mask = torch.tensor([item["attention_mask"] for item in batch])
    labels = torch.tensor([item["labels"] for item in batch], dtype=torch.long)
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def inference(model, dataloader, device):
    """
    Run inference over a DataLoader.

    Args:
        model: The VulnSentryModel.
        dataloader: DataLoader yielding batches with 'input_ids', 'attention_mask', 'labels'.
        device: torch device.

    Returns:
        (predictions, y_true) as numpy arrays.
    """
    model.eval()
    predictions = []
    y_true = []
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Inference"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            logits = model(input_ids, attention_mask)["logits"]
            outputs = torch.argmax(logits, dim=1)
            predictions.extend(outputs.cpu().numpy())
            y_true.extend(batch["labels"].cpu().numpy())
    return predictions, y_true
