"""Pretrained PyTorch CNN: tune a KBR-vs-other logo classifier."""
from __future__ import annotations

import argparse
import csv
import json
import logging
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

CLASSES = ["kbr", "not_kbr"]  # Fixed ordering; model logit 1 is not_kbr.
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def setup_logging(path: Path) -> logging.Logger:
    path.mkdir(parents=True, exist_ok=True)
    log = logging.getLogger("kbr_logo")
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.FileHandler(path / "training.log", encoding="utf-8"),
                    logging.StreamHandler()):
        handler.setFormatter(fmt)
        log.addHandler(handler)
    return log


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_loaders(root: Path, batch_size: int, seed: int):
    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomAffine(degrees=6, translate=(0.05, 0.05), scale=(0.8, 1.15), fill=255),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    eval_tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                                  transforms.Normalize(MEAN, STD)])
    loaders = {}
    for split, tfm in (("train", train_tf), ("val", eval_tf), ("test", eval_tf)):
        folder = root / split
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing {folder}; run collect_dataset.py and see DATASET.md")
        ds = datasets.ImageFolder(folder, transform=tfm)
        if ds.classes != CLASSES:
            raise ValueError(f"Expected class folder order {CLASSES}, got {ds.classes} in {folder}")
        if len(ds) == 0:
            raise ValueError(f"No images found in {folder}")
        loaders[split] = DataLoader(ds, batch_size=batch_size, shuffle=split == "train",
                                    num_workers=0, pin_memory=torch.cuda.is_available())
    return loaders


def build_model(unfreeze_layer4: bool, pretrained: bool = True) -> nn.Module:
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    for p in model.parameters():
        p.requires_grad = False
    if unfreeze_layer4:
        for p in model.layer4.parameters():
            p.requires_grad = True
    model.fc = nn.Sequential(nn.Dropout(0.2), nn.Linear(model.fc.in_features, 2))
    return model


def run_epoch(model, loader, criterion, optimizer, device, training: bool):
    model.train(training)
    total_loss = 0.0
    ys, ps = [], []
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * labels.size(0)
            ys.extend(labels.cpu().numpy().tolist())
            ps.extend(torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy().tolist())
    return total_loss / len(loader.dataset), np.array(ys), np.array(ps)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("artifacts"))
    p.add_argument("--logs", type=Path, default=Path("logs"))
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    logger = setup_logging(a.logs)
    seed_all(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    loaders = make_loaders(a.data, a.batch_size, a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    counts = np.bincount(loaders["train"].dataset.targets, minlength=len(CLASSES))
    class_weights = torch.tensor(counts.sum() / (len(CLASSES) * counts), dtype=torch.float32, device=device)
    logger.info("PyTorch %s device=%s class_to_idx=%s", torch.__version__, device,
                loaders["train"].dataset.class_to_idx)
    logger.info("Training class counts=%s weights=%s", counts.tolist(), class_weights.tolist())

    # Validation AUC selects the hyperparameters; the test loader is kept untouched until final scoring.
    configs = [(lr, unfreeze) for lr in (1e-3, 1e-4) for unfreeze in (False, True)]
    best = None
    rows = []
    for i, (lr, unfreeze) in enumerate(configs, 1):
        logger.info("Trial %d/%d lr=%g unfreeze_layer4=%s", i, len(configs), lr, unfreeze)
        model = build_model(unfreeze).to(device)
        optimizer = torch.optim.AdamW((q for q in model.parameters() if q.requires_grad), lr=lr)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        best_auc = -1.0
        best_state = None
        wait = 0
        for epoch in range(1, a.epochs + 1):
            train_loss, _, _ = run_epoch(model, loaders["train"], criterion, optimizer, device, True)
            val_loss, val_y, val_p = run_epoch(model, loaders["val"], criterion, None, device, False)
            auc = roc_auc_score(val_y, val_p)
            logger.info("trial=%d epoch=%d train_loss=%.4f val_loss=%.4f val_auc=%.4f",
                        i, epoch, train_loss, val_loss, auc)
            if auc > best_auc:
                best_auc, best_state, wait = auc, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, 0
            else:
                wait += 1
                if wait >= 2:
                    break
        model.load_state_dict(best_state)
        row = {"trial": i, "learning_rate": lr, "unfreeze_layer4": unfreeze,
               "best_val_auc": float(best_auc), "epochs_ran": epoch}
        rows.append(row)
        torch.save({"state_dict": model.state_dict(), "classes": CLASSES, "trial": row},
                   a.out / f"trial_{i:02d}.pt")
        if best is None or best_auc > best[0]:
            best = (best_auc, model, row)

    with (a.out / "tuning.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    val_loss, val_y, val_p = run_epoch(best[1], loaders["val"], nn.CrossEntropyLoss(weight=class_weights), None, device, False)
    threshold = max(np.linspace(0.05, 0.95, 181),
                    key=lambda t: f1_score(val_y, val_p >= t, zero_division=0))
    _, test_y, test_p = run_epoch(best[1], loaders["test"], nn.CrossEntropyLoss(weight=class_weights), None, device, False)
    pred = (test_p >= threshold).astype(int)
    metrics = {"accuracy": float(accuracy_score(test_y, pred)),
               "precision_kbr": float(precision_score(test_y, pred, pos_label=0, zero_division=0)),
               "recall_kbr": float(recall_score(test_y, pred, pos_label=0, zero_division=0)),
               "f1_kbr": float(f1_score(test_y, pred, pos_label=0, zero_division=0)),
               "roc_auc_not_kbr": float(roc_auc_score(test_y, test_p)),
               "threshold_for_not_kbr": float(threshold), "confusion_matrix_labels": CLASSES,
               "confusion_matrix": confusion_matrix(test_y, pred, labels=[0, 1]).tolist(),
               "classification_report": classification_report(test_y, pred, target_names=CLASSES,
                                                               output_dict=True, zero_division=0),
               "best_trial": best[2], "seed": a.seed, "created_utc": datetime.now(timezone.utc).isoformat()}
    torch.save({"state_dict": {k: v.detach().cpu() for k, v in best[1].state_dict().items()}, "classes": CLASSES,
                "architecture": "torchvision.resnet18", "threshold_for_not_kbr": float(threshold),
                "best_trial": best[2]}, a.out / "kbr_logo_classifier.pt")
    (a.out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (a.out / "model_card.json").write_text(json.dumps({
        "task": "binary logo image classification", "classes": CLASSES,
        "architecture": "ImageNet-pretrained ResNet18; replace FC head; optional layer4 fine-tuning",
        "input_size": [224, 224], "preprocess_mean": MEAN, "preprocess_std": STD,
        "selected_validation_auc": float(best[0]), "test_metrics": "metrics.json",
        "data_manifest": "data/manifest.csv"}, indent=2), encoding="utf-8")
    logger.info("Final held-out metrics: %s", json.dumps({k: v for k, v in metrics.items()
                                                          if k not in ("classification_report", "confusion_matrix")}))
    logger.info("Saved %s", a.out / "kbr_logo_classifier.pt")


if __name__ == "__main__":
    main()
