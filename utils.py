import json
import torch
import random
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import confusion_matrix, classification_report
from config import CHECKPOINT_DIR, OUTPUT_DIR


# ── 1. Reproducibility ─────────────────────────────────────────────────────
def set_seed(seed: int = 42):
    """Fix all random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.mps.manual_seed(seed) if torch.backends.mps.is_available() else None
    torch.cuda.manual_seed_all(seed)


# ── 2. Checkpointing ───────────────────────────────────────────────────────
def save_checkpoint(model, optimizer, epoch, val_acc, filename="best_model.pth"):
    """Save model weights + training state"""
    path = CHECKPOINT_DIR / filename
    torch.save({
        "epoch"     : epoch,
        "val_acc"   : val_acc,
        "model"     : model.state_dict(),
        "optimizer" : optimizer.state_dict(),
    }, path)
    print(f"  💾 Checkpoint saved → {path.name}  (val_acc={val_acc:.4f})")


def load_checkpoint(model, optimizer=None, filename="best_model.pth"):
    """Load model weights from checkpoint"""
    path = CHECKPOINT_DIR / filename
    if not path.exists():
        print(f"❌ No checkpoint found at {path}")
        return model, optimizer, 0, 0.0

    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    if optimizer:
        optimizer.load_state_dict(ckpt["optimizer"])

    print(f"✅ Loaded checkpoint: epoch={ckpt['epoch']}, val_acc={ckpt['val_acc']:.4f}")
    return model, optimizer, ckpt["epoch"], ckpt["val_acc"]


# ── 3. Training curves ─────────────────────────────────────────────────────
def plot_training_curves(train_losses, val_losses, train_accs, val_accs):
    """Plot and save loss + accuracy curves"""
    epochs = range(1, len(train_losses) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Loss
    ax1.plot(epochs, train_losses, "b-o", label="Train Loss", markersize=4)
    ax1.plot(epochs, val_losses,   "r-o", label="Val Loss",   markersize=4)
    ax1.set_title("Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Accuracy
    ax2.plot(epochs, train_accs, "b-o", label="Train Acc", markersize=4)
    ax2.plot(epochs, val_accs,   "r-o", label="Val Acc",   markersize=4)
    ax2.set_title("Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.suptitle("Training Curves", fontsize=14, fontweight="bold")
    plt.tight_layout()

    path = OUTPUT_DIR / "training_curves.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  📊 Training curves saved → {path.name}")


# ── 4. Confusion matrix ────────────────────────────────────────────────────
def plot_confusion_matrix(y_true, y_pred, class_names):
    """Plot and save confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm_pct, annot=True, fmt=".1f", cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax
    )
    ax.set_title("Confusion Matrix (%)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    plt.tight_layout()

    path = OUTPUT_DIR / "confusion_matrix.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  📊 Confusion matrix saved → {path.name}")

    return cm


# ── 5. Classification report ───────────────────────────────────────────────
def save_classification_report(y_true, y_pred, class_names):
    """Save per-class precision, recall, F1 to text file"""
    report = classification_report(y_true, y_pred, target_names=class_names)
    print("\nClassification Report:")
    print(report)

    path = OUTPUT_DIR / "classification_report.txt"
    with open(path, "w") as f:
        f.write(report)
    print(f"  📄 Report saved → {path.name}")

    return report


# ── 6. Label mapping loader ────────────────────────────────────────────────
def load_label_mapping(mapping_path):
    """Load species ↔ id mapping from JSON"""
    with open(mapping_path) as f:
        mapping = json.load(f)
    return mapping["species_to_id"], mapping["id_to_species"], mapping["n_classes"]


# ── Quick test ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from config import RANDOM_SEED, SUBSET_DIR

    print("=" * 50)
    print("TESTING UTILS")
    print("=" * 50)

    # Seed
    set_seed(RANDOM_SEED)
    print("\n✅ set_seed() works")

    # Label mapping
    s2i, i2s, n = load_label_mapping(SUBSET_DIR / "label_mapping.json")
    print(f"\n✅ load_label_mapping() works")
    print(f"   n_classes : {n}")
    print(f"   mapping   : {s2i}")

    # Dummy training curves
    train_losses = [1.6, 1.4, 1.2, 1.0, 0.8, 0.7, 0.6, 0.5, 0.45, 0.4]
    val_losses   = [1.7, 1.5, 1.3, 1.1, 0.9, 0.85, 0.8, 0.75, 0.7, 0.68]
    train_accs   = [20, 35, 50, 60, 68, 74, 79, 83, 86, 88]
    val_accs     = [18, 32, 47, 57, 64, 70, 74, 77, 79, 80]
    plot_training_curves(train_losses, val_losses, train_accs, val_accs)
    print("✅ plot_training_curves() works")

    # Dummy confusion matrix
    y_true = [0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 0, 1, 2, 3]
    y_pred = [0, 1, 2, 3, 4, 0, 2, 2, 3, 4, 1, 0, 1, 2, 3]
    names  = list(s2i.keys())
    plot_confusion_matrix(y_true, y_pred, names)
    print("✅ plot_confusion_matrix() works")

    save_classification_report(y_true, y_pred, names)
    print("✅ save_classification_report() works")

    print("\n🎉 All utils working!")
    print("=" * 50)