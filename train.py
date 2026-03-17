import os, random, warnings
warnings.filterwarnings("ignore", category=UserWarning)
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from pathlib import Path

from config import *
from dataset import BirdDataset
from model import build_model

# Ensure Output directory exists
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # For Apple Silicon / MPS reproducibility
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def mixup_data(x, y, alpha=0.4):
    """Returns mixed inputs, pairs of targets, and lambda"""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0
    
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(DEVICE)

    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


def train_one_epoch(model, loader, criterion, optimizer, scaler):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    
    pbar = tqdm(loader, desc="  Train", leave=False)
    for mel, labels in pbar:
        mel, labels = mel.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        
        # Mixed Precision Training
        # Note: torch.cuda.amp.autocast also works for MPS in recent versions, 
        # but if there are issues, we can add a check.
        with autocast(enabled=(DEVICE.type == 'cuda')):
            if np.random.random() < 0.5:
                mel_mix, y_a, y_b, lam = mixup_data(mel, labels, MIXUP_ALPHA)
                outputs = model(mel_mix)
                loss    = mixup_criterion(criterion, outputs, y_a, y_b, lam)
            else:
                outputs = model(mel)
                loss    = criterion(outputs, labels)
        
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        
        total_loss += loss.item() * mel.size(0)
        correct    += (outputs.argmax(1) == labels).sum().item()
        total      += mel.size(0)
        
        pbar.set_postfix(loss=f"{loss.item():.4f}")
        
    return total_loss / total, correct / total * 100


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    
    for mel, labels in tqdm(loader, desc="  Val  ", leave=False):
        mel, labels = mel.to(DEVICE), labels.to(DEVICE)
        with autocast(enabled=(DEVICE.type == 'cuda')):
            outputs = model(mel)
            loss    = criterion(outputs, labels)
            
        total_loss += loss.item() * mel.size(0)
        correct    += (outputs.argmax(1) == labels).sum().item()
        total      += mel.size(0)
        
    return total_loss / total, correct / total * 100


def main():
    set_seed(RANDOM_SEED)

    # ── 1. Data Preparation ──────────────────────────────────
    # We'll use the species folders in DATA_ROOT (birdclef_multiregional_55species)
    print(f"Loading data from: {DATA_ROOT}")
    species_list  = sorted([d for d in os.listdir(DATA_ROOT) if (DATA_ROOT/d).is_dir()])
    N_CLASSES     = len(species_list)
    species_to_id = {sp: i for i, sp in enumerate(species_list)}
    id_to_species = {i: sp for sp, i in species_to_id.items()}

    records = []
    for sp in species_list:
        for f in (DATA_ROOT/sp).glob("*.ogg"):
            records.append({"filepath": str(f), "species": sp})

    df = pd.DataFrame(records)
    if df.empty:
        print(f"❌ Error: No .ogg files found in {DATA_ROOT}. Please check the path.")
        return

    df["label"] = df["species"].map(species_to_id)

    # Split: Train (70%), Val (15%), Test (15%) - ratios from config
    train_df, temp_df = train_test_split(
        df, test_size=(VAL_RATIO + TEST_RATIO), stratify=df["species"], random_state=RANDOM_SEED
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=(TEST_RATIO / (VAL_RATIO + TEST_RATIO)), stratify=temp_df["species"], random_state=RANDOM_SEED
    )

    print(f"Dataset summary:")
    print(f"  Total samples : {len(df)}")
    print(f"  Train samples : {len(train_df)}")
    print(f"  Val samples   : {len(val_df)}")
    print(f"  N Classes     : {N_CLASSES}")

    # ── 2. Loaders ───────────────────────────────────────────
    train_loader = DataLoader(
        BirdDataset(train_df, augment=True), 
        batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True
    )
    val_loader = DataLoader(
        BirdDataset(val_df, augment=False), 
        batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True
    )

    # ── 3. Model & Training Components ──────────────────────
    model     = build_model(N_CLASSES).to(DEVICE)
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTH)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-3)
    
    # T_0=10 means first restart at 10 epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=1e-6
    )
    scaler    = GradScaler()

    # ── 4. Training Loop ─────────────────────────────────────
    best_val_acc, epochs_no_improve = 0.0, 0
    print(f"\nStarting training on {DEVICE}...")

    for epoch in range(1, NUM_EPOCHS + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, scaler)
        vl_loss, vl_acc = evaluate(model, val_loader, criterion)
        scheduler.step()

        print(f"Epoch [{epoch:02d}/{NUM_EPOCHS}] Train loss:{tr_loss:.4f} acc:{tr_acc:.2f}% | Val loss:{vl_loss:.4f} acc:{vl_acc:.2f}% | LR:{optimizer.param_groups[0]['lr']:.6f}")

        if vl_acc > best_val_acc:
            best_val_acc = vl_acc
            epochs_no_improve = 0
            save_path = OUTPUT_DIR / f"best_efficientnet_b3_{N_CLASSES}species.pth"
            torch.save({
                "epoch": epoch, 
                "val_acc": vl_acc,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "n_classes": N_CLASSES,
                "id_to_species": id_to_species,
                "species_list": species_list
            }, save_path)
            print(f"  💾 Saved best model (val_acc={vl_acc:.2f}%) → {save_path.name}")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= PATIENCE:
                print(f"  ⏹ Early stopping at epoch {epoch}")
                break

    print(f"\n✅ Training complete! Best val acc: {best_val_acc:.2f}%")


if __name__ == "__main__":
    main()
