import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import os
import json
import torch
import librosa
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from tqdm import tqdm
from pathlib import Path

from config import *
from dataset import BirdDataset, audio_to_3ch_mel
from model import build_model
from utils import plot_confusion_matrix, save_classification_report


# ── Model Loading & Single Prediction (User Implementation) ─────────────────

def load_model(checkpoint_path: str):
    """
    Loads the trained model and species mapping from a checkpoint.
    """
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
    n_classes = checkpoint["n_classes"]
    # Ensure keys in id_to_species are integers for proper mapping
    id_to_species = {int(k): v for k, v in checkpoint["id_to_species"].items()}
    
    model = build_model(n_classes).to(DEVICE)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    
    return model, id_to_species


def predict(model, audio_path: str, id_to_species: dict, top_k: int = 5):
    """
    Predicts the top-K species for a single audio file.
    """
    audio, _ = librosa.load(audio_path, sr=SAMPLE_RATE, duration=DURATION)
    if len(audio) < N_SAMPLES:
        audio = np.pad(audio, (0, N_SAMPLES - len(audio)))
    else:
        audio = audio[:N_SAMPLES]

    mel = audio_to_3ch_mel(audio, augment=False)
    tensor = torch.FloatTensor(mel).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0]

    top_probs, top_ids = torch.topk(probs, k=top_k)
    results = [(id_to_species[i.item()], p.item()) for i, p in zip(top_ids, top_probs)]
    
    return results


# ── Full Test Set Evaluation ───────────────────────────────────────────────

def evaluate_test_set(checkpoint_name=None):
    """
    Performs full evaluation on the test set, generating metrics and plots.
    """
    # 1. Identify best model checkpoint
    if checkpoint_name is None:
        # Find the most recent best_efficientnet_b3_*species.pth
        checkpoints = list(OUTPUT_DIR.glob("best_efficientnet_b3_*species.pth"))
        if not checkpoints:
            print(f"❌ No checkpoints found in {OUTPUT_DIR}")
            return
        checkpoint_path = sorted(checkpoints)[-1]
    else:
        checkpoint_path = OUTPUT_DIR / checkpoint_name

    print("=" * 60)
    print(f"  EVALUATING : {checkpoint_path.name}")
    print(f"  DEVICE     : {DEVICE}")
    print("=" * 60)

    # 2. Load model and mapping
    model, id_to_species = load_model(checkpoint_path)
    n_classes = len(id_to_species)
    class_names = [id_to_species[i] for i in range(n_classes)]

    # 3. Load test data (same logic as train.py to ensure consistency)
    species_list = sorted([d for d in os.listdir(DATA_ROOT) if (DATA_ROOT/d).is_dir()])
    records = []
    for sp in species_list:
        for f in (DATA_ROOT/sp).glob("*.ogg"):
            records.append({"filepath": str(f), "species": sp})
    
    df = pd.DataFrame(records)
    species_to_id = {v: k for k, v in id_to_species.items()}
    df["label"] = df["species"].map(species_to_id)

    from sklearn.model_selection import train_test_split
    _, temp_df = train_test_split(
        df, test_size=(VAL_RATIO + TEST_RATIO), stratify=df["species"], random_state=RANDOM_SEED
    )
    _, test_df = train_test_split(
        temp_df, test_size=(TEST_RATIO / (VAL_RATIO + TEST_RATIO)), stratify=temp_df["species"], random_state=RANDOM_SEED
    )

    test_dataset = BirdDataset(test_df, augment=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    
    print(f"\n  Test samples : {len(test_dataset)}")

    # 4. Run predictions
    all_preds, all_labels, all_probs = [], [], []

    print("\nRunning predictions on test set...")
    with torch.no_grad():
        for mel, labels in tqdm(test_loader, desc="  Test"):
            mel = mel.to(DEVICE)
            logits = model(mel)
            probs = torch.softmax(logits, dim=1)
            preds = logits.argmax(dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    # 5. Accuracy & Metrics
    test_acc = (all_preds == all_labels).mean() * 100
    print(f"\n{'=' * 60}")
    print(f"  Test Accuracy : {test_acc:.2f}%")
    print(f"{'=' * 60}\n")

    # Confusion matrix
    plot_confusion_matrix(all_labels, all_preds, class_names)
    # Classification report
    save_classification_report(all_labels, all_preds, class_names)

    # Top-3 accuracy
    top3_correct = 0
    for i, label in enumerate(all_labels):
        top3 = np.argsort(all_probs[i])[-3:]
        if label in top3:
            top3_correct += 1
    top3_acc = top3_correct / len(all_labels) * 100
    print(f"  Top-1 Accuracy : {test_acc:.2f}%")
    print(f"  Top-3 Accuracy : {top3_acc:.2f}%")

    # 6. Save results summary
    results = {
        "checkpoint"   : checkpoint_path.name,
        "test_accuracy": round(test_acc, 4),
        "top3_accuracy": round(top3_acc, 4),
        "n_classes"    : n_classes,
        "class_names"  : class_names,
    }

    results_path = OUTPUT_DIR / "test_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  📄 Results saved → outputs/test_results.json")
    print("=" * 60)


if __name__ == "__main__":
    # Example: Evaluate the best model
    evaluate_test_set()
    
    # Example: Test single prediction if a sample exists
    # model, mapping = load_model(OUTPUT_DIR / "best_efficientnet_b3_55species.pth")
    # sample_path = "birdclef_multiregional_55species/amerob/XC107523.ogg"
    # if os.path.exists(sample_path):
    #     print("\nSingle File Prediction Test:")
    #     res = predict(model, sample_path, mapping)
    #     for species, prob in res:
    #         print(f"  {species:10s}: {prob:.4f}")
