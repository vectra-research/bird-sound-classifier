"""Prepare 5-species subset with train/val/test splits"""
import json
import pandas as pd
from sklearn.model_selection import train_test_split
from config import (DATA_ROOT, SUBSET_DIR, N_SPECIES,
                    TRAIN_RATIO, RANDOM_SEED)

def prepare_subset():
    print("=" * 50)
    print("PREPARING SUBSET DATASET")
    print("=" * 50)

    # ── 1. Get species folders ─────────────────────────
    all_species = sorted([f.name for f in DATA_ROOT.iterdir() if f.is_dir()])
    print(f"\nTotal species available : {len(all_species)}")

    selected = all_species[:N_SPECIES]
    print(f"Selected {N_SPECIES} species:")
    for sp in selected:
        n = len(list((DATA_ROOT / sp).glob("*.ogg")))
        print(f"  {sp:10s}  →  {n} recordings")

    # ── 2. Build metadata dataframe ────────────────────
    records = []
    for sp in selected:
        for f in (DATA_ROOT / sp).glob("*.ogg"):
            records.append({
                "filename"     : f.name,
                "filepath"     : str(f),
                "species"      : sp,
                "recording_id" : f.stem
            })

    df = pd.DataFrame(records)
    print(f"\nTotal recordings : {len(df)}")
    print(df["species"].value_counts().to_string())

    # ── 3. Label encoding ──────────────────────────────
    species_to_id = {sp: i for i, sp in enumerate(sorted(selected))}
    id_to_species = {i: sp for sp, i in species_to_id.items()}
    df["label"] = df["species"].map(species_to_id)

    # ── 4. Train / Val / Test split ────────────────────
    train_df, temp_df = train_test_split(
        df, test_size=1 - TRAIN_RATIO,
        stratify=df["species"], random_state=RANDOM_SEED
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.5,
        stratify=temp_df["species"], random_state=RANDOM_SEED
    )

    print(f"\nSplits:")
    print(f"  Train : {len(train_df):4d}  ({len(train_df)/len(df)*100:.1f}%)")
    print(f"  Val   : {len(val_df):4d}  ({len(val_df)/len(df)*100:.1f}%)")
    print(f"  Test  : {len(test_df):4d}  ({len(test_df)/len(df)*100:.1f}%)")

    # ── 5. Save ────────────────────────────────────────
    train_df.to_csv(SUBSET_DIR / "train.csv", index=False)
    val_df.to_csv(SUBSET_DIR / "val.csv",   index=False)
    test_df.to_csv(SUBSET_DIR / "test.csv",  index=False)

    with open(SUBSET_DIR / "label_mapping.json", "w") as f:
        json.dump({
            "species_to_id": species_to_id,
            "id_to_species": id_to_species,
            "n_classes"    : len(species_to_id)
        }, f, indent=2)

    print(f"\n✅ Files saved to: {SUBSET_DIR}")
    print("=" * 50)
    return train_df, val_df, test_df, species_to_id

if __name__ == "__main__":
    prepare_subset()