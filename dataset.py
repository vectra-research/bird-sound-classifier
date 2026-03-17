import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import torch
import librosa
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from config import SAMPLE_RATE, DURATION, N_MELS, FMAX, HOP_LENGTH, N_FFT, N_SAMPLES, BATCH_SIZE, SUBSET_DIR


def audio_to_3ch_mel(audio, augment=False):
    """
    Converts raw audio to a 3-channel mel spectrogram:
    Channel 0: Mel Spectrogram (dB)
    Channel 1: Delta
    Channel 2: Delta-Delta
    """
    # ── 1. Waveform Augmentation ───────────────────
    if augment:
        if np.random.random() < 0.5:
            audio += np.random.randn(len(audio)) * 0.005
        if np.random.random() < 0.4:
            audio *= np.random.uniform(0.7, 1.3)
        if np.random.random() < 0.3:
            shift = int(np.random.uniform(-0.1, 0.1) * len(audio))
            audio = np.roll(audio, shift)

    # ── 2. Mel Spectrogram ─────────────────────────
    mel    = librosa.feature.melspectrogram(
        y=audio, sr=SAMPLE_RATE, n_mels=N_MELS,
        fmax=FMAX, hop_length=HOP_LENGTH, n_fft=N_FFT
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    
    # ── 3. Delta and Delta-Delta ───────────────────
    delta  = librosa.feature.delta(mel_db)
    delta2 = librosa.feature.delta(mel_db, order=2)

    def norm(x):
        return (x - x.mean()) / (x.std() + 1e-6)

    # Stack into 3 channels [3, n_mels, time_steps]
    ch = np.stack([norm(mel_db), norm(delta), norm(delta2)], axis=0)

    # ── 4. SpecAugment (on 3-channel spectrogram) ──
    if augment:
        _, n_mels, time_steps = ch.shape
        for _ in range(2):
            f  = np.random.randint(0, 20)
            f0 = np.random.randint(0, max(1, n_mels - f))
            ch[:, f0:f0+f, :] = 0
        for _ in range(2):
            t  = np.random.randint(0, 40)
            t0 = np.random.randint(0, max(1, time_steps - t))
            ch[:, :, t0:t0+t] = 0
            
    return ch


class BirdDataset(Dataset):
    """
    PyTorch Dataset for bird sound classification.
    Returns 3-channel mel spectrogram tensors.
    """
    def __init__(self, csv_file, augment=False):
        # Allow passing either a path to a CSV or a DataFrame
        if isinstance(csv_file, (str, pd.Path)):
            self.df = pd.read_csv(csv_file).reset_index(drop=True)
        else:
            self.df = csv_file.reset_index(drop=True)
        self.augment = augment

    def __len__(self): 
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # Load and ensure fixed length
        audio, _ = librosa.load(row["filepath"], sr=SAMPLE_RATE, duration=DURATION)
        if len(audio) < N_SAMPLES:
            audio = np.pad(audio, (0, N_SAMPLES - len(audio)))
        else:
            audio = audio[:N_SAMPLES]
            
        mel3   = audio_to_3ch_mel(audio, self.augment)
        tensor = torch.FloatTensor(mel3)
        label  = torch.tensor(row["label"], dtype=torch.long)
        
        return tensor, label


# ── Quick test ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from config import OUTPUT_DIR

    print("=" * 50)
    print("TESTING 3-CHANNEL DATASET")
    print("=" * 50)

    train_csv = SUBSET_DIR / "train.csv"
    if train_csv.exists():
        train_dataset = BirdDataset(train_csv, augment=True)
        print(f"Dataset size: {len(train_dataset)}")

        # Test one item
        mel, lbl = train_dataset[0]
        print(f"Item shape: {mel.shape}")  # [3, 128, time_steps]
        print(f"Label: {lbl}")

        # Visualize 3 channels
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        titles = ["Mel DB", "Delta", "Delta-Delta"]
        for i in range(3):
            axes[i].imshow(mel[i].numpy(), aspect="auto", origin="lower", cmap="magma")
            axes[i].set_title(titles[i])
        
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "3ch_mel_demo.png", dpi=150)
        plt.close()
        print(f"📊 Visualization saved → outputs/3ch_mel_demo.png")

        # Test DataLoader
        loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
        batch_mel, batch_lbl = next(iter(loader))
        print(f"Batch mel shape : {batch_mel.shape}")
        print(f"Batch lbl shape : {batch_lbl.shape}")
        print("\n✅ 3-channel dataset working!")
    else:
        print(f"❌ Could not find {train_csv}. Run data_preparation.py first.")
    print("=" * 50)
