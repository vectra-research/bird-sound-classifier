import torch
import torch.nn as nn
import torchvision.models as tv_models
import numpy as np
import librosa
import json

# ── Config (matches your local training) ────────────────
SAMPLE_RATE = 22050
DURATION    = 5
N_MELS      = 128
FMAX        = 8000
HOP_LENGTH  = 512
N_FFT       = 1024
N_SAMPLES   = SAMPLE_RATE * DURATION

DEVICE = torch.device(
    "mps"  if torch.backends.mps.is_available() else
    "cuda" if torch.cuda.is_available()         else "cpu"
)
print(f"Device: {DEVICE}")


def load_model(checkpoint_path, label_mapping_path):
    with open(label_mapping_path) as f:
        mapping = json.load(f)

    n_classes     = mapping["n_classes"]
    id_to_species = {int(k): v for k, v in mapping["id_to_species"].items()}

    # Build model
    model = tv_models.resnet18(weights=None)
    orig  = model.conv1.weight.data
    model.conv1 = nn.Conv2d(1, 64, kernel_size=7,
                            stride=2, padding=3, bias=False)
    model.conv1.weight.data = orig.mean(dim=1, keepdim=True)
    model.fc = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(model.fc.in_features, n_classes)
    )

    # Load checkpoint — handles both "model" prefix and direct
    ckpt = torch.load(checkpoint_path, map_location=DEVICE)
    
    if "model" in ckpt:
        state_dict = ckpt["model"]
    else:
        state_dict = ckpt

    # Remove "model." prefix if present
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith("model."):
            new_state_dict[k[6:]] = v  # Remove "model."
        else:
            new_state_dict[k] = v

    model.load_state_dict(new_state_dict)
    model.to(DEVICE).eval()

    print(f"✅ Model loaded! n_classes={n_classes}, species={list(id_to_species.values())}")
    return model, id_to_species, n_classes



def audio_to_mel(audio):
    """Single-channel mel — matches your local dataset.py"""
    if len(audio) < N_SAMPLES:
        audio = np.pad(audio, (0, N_SAMPLES - len(audio)))
    else:
        audio = audio[:N_SAMPLES]

    mel    = librosa.feature.melspectrogram(
        y=audio, sr=SAMPLE_RATE, n_mels=N_MELS,
        fmax=FMAX, hop_length=HOP_LENGTH, n_fft=N_FFT
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mel_db = (mel_db - mel_db.mean()) / (mel_db.std() + 1e-6)
    return mel_db   # shape: (128, T)


@torch.no_grad()
def predict(audio, model, id_to_species, top_k=5):
    mel    = audio_to_mel(audio)
    tensor = torch.FloatTensor(mel).unsqueeze(0).unsqueeze(0).to(DEVICE)
    # shape: (1, 1, 128, T)
    probs  = torch.softmax(model(tensor), dim=1)[0]

    k = min(top_k, len(id_to_species))
    top_probs, top_ids = torch.topk(probs, k=k)

    return [
        {
            "species"   : id_to_species[idx.item()],
            "confidence": round(prob.item() * 100, 2)
        }
        for prob, idx in zip(top_probs, top_ids)
    ], mel