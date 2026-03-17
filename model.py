import torch
import torch.nn as nn
import torchvision.models as tv_models
import timm
from config import N_MELS, SAMPLE_RATE, DURATION


# ── Helper: compute time steps from config ─────────────────────────────────
# librosa default: hop_length=512
# time_steps = ceil(n_samples / hop_length) = ceil(sr*duration / 512)
TIME_STEPS = (SAMPLE_RATE * DURATION) // 512 + 1   # ≈ 313 (for sr=32000, dur=5)


# ══════════════════════════════════════════════════════════════════════════════
# Model 1: SimpleCNN
# Use this to verify your training pipeline works
# Fast to train, good baseline
# ══════════════════════════════════════════════════════════════════════════════
class SimpleCNN(nn.Module):
    """
    Lightweight CNN for bird sound classification.
    Input  : [batch, 1, 128, 313]
    Output : [batch, n_classes]
    """

    def __init__(self, n_classes):
        super(SimpleCNN, self).__init__()

        self.features = nn.Sequential(
            # Block 1: [1, 128, 313] → [32, 64, 156]
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            # Block 2: [32, 64, 156] → [64, 32, 78]
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            # Block 3: [64, 32, 78] → [128, 16, 39]
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            # Block 4: [128, 16, 39] → [256, 8, 19]
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),   # → [256, 1, 1]
            nn.Flatten(),                   # → [256]
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, n_classes)
        )

    def forward(self, x):
        # If input has 3 channels (for timm compatibility), take only the first
        if x.shape[1] == 3:
            x = x[:, :1, :, :]
        x = self.features(x)
        x = self.classifier(x)
        return x


# ══════════════════════════════════════════════════════════════════════════════
# Model 2: ResNet18 (Transfer Learning)
# ══════════════════════════════════════════════════════════════════════════════
class ResNet18(nn.Module):
    """
    ResNet18 with ImageNet weights, adapted for single-channel or 3-channel mel spectrograms.
    Input  : [batch, 3, 128, 313]
    Output : [batch, n_classes]
    """

    def __init__(self, n_classes, pretrained=True):
        super(ResNet18, self).__init__()

        weights = tv_models.ResNet18_Weights.DEFAULT if pretrained else None
        self.model = tv_models.resnet18(weights=weights)

        # Replace final classifier
        in_features = self.model.fc.in_features   # 512
        self.model.fc = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(in_features, n_classes)
        )

    def forward(self, x):
        return self.model(x)


# ══════════════════════════════════════════════════════════════════════════════
# Model 3: EfficientNet_B3 (Transfer Learning via timm)
# ══════════════════════════════════════════════════════════════════════════════
def build_model(n_classes: int):
    """
    Builds EfficientNet-B3 model using timm.
    """
    model = timm.create_model(
        "efficientnet_b3",
        pretrained=True,
        num_classes=n_classes,
        in_chans=3
    )
    return model


# ══════════════════════════════════════════════════════════════════════════════
# Model factory: easy switching between architectures
# ══════════════════════════════════════════════════════════════════════════════
def get_model(model_name: str, n_classes: int) -> nn.Module:
    """
    Factory function to get model by name.
    Usage:
        model = get_model("simplecnn", n_classes=5)
        model = get_model("resnet18",  n_classes=5)
        model = get_model("efficientnet_b3", n_classes=5)
    """
    if model_name == "simplecnn":
        return SimpleCNN(n_classes)
    elif model_name == "resnet18":
        return ResNet18(n_classes, pretrained=True)
    elif model_name == "efficientnet_b3":
        return build_model(n_classes)
    else:
        raise ValueError(f"Unknown model '{model_name}'.")


# ── Quick test ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import json
    from config import SUBSET_DIR, DEVICE

    # Load n_classes from label mapping if it exists, else default to 5
    mapping_path = SUBSET_DIR / "label_mapping.json"
    if mapping_path.exists():
        with open(mapping_path) as f:
            n_classes = json.load(f)["n_classes"]
    else:
        n_classes = 5

    print("=" * 50)
    print("TESTING MODELS")
    print(f"n_classes : {n_classes}")
    print(f"device    : {DEVICE}")
    print("=" * 50)

    # Dummy input (3 channels, 128 mels, TIME_STEPS frames)
    dummy = torch.randn(4, 3, 128, TIME_STEPS).to(DEVICE)

    for name in ["simplecnn", "resnet18", "efficientnet_b3"]:
        model  = get_model(name, n_classes).to(DEVICE)
        output = model(dummy)

        total_params = sum(p.numel() for p in model.parameters())
        train_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        print(f"\n{name.upper()}")
        print(f"  Input  : {list(dummy.shape)}")
        print(f"  Output : {list(output.shape)}")       # [4, n_classes]
        print(f"  Total params     : {total_params:,}")
        print(f"  Trainable params : {train_params:,}")

    print("\n✅ All models working correctly!")
    print("=" * 50)
