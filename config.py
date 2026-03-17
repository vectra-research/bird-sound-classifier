import torch
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────
PROJECT_ROOT  = Path(__file__).parent
DATA_ROOT     = PROJECT_ROOT / "birdclef_multiregional_55species"
SUBSET_DIR    = PROJECT_ROOT / "data" / "subset_5species"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
OUTPUT_DIR    = PROJECT_ROOT / "outputs"
LOG_DIR       = PROJECT_ROOT / "logs"

# Create dirs if they don't exist
for d in [SUBSET_DIR, CHECKPOINT_DIR, OUTPUT_DIR, LOG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ── Dataset ────────────────────────────────────────────────────────────────
N_SPECIES     = 5          # Start with 5, scale to 55 later
SAMPLE_RATE   = 32000
DURATION      = 5
N_MELS        = 128
FMAX          = 16000
HOP_LENGTH    = 512
N_FFT         = 1024
N_SAMPLES     = SAMPLE_RATE * DURATION

# ── Training ───────────────────────────────────────────────────────────────
BATCH_SIZE    = 32
LR            = 3e-4
NUM_EPOCHS    = 30
WARMUP_EPOCHS = 5
LABEL_SMOOTH  = 0.1
MIXUP_ALPHA   = 0.4
RANDOM_SEED   = 42
PATIENCE      = 7
NUM_WORKERS   = 0

# ── Device (auto-detect MPS for your Apple Silicon Mac) ───────────────────
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

# ── Splits ─────────────────────────────────────────────────────────────────
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15

if __name__ == "__main__":
    print("=" * 50)
    print(f"PROJECT_ROOT : {PROJECT_ROOT}")
    print(f"DATA_ROOT    : {DATA_ROOT}")
    print(f"DEVICE       : {DEVICE}")
    print(f"DATA_ROOT exists: {DATA_ROOT.exists()}")
    species = [f.name for f in DATA_ROOT.iterdir() if f.is_dir()]
    print(f"Species found: {len(species)}")
    print(f"First 5      : {species[:5]}")
    print("=" * 50)
