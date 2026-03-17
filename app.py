import streamlit as st
import numpy as np
import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tempfile, os
from pathlib import Path
import torch

from config import *
from dataset import audio_to_3ch_mel
from evaluate import load_model

# ── Page Config ──────────────────────────────────────────
st.set_page_config(
    page_title="🐦 Bird Sound Classifier",
    page_icon="🐦",
    layout="wide"
)


# ── Load Model ───────────────────────────────────────────
@st.cache_resource
def get_cached_model():
    # Find the best checkpoint
    checkpoints = list(OUTPUT_DIR.glob("best_efficientnet_b3_*species.pth"))
    if not checkpoints:
        # Fallback to a default name if exists
        checkpoint_path = CHECKPOINT_DIR / "best_efficientnet_b3_55species.pth"
        if not checkpoint_path.exists():
            return None, None, 0
    else:
        checkpoint_path = sorted(checkpoints)[-1]
    
    model, id_to_species = load_model(str(checkpoint_path))
    return model, id_to_species, len(id_to_species)


model, id_to_species, n_classes = get_cached_model()

if model is None:
    st.error("❌ No trained model checkpoint found. Please run `train.py` first.")
    st.stop()

species_list = list(id_to_species.values())


# ── Prediction Logic ─────────────────────────────────────
def predict_streamlit(audio, model, id_to_species, top_k=5):
    """Wraps the prediction logic for Streamlit usage"""
    if len(audio) < N_SAMPLES:
        audio = np.pad(audio, (0, N_SAMPLES - len(audio)))
    else:
        audio = audio[:N_SAMPLES]

    mel_3ch = audio_to_3ch_mel(audio, augment=False)
    tensor  = torch.FloatTensor(mel_3ch).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(tensor)
        probs  = torch.softmax(logits, dim=1)[0]

    top_probs, top_ids = torch.topk(probs, k=min(top_k, n_classes))
    results = []
    for i, p in zip(top_ids, top_probs):
        results.append({
            "species": id_to_species[i.item()],
            "confidence": round(p.item() * 100, 2)
        })
    
    return results, mel_3ch[0] # Return the first channel (Mel DB) for visualization


# ── Plot Helpers ─────────────────────────────────────────
def plot_mel(mel_db):
    fig, ax = plt.subplots(figsize=(10, 3))
    im = ax.imshow(mel_db, aspect="auto", origin="lower", cmap="magma")
    ax.set_title("Mel Spectrogram (Channel 0)", fontweight="bold")
    ax.set_xlabel("Time Frames")
    ax.set_ylabel("Mel Bins (128)")
    plt.colorbar(im, ax=ax, label="dB")
    plt.tight_layout()
    return fig


def plot_waveform(audio):
    fig, ax = plt.subplots(figsize=(10, 2))
    ax.plot(np.linspace(0, DURATION, len(audio)),
            audio, color="#1DB954", linewidth=0.5)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.set_title("Waveform")
    ax.set_facecolor("#0e1117")
    fig.patch.set_facecolor("#0e1117")
    for item in ([ax.title, ax.xaxis.label, ax.yaxis.label]
                 + ax.get_xticklabels() + ax.get_yticklabels()):
        item.set_color("white")
    plt.tight_layout()
    return fig


def plot_confidence_bar(results):
    species = [r["species"] for r in results]
    confs   = [r["confidence"] for r in results]
    colors  = ["#1DB954" if i == 0 else "#4a9eff"
               for i in range(len(results))]
    fig, ax = plt.subplots(figsize=(8, 3))
    bars = ax.barh(species[::-1], confs[::-1], color=colors[::-1])
    ax.set_xlabel("Confidence (%)")
    ax.set_xlim(0, 100)
    for bar, conf in zip(bars, confs[::-1]):
        ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
                f"{conf}%", va="center", fontweight="bold")
    ax.set_facecolor("#0e1117")
    fig.patch.set_facecolor("#0e1117")
    for item in ([ax.xaxis.label] + ax.get_xticklabels()
                 + ax.get_yticklabels()):
        item.set_color("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    return fig


# ── Sidebar ───────────────────────────────────────────────
with st.sidebar:
    st.header("🐦 About")
    st.markdown(f"""
    **Model:** EfficientNet-B3
    **Species:** {n_classes}
    **Sample Rate:** {SAMPLE_RATE} Hz
    **Input:** 3-channel Mel (Mel+Delta+Delta2)
    **Device:** {DEVICE}
    """)

    st.markdown("---")
    st.header("⚙️ Settings")
    top_k     = st.slider("Top-K Predictions", 1, min(10, n_classes), 5)
    show_wave = st.checkbox("Show Waveform",        value=True)
    show_mel  = st.checkbox("Show Mel Spectrogram", value=True)
    show_bar  = st.checkbox("Show Confidence Chart", value=True)


# ── Main ─────────────────────────────────────────────────
st.title("🐦 Bird Sound Classifier")
st.markdown(f"**EfficientNet-B3 · {n_classes} Species · Local Model**")
st.markdown("---")

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📁 Upload Bird Audio")
    uploaded = st.file_uploader(
        "Upload recording (.ogg / .wav / .mp3)",
        type=["ogg", "wav", "mp3", "flac"]
    )

if uploaded:
    # Save to temp file
    suffix = Path(uploaded.name).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded.read())
        tmp_path = tmp.name

    audio, _ = librosa.load(tmp_path, sr=SAMPLE_RATE, duration=DURATION)
    os.unlink(tmp_path)

    with col1:
        st.audio(uploaded)
        st.success(f"✅ {uploaded.name} · {len(audio)/SAMPLE_RATE:.1f}s · {SAMPLE_RATE}Hz")
        if show_wave:
            st.pyplot(plot_waveform(audio))

    with col2:
        st.subheader("🔍 Classification Result")
        with st.spinner("🔬 Analyzing bird call..."):
            results, mel_viz = predict_streamlit(audio, model, id_to_species, top_k)

        # Top prediction card
        top = results[0]
        color = "#1DB954" if top["confidence"] > 70 else \
                "#ffa500"  if top["confidence"] > 40 else "#ff4444"

        st.markdown(f"""
        <div style='background:{color};padding:24px;border-radius:12px;
                    text-align:center;margin-bottom:20px'>
            <h2 style='color:white;margin:0'>🏆 {top['species'].upper()}</h2>
            <h3 style='color:white;margin:0'>{top['confidence']}% confidence</h3>
        </div>
        """, unsafe_allow_html=True)

        # All predictions
        st.markdown("**Top Predictions:**")
        for r in results:
            c1, c2, c3 = st.columns([2, 4, 1])
            with c1:
                st.write(f"**{r['species']}**")
            with c2:
                st.progress(r["confidence"] / 100)
            with c3:
                st.write(f"{r['confidence']}%")

    # Charts below
    if show_bar:
        st.markdown("---")
        st.subheader("📊 Confidence Chart")
        st.pyplot(plot_confidence_bar(results))

    if show_mel:
        st.markdown("---")
        st.subheader("🎵 Mel Spectrogram")
        st.pyplot(plot_mel(mel_viz))

else:
    with col2:
        st.info("👆 Upload a `.ogg` or `.wav` bird recording to classify")

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:gray'>"
    f"Bird Sound Classification · EfficientNet-B3 · {n_classes} Species · Local Dev"
    "</div>",
    unsafe_allow_html=True
)
