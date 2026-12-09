EfficientNet-Based Bird Sound Classification Using 3-Channel Mel Spectrogram
A deep learning approach for classifying bird species from audio
recordings using a three-channel Mel spectrogram representation and an
EfficientNet-B3 backbone.
Overview
This project explores automated bird-species identification from
bird-call audio. Instead of using only a static log-Mel spectrogram, the
approach combines three representations of the audio signal:
1. Mel energy --- captures the spectral content.
2. Delta --- captures the first-order temporal change (velocity).
3. Delta-Delta --- captures the second-order temporal change
   (acceleration).
The three maps are stacked into a 3 × 300 × 300 tensor and passed to
an ImageNet-pretrained EfficientNet-B3 model.
Key Features
- Three-channel Mel + Delta + Delta-Delta spectrogram input.
- EfficientNet-B3 backbone initialized with Noisy Student pretrained
  weights.
- Audio preprocessing with resampling, silence trimming,
  normalization, and fixed-duration segmentation.
- Training-time waveform augmentation, SpecAugment, and Mixup.
- AdamW optimization with cosine annealing and warm restarts.
- Evaluation using accuracy, macro F1-score, precision, and recall.
Methodology
1. Dataset
The experiments described in the paper use a 51-species subset of the
BirdCLEF multi-region dataset.

  Property                                      Details
  Bird species                                       51
Total audio recordings           Approximately 15,300
Training split             Approximately 10,710 (70%)
Validation split            Approximately 2,295 (15%)
Test split                  Approximately 2,295 (15%)
Audio segment duration                      5 seconds
Sampling rate                               32,000 Hz
Split strategy                    Stratified sampling
2. Audio Preprocessing
The audio preprocessing pipeline described in the paper includes:
- Resampling audio to 32 kHz using a polyphase filter.
- Removing leading and trailing silence using an energy threshold of
  −60 dBFS.
- Normalizing the waveform.
- Padding or randomly cropping audio to a five-second segment.
- Using a deterministic center crop during inference.
The paper uses the librosa toolkit for audio processing.
3. Three-Channel Spectrogram
The Mel spectrogram is computed using the following parameters:

  Parameter                           Value
  Mel bins                              128
FFT window size                      1024
Hop length                            512
Frequency range          50 Hz--14,000 Hz
Window function                      Hann
Raw spectrogram size            128 × 313
Model input size                300 × 300

Each channel is independently standardized, resized to 300 × 300 using
bicubic interpolation, and stacked:
- Channel 1: Static log-Mel energy.
- Channel 2: First-order temporal derivative (Delta).
- Channel 3: Second-order temporal derivative (Delta-Delta).
4. Data Augmentation
Augmentation is applied during training:
- Waveform-level perturbations: Gaussian noise, amplitude scaling,
  time shifting, and pitch shifting.
- SpecAugment: Random masking of time and frequency regions in the
  spectrogram.
- Mixup: Blending pairs of training samples and their labels using
  a sampled interpolation coefficient.
5. Model Architecture
The model uses EfficientNet-B3 with Noisy Student pretrained weights.

The classification head described in the paper is:
1. EfficientNet-B3 feature extractor.
2. Global average pooling (1536-dimensional feature vector).
3. Batch normalization.
4. Dropout (p = 0.4).
5. Fully connected layer (1536 → 256) with ReLU.
6. Dropout (p = 0.3).
7. Fully connected layer (256 → 51) for class logits.
  Model property                    Value
  Input resolution              300 × 300
Input channels                        3
Approximate parameters     12.2 million
Depth coefficient                   1.4
Width coefficient                   1.2
Resolution coefficient              1.3
Backbone dropout                    0.3
Training Configuration
The paper reports the following training configuration:

  Component                 Configuration
  Optimizer                 AdamW
Learning rate             3 × 10⁻⁴
Weight decay              1 × 10⁻⁴
Batch size                32
Maximum epochs            50
Loss                      Cross-entropy with label smoothing (ε = 0.1)
Learning-rate scheduler   Cosine annealing with warm restarts
Early stopping            Patience of 10 epochs
Model selection           Best validation accuracy
Results
The paper reports the following validation results:
  Model                 Input                          Validation accuracy
  ResNet-18 baseline    1-channel Mel                               80.22%
EfficientNet-B3       3-channel Mel +                         88.75%
(proposed)            Delta + Delta-Delta
Additional reported results:
- Macro F1-score: 0.83 in the abstract.
- The three-channel input ablation reports 88.75%, compared with
  86.93% for a one-channel Mel input using EfficientNet-B3.
- The full augmentation pipeline reports 88.75% validation
  accuracy.
- The paper's selected-species metrics table reports a macro-average
  F1-score of 84.53%.
Note: These are results reported in the research paper. Reproduction of
the experiments requires the original implementation, dataset access,
and matching evaluation setup.
Workflow
Bird audio recordings
        |
        v
Audio preprocessing
(resampling, silence removal, normalization, 5-second segments)
        |
        v
Three-channel spectrogram generation
(Mel + Delta + Delta-Delta)
        |
        v
Training-time augmentation
(waveform augmentation + SpecAugment + Mixup)
        |
        v
EfficientNet-B3
        |
        v
Classification head
        |
        v
Predicted bird species
Technologies and Methods
The paper identifies or describes the following tools and methods:
- Python
- Librosa
- EfficientNet-B3
- Noisy Student pretraining
- Mel spectrograms and temporal derivatives
- Waveform augmentation
- SpecAugment
- Mixup
- AdamW
- Cosine annealing with warm restarts
The paper does not specify a complete software environment, dependency
lockfile, source-code layout, or command-line training interface. Those
details should be added to this README when the implementation
repository is finalized.
Future Scope
The paper identifies the following possible extensions:
- Extend the system to multi-label classification for recordings
  containing multiple animals.
- Explore models that capture longer-term temporal relationships.
- Investigate few-shot learning to improve performance when labeled
  examples are limited.
Authors
- Tellakula Adesh Narayana --- Department of CSE (AI & ML),
  Vardhaman College of Engineering
- Cherupally Aishwarya --- Department of CSE (AI & ML), Vardhaman
  College of Engineering
- Sameera Shazmeen --- Department of CSE (AI & ML), Vardhaman
  College of Engineering
Faculty author: M. A. Jabbar --- Department of CSE (AI & ML),
Vardhaman College of Engineering
Publication
"EfficientNet-Based Bird Sound Classification Using 3-Channel Mel
Spectrogram"

2026 IEEE International Conference on Applied Intelligence Devices,
Machine Learning, and Data Science (AIDML), Bilaspur, India, August
7--8, 2026.
