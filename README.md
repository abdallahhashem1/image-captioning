# 📸 Image Captioning Using Deep Learning

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-Flickr30k-6366F1)
![BLEU-4](https://img.shields.io/badge/Test%20BLEU--4-18.30-10B981)
[![Streamlit App](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://image-captioning-11.streamlit.app/)

An end-to-end **Image Captioning** system built from scratch in **PyTorch** that automatically generates natural-language descriptions for images.

The project combines a pretrained, frozen **ResNet50 CNN Encoder** with an **Init-Inject LSTM Decoder**, trained on the **Flickr30k** benchmark (`31,014` images, `155,070` captions), quantitatively evaluated on the full test set using **BLEU-1..4**, and deployed as an interactive **Streamlit** web application.

---

## 🌐 Live Demo

Try the deployed application directly in your browser:

👉 [**Image Captioning Web App**](https://image-captioning-11.streamlit.app/)

Upload any JPG, JPEG, or PNG image and generate a natural-language description in real time.

---

## 📌 Project Overview

Image Captioning bridges **Computer Vision (CV)** and **Natural Language Processing (NLP)** by translating visual content into coherent English sentences.

Key engineering highlights of this implementation:

- **Offline Visual Feature Caching:** Extracts 2048-d ResNet50 features once for all `31,014` images to dramatically speed up sequence training.
- **Zero Data Leakage:** Vocabulary (`19,411` tokens) and maximum sequence length (`80`) are constructed strictly from `train.json`.
- **Disciplined Optimization:** Uses Teacher Forcing, label-smoothed Cross-Entropy (`ε = 0.1`) during training vs. unsmoothed token-weighted NLL during evaluation, selective AdamW weight decay, gradient clipping (`5.0`), `ReduceLROnPlateau`, and Early Stopping.
- **Self-Contained Checkpoints:** Saves model weights, hyperparameters, vocabulary mappings, and `max_caption_length` together for standalone deployment.

---

## 🧠 Model Architecture

The system follows an **Init-Inject CNN–RNN Encoder–Decoder** design.

### 1. Visual Encoder — Pretrained ResNet50

- Uses `ResNet50_Weights.DEFAULT` pretrained on ImageNet.
- Replaces the final 1000-class classification layer (`model.fc`) with `nn.Identity()`.
- Freezes all encoder weights (`requires_grad = False`) in `eval()` mode to lock ImageNet BatchNorm statistics.
- Outputs a **2048-dimensional** feature vector per `224×224` RGB image.

### 2. Language Decoder — Init-Inject LSTM (`models/decoder.py`)

- **Initial State Projections:** Two linear layers (`init_hidden`, `init_cell`) project the 2048-d image feature into initial LSTM states `(h0, c0)` of shape `(1, B, 384)`.
- **Word Embedding:** Maps `19,411` vocabulary tokens to `256`-d dense vectors.
- **LSTM Layer:** Single-layer LSTM (`hidden_dim = 384`, `batch_first = True`).
- **Regularization & Output Head:** `Dropout(0.5)` followed by a fully connected layer (`384 → 19,411`).
- **Total Trainable Parameters:** `15,002,195` (~15.0M).

### 3. Caption Generation

Inference uses autoregressive **Greedy Decoding**: the decoder initializes `(h0, c0)` from the image features, starts with `<start>`, and predicts one word at a time until `<end>` is emitted or the maximum caption length (`80`) is reached.

```text
             Input Image (RGB)
                    │
                    ▼
     Resize (224×224) + ImageNet Norm
                    │
                    ▼
       Frozen ResNet50 Encoder
                    │
                    ▼
       2048-Dimensional Features
              ┌─────┴─────┐
              ▼           ▼
       Linear → h0   Linear → c0
              └─────┬─────┘
                    ▼
     Embedding (256) → LSTM (384) → Dropout (0.5) → FC (19,411)
                    │
                    ▼
     Autoregressive Greedy Decoding (<start> → <end>)
                    │
                    ▼
            Generated Caption
```

---

## 📊 Evaluation Results

### Test Set BLEU Scores (`Data/Data_30K/test.json`)

Evaluated across all **1,000 unseen test images** (5 human reference captions per image) using `src/evaluate_flickr30k_metrics.py` with Greedy Decoding:

| Metric | Score (%) |
| :--- | :---: |
| **BLEU-1** | **58.95** |
| **BLEU-2** | **40.68** |
| **BLEU-3** | **27.24** |
| **BLEU-4** | **18.30** |

### Training & Convergence Summary (`checkpoints/flickr30k_training_history.json`)

| Training Metric | Value |
| :--- | :--- |
| **Best Epoch** | **17 / 30** *(Early stopped at Epoch 22)* |
| **Best Validation NLL (Unsmoothed)** | **3.0305** |
| **Best Validation Perplexity** | **≈ 20.71** (`exp(3.0305)`) |
| **Trainable Parameters (Decoder)** | **15,002,195** (~15.0M) |
| **Vocabulary Size / Max Seq Length** | **19,411 tokens / 80** |
| **Optimizer & Schedule** | Selective `AdamW (lr=1e-3, wd=0.01)` + `ReduceLROnPlateau` |

---

## 🗂️ Dataset

Trained and evaluated on the **Flickr30k** dataset (5 captions per image, zero filename overlap verified via `inspect_flickr30k.py`):

| Split | File | Images | Captions |
| :--- | :--- | ---: | ---: |
| **Train** | `Data/Data_30K/train.json` | 29,000 | 145,000 |
| **Validation** | `Data/Data_30K/val.json` | 1,014 | 5,070 |
| **Test** | `Data/Data_30K/test.json` | 1,000 | 5,000 |
| **Total** | — | **31,014** | **155,070** |

The raw image directory is expected at:

```text
Data/Data_30K/flickr30k-images/
```

> **Note:** Raw dataset images are excluded from this repository. Pre-extracted ResNet50 features (`features/flickr30k_features.pt`) and the trained checkpoint (`checkpoints/flickr30k_384_best_model.pth`) are tracked via **Git LFS**.

---

## 🛠️ Technologies & Libraries

| Technology | Purpose |
| :--- | :--- |
| **Python** | Core programming language |
| **PyTorch & Torchvision** | ResNet50 encoder, LSTM decoder, training & image transforms |
| **Pillow & OpenCV** | Image loading and processing |
| **NumPy & Pandas** | Numerical and tabular data utilities |
| **PyYAML** | Centralized configuration (`configuration/config_flickr30k.yaml`) |
| **Streamlit** | Interactive web application & cloud deployment |
| **tqdm** | Progress tracking for extraction and evaluation |

---

## 📁 Project Structure

```text
image-captioning/
│
├── app.py                              # Deployed Streamlit web application
├── requirements.txt
├── README.md
├── .gitattributes                      # Git LFS tracking for .pth and .pt
├── .gitignore
│
├── Data/
│   └── Data_30K/
│       ├── train.json
│       ├── val.json
│       ├── test.json
│       └── flickr30k-images/           # (Local dataset images, gitignored)
│
├── checkpoints/
│   ├── flickr30k_384_best_model.pth    # Best trained checkpoint (Git LFS)
│   └── flickr30k_training_history.json # Logged per-epoch training telemetry
│
├── configuration/
│   ├── config_flickr30k.yaml           # Active Flickr30k hyperparameters & paths
│   ├── config.yaml                     # Legacy Flickr8k config
│   └── config_loader.py
│
├── features/
│   └── flickr30k_features.pt           # Cached (31014, 2048) ResNet50 features (Git LFS)
│
├── models/
│   └── decoder.py                      # ImageCaptioningDecoder (Init-Inject LSTM)
│
├── src/
│   ├── image_preprocessing.py          # 224×224 RGB + ImageNet normalization
│   ├── feature_extractor.py            # Frozen pretrained ResNet50 extractor
│   ├── extract_flickr30k_features.py   # Offline feature extraction pipeline
│   ├── caption_processor.py            # Regex tokenizer, train-only vocab, padding
│   ├── flickr30k_dataset.py            # Raw image dataset for extraction
│   ├── flickr30k_feature_dataset.py    # Flattened (feature, caption) dataset
│   ├── flickr30k_dataloader.py         # Train/Val/Test DataLoader builder
│   ├── train_flickr30k.py              # Training loop, AdamW, scheduler, early stop
│   ├── generate_flickr30k.py           # Checkpoint loader & Greedy Decoding
│   ├── predict_flickr30k.py            # Interactive CLI caption predictor
│   ├── evaluate_flickr30k_metrics.py   # Full test-set BLEU-1..4 evaluation
│   ├── evaluate_flickr30k_generation.py# Qualitative 20-sample test comparison

```

---

## ⚙️ Installation & Usage

### 1. Clone the Repository

```bash
git clone https://github.com/abdallahhashem1/image-captioning.git
cd image-captioning
```

*(Ensure **Git LFS** is installed so `checkpoints/flickr30k_384_best_model.pth` and `features/flickr30k_features.pt` are downloaded properly: `git lfs pull`.)*

### 2. Create & Activate a Virtual Environment

```bash
python -m venv .venv
```

- **Windows:** `.venv\Scripts\activate`
- **Linux / macOS:** `source .venv/bin/activate`

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Web Application

```bash
streamlit run app.py
```

### 5. Run Pipeline Scripts (Optional)

```bash
# Extract ResNet50 features offline (requires raw Flickr30k images)
python -m src.extract_flickr30k_features

# Train the LSTM decoder on Flickr30k
python -m src.train_flickr30k

# Evaluate BLEU-1..4 across all 1,000 test images
python -m src.evaluate_flickr30k_metrics

# Inspect 20 qualitative test samples side-by-side with ground truth
python -m src.evaluate_flickr30k_generation

# Predict caption for any local image via CLI
python -m src.predict_flickr30k
```

---

## 🖥️ Web Application

Built with **Streamlit** (`app.py`):

- Upload images in **JPG**, **JPEG**, and **PNG** formats with instant preview.
- Uses `@st.cache_resource` to load ResNet50 and the LSTM decoder once in memory.
- Uses `SHA-256` image signatures in `st.session_state` to keep predictions strictly synced with the currently uploaded image.
- Automatically leverages CUDA GPU when available and falls back smoothly to CPU.

**Live Application:** [Open Image Captioning Web App](https://image-captioning-11.streamlit.app/)

---

## ⚠️ Limitations

- **Unpruned Vocabulary (`19,411` tokens):** Rare words and typos consume ~83% of trainable parameters in the Embedding and Output FC layers, contributing to overfitting beyond Epoch 17.
- **Single Static Visual Vector:** Compressing an entire image into one 2048-d vector injected only at `t = 0` can miss fine-grained objects or complex multi-object relationships.
- **Greedy Decoding:** Choosing `argmax` at each step optimizes locally rather than maximizing full-sentence probability.
- **Out-of-Distribution Images:** Scenes far from Flickr30k's photography distribution may produce less accurate descriptions.

---

## 🔮 Future Improvements

- Add **Beam Search (`k = 3–5`)** decoding for higher caption fluency without retraining.
- Extend quantitative evaluation with **METEOR**, **ROUGE-L**, and **CIDEr** alongside BLEU-1..4.
- Prune infrequent words (`min_freq = 3–5`) to shrink vocabulary size, reduce overfitting, and train `<unk>` robustness.
- Upgrade to **Bahdanau Soft Attention** over spatial ResNet50 feature maps (`7×7×2048`) or a **ViT/CLIP + Transformer Decoder** architecture.
- Export a weights-only inference checkpoint (excluding AdamW optimizer state) to cut deployment size from ~180 MB to ~60 MB.

---

## 👨‍💻 Author

**Abdallah Hashem**

- GitHub: [@abdallahhashem1](https://github.com/abdallahhashem1)
- Project Repository: [Image Captioning](https://github.com/abdallahhashem1/image-captioning)
- Live Demo: [Image Captioning Web App](https://image-captioning-11.streamlit.app/)
