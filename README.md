# 📸 Image Captioning Using Deep Learning

An end-to-end **Image Captioning** project that uses Deep Learning and Computer Vision to automatically generate natural-language descriptions for images.

The project combines a **ResNet50 CNN Encoder** with an **LSTM Decoder**, trained using the **Flickr30k dataset**, and provides an interactive web application built with Streamlit.


## 🌐 Live Demo

Try the deployed application:

[**Image Captioning Web App**](https://image-captioning-11.streamlit.app/)

Upload an image, generate a caption, and see how the trained model describes its visual content.

---

## 📌 Project Overview

Image Captioning is a task that combines Computer Vision and Natural Language Processing (NLP). Its goal is to understand the content of an image and generate a meaningful textual description.

This project implements an encoder-decoder architecture:

- **Encoder:** Pretrained ResNet50 extracts visual features from the input image.
- **Decoder:** An LSTM network generates a caption word by word using the extracted image features.

The model is implemented using PyTorch, and the application is deployed using Streamlit.

## 🧠 Model Architecture

The project follows a CNN–RNN Encoder-Decoder architecture.

### 1. CNN Encoder — ResNet50

ResNet50 is used as a pretrained feature extractor.

- Uses pretrained ImageNet weights.
- Removes the final classification layer.
- Freezes the encoder parameters.
- Extracts a 2048-dimensional feature vector from each image.

### 2. LSTM Decoder

The LSTM Decoder converts image features into a sequence of words.

Its main components include:

- **Embedding Layer:** Converts word indices into dense vector representations.
- **Initial Hidden State:** Initialized using image features.
- **Initial Cell State:** Initialized using image features.
- **LSTM Layer:** Processes the caption sequence.
- **Dropout:** Helps reduce overfitting.
- **Fully Connected Layer:** Predicts the next word from the vocabulary.

### 3. Caption Generation

The generation process starts with a `<start>` token.

At each step, the decoder predicts the next word. The process continues until the `<end>` token is generated or the maximum caption length is reached.

### Architecture Flow

```text
             Input Image
                  |
                  v
          Image Preprocessing
                  |
                  v
           ResNet50 Encoder
                  |
                  v
       2048-Dimensional Features
                  |
                  v
            LSTM Decoder
                  |
                  v
          Word-by-Word Prediction
                  |
                  v
          Generated Caption
```

---

## 📊 Dataset

The model is trained using the **Flickr30k Dataset**.

Flickr30k contains images paired with natural-language descriptions, providing training examples for learning the relationship between visual content and text.

The project uses separate dataset splits:

- `train.json`
- `val.json`
- `test.json`

The image directory is expected at:

```text
Data/Data_30K/flickr30k-images/
```

**Note:** The dataset images are not included in this repository. You need to obtain the Flickr30k dataset separately and place the files in the expected directory structure.

---

## 🛠️ Technologies & Libraries

| Technology           | Purpose                            |
| -------------------- | ---------------------------------- |
| Python               | Main programming language          |
| PyTorch              | Deep Learning framework            |
| Torchvision          | ResNet50 and image transformations |
| ResNet50             | Visual feature extraction          |
| LSTM                 | Caption sequence generation        |
| NumPy                | Numerical operations               |
| Pandas               | Data processing                    |
| Pillow               | Image loading and processing       |
| OpenCV               | Image processing                   |
| Scikit-learn         | Machine Learning utilities         |
| Matplotlib & Seaborn | Visualization                      |
| Streamlit            | Interactive web application        |
| PyYAML               | Configuration management           |

---

## 📁 Project Structure

```text
image-captioning/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── Data/
│   └── Data_30K/
│       ├── train.json
│       ├── val.json
│       ├── test.json
│       └── flickr30k-images/
│
├── artifacts/
│   └── preprocessing_artifacts.json
│
├── checkpoints/
│   ├── flickr30k_384_best_model.pth
│   └── flickr30k_training_history.json
│
├── configuration/
│   ├── __init__.py
│   ├── config.yaml
│   ├── config_flickr30k.yaml
│   └── config_loader.py
│
├── features/
│   └── flickr30k_features.pt
│
├── models/
│   └── decoder.py
│
├── src/
│   ├── __init__.py
│   ├── caption_processor.py
│   ├── evaluate_flickr30k_generation.py
│   ├── extract_flickr30k_features.py
│   ├── flickr30k_dataloader.py
│   ├── flickr30k_dataset.py
│   ├── flickr30k_feature_dataset.py
│   ├── generate_flickr30k.py
│   ├── image_preprocessing.py
│   ├── inspect_flickr30k_checkpoint.py
│   ├── inspect_flickr30k_features.py
│   ├── predict_flickr30k.py
│   ├── test_caption_processor.py
│   ├── test_flickr30k_feature_dataset.py
│   ├── test_flickr30k_generation.py
│   ├── test_flickr30k_model.py
│   ├── test_flickr30k_training_step.py
│   └── train_flickr30k.py
│
├── inspect_flickr30k.py
├── test_decoder.py
├── test_flickr30k_dataset.py
├── test_flickr30k_features.py
└── test_resnet.py
```

---

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/abdallahhashem1/image-captioning.git

cd image-captioning
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it:

**Windows:**

```bash
.venv\Scripts\activate
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare the Dataset

Download the Flickr30k dataset and arrange the files according to the dataset paths in:

```text
configuration/config_flickr30k.yaml
```

### 5. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

---

## 🖥️ Web Application

The project includes an interactive Streamlit interface.

Main features:

- Upload images in JPG, JPEG, and PNG formats.
- Preview the uploaded image.
- Generate an image caption using the trained model.
- Display the generated caption alongside the input image.
- Automatically use CUDA when available, otherwise fall back to CPU.

**Live Application:** [Open Image Captioning](https://image-captioning-11.streamlit.app/)

---

## ⚠️ Limitations

- Generated captions depend on the visual patterns learned from the training dataset.
- Images that differ significantly from the training distribution may produce less accurate descriptions.
- The model may overlook small objects, fine-grained details, or complex relationships between objects.

---

## 🔮 Future Improvements

Potential directions for improving the project include:

- Experimenting with different CNN feature extractors.
- Exploring Attention-based architectures.
- Experimenting with alternative sequence decoders.
- Improving data preprocessing and augmentation.
- Evaluating generated captions using BLEU, METEOR, and CIDEr.
- Improving generalization to images outside the training dataset.

---

## 🎯 Project Goal

The goal of this project is to build an image-to-text generation system from the ground up, understand the CNN–RNN architecture, and deploy the trained model through an accessible web application.

---

## 👨‍💻 Author

**Abdallah Hashem**

- GitHub: [@abdallahhashem1](https://github.com/abdallahhashem1)
- Project Repository: [Image Captioning](https://github.com/abdallahhashem1/image-captioning)
- Live Demo: [Image Captioning Web App](https://image-captioning-11.streamlit.app/)

---


