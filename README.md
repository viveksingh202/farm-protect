
# 🌿 Farm-Protect — Smart Farmer Guidance System

An AI-powered plant disease detection and classification system using Deep Learning, Transfer Learning, Transformer Attention and Explainable AI.

## 🚀 Live Demo

https://farm-protect.streamlit.app/

The application is deployed on Streamlit Community Cloud and can be accessed directly through a web browser.

## 📖 Project Overview

Farm-Protect helps users identify plant leaf diseases by analyzing images of crop leaves. The system uses a trained deep learning model to predict disease categories, display confidence scores and generate Grad-CAM visualizations.

## ✨ Key Features

- AI-based plant disease detection
- Real-time image classification
- Image upload and preview
- Nine plant health classification categories
- Top three disease predictions
- Model confidence scores
- Grad-CAM heatmap visualization
- Heatmap overlay on the original leaf image
- Built-in sample images
- Downloadable prediction summary
- Cloud-based web application

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| TensorFlow | Deep learning framework |
| Keras | Model development |
| MobileNetV2 | CNN-based feature extraction |
| Transfer Learning | Pretrained feature extraction |
| Transformer Attention | Feature relationship analysis |
| Grad-CAM | Explainable AI |
| NumPy | Numerical operations |
| Pillow | Image processing |
| Streamlit | Web application |
| GitHub | Source code management |
| Streamlit Community Cloud | Cloud deployment |

## 🌱 Supported Crops and Diseases

| Crop | Supported Classes |
|---|---|
| Corn | Common Rust, Northern Leaf Blight, Healthy |
| Potato | Early Blight, Late Blight, Healthy |
| Tomato | Early Blight, Late Blight, Healthy |

## 🧠 Model Architecture

The model combines a pretrained MobileNetV2 convolutional neural network with transformer attention for plant leaf classification.

```mermaid
flowchart TD
    A[Plant Leaf Image] --> B[Image Preprocessing]
    B --> C[MobileNetV2 CNN]
    C --> D[Transformer Attention]
    D --> E[Classification Head]
    E --> F[Disease Prediction]
    E --> G[Grad-CAM Analysis]
    C --> G
    G --> H[Heatmap Visualization]
    F --> I[Streamlit Dashboard]
    H --> I
```

## 📊 Explainable AI — Grad-CAM

Gradient-weighted Class Activation Mapping helps visualize which image regions positively influence the model's prediction.

- Red: Stronger positive influence
- Yellow: Moderate positive influence
- Blue: Lower positive influence

The heatmap improves model interpretability but does not establish verified disease boundaries.

## 📁 Project Structure

```text
farm-protect/
├── app.py
├── inference.py
├── farm_protect_model.keras
├── farm_protect_classes.json
├── requirements.txt
├── manifest.json
├── corn_common_rust.jpg
├── potato_late_blight.jpg
├── tomato_healthy.jpg
├── config.toml
├── .gitignore
└── README.md
```

## ⚙️ Local Installation

### 1. Clone the repository

```bash
git clone https://github.com/viveksingh202/farm-protect.git
cd farm-protect
```

### 2. Install dependencies

Python 3.12 is recommended.

```bash
pip install -r requirements.txt
```

### 3. Run the application

```bash
streamlit run app.py
```

### 4. Open in your browser

```text
http://localhost:8501
```

## ☁️ Cloud Deployment

- Platform: Streamlit Community Cloud
- Source control: GitHub
- Python version: 3.12
- Hosting plan: Free
- Entry point: app.py
- Deployment mode: Model inference

The trained model is included in the repository. Retraining is not required to run the application.

## 📸 How to Use

1. Open the live application.
2. Upload a plant leaf image or choose a sample.
3. Click the Analyze Leaf button.
4. View the predicted plant disease.
5. Check the confidence score.
6. View the Grad-CAM heatmap and overlay.
7. Download the prediction summary if required.

## 📚 Dataset

The model was developed using a small collection derived from the PlantVillage dataset, containing selected corn, potato and tomato leaf disease categories.

Reference: Mohanty, Hughes and Salathé (2016), Using Deep Learning for Image-Based Plant Disease Detection.

## 🔮 Future Scope

- Support additional agricultural crops
- Expand the plant disease dataset
- Improve field-image classification
- Add multilingual farmer guidance
- Develop a mobile application
- Integrate agricultural expert recommendations

## ⚠️ Disclaimer

This project is developed for academic and educational purposes. Predictions are limited to the trained categories. Model confidence is not equivalent to overall model accuracy or a confirmed agricultural diagnosis.

## 🔗 Project Links

- Live Application: https://farm-protect.streamlit.app/
- GitHub Repository: https://github.com/viveksingh202/farm-protect

---

Developed as an academic Artificial Intelligence and Machine Learning project.

🌿 Empowering smarter agriculture through Artificial Intelligence.

---

## 📸 Application Screenshots

### 1. Plant Disease Prediction

![Disease Prediction](Screenshot%202026-12-17%20100305.png)

### 2. Explainable AI — Grad-CAM Visualization

![Grad-CAM Visualization](Screenshot%202026-12-17%20100701.png)

---

## 🚀 Experience Farm-Protect

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://farm-protect.streamlit.app/)

🌿 Smart Agriculture Powered by Artificial Intelligence.
