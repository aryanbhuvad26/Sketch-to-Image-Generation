# 🚔 Sketch-to-Face Generation and Criminal Identification System

An AI-powered system that converts facial sketches into realistic face images using **Pix2Pix GAN** and performs criminal identification using **DeepFace** facial recognition.

This project combines **Computer Vision**, **Deep Learning**, **Image-to-Image Translation**, and **Face Recognition** technologies to assist in forensic investigations and criminal identification.

---

## ✨ Features

- 🎨 Convert facial sketches into realistic face images
- 🧠 Pix2Pix GAN with U-Net Generator architecture
- 👮 Criminal database face matching
- 🔍 DeepFace-based facial feature extraction
- 📊 Similarity and confidence score calculation
- 🌐 Full-stack web application
- ⚡ Real-time image generation and identification

---

## 🛠️ Tech Stack

### Backend
- Python
- Flask
- PyTorch
- Pix2Pix GAN
- DeepFace
- OpenCV
- NumPy
- Pandas

### Frontend
- React.js
- Vite
- HTML
- CSS
- JavaScript

---

## 📂 Project Structure

```text
Sketch-to-Face-System
│
├── backend
│   ├── app.py
│   ├── criminal_records.csv
│   ├── face_database_cache1.pkl
│   └── results/
│       └── checkpoints/
│           └── checkpoint_epoch_batch_para_500.pth
│
├── frontend
│   ├── src
│   ├── public
│   ├── package.json
│   └── vite.config.js
│
└── README.md
```

---

## 🚀 Installation

### Clone the Repository

```bash
git clone https://github.com/your-username/sketch-to-face-system.git
cd sketch-to-face-system
```

### Backend Setup

```bash
cd backend

pip install -r requirements.txt

python app.py
```

The Flask server will start at:

```
http://localhost:5000
```

### Frontend Setup

```bash
cd frontend

npm install

npm run dev
```

The React application will start at:

```
http://localhost:5173
```

---

## 🔄 Project Workflow

```text
Facial Sketch
       ↓
Preprocessing
       ↓
Pix2Pix Generator
       ↓
Generated Face Image
       ↓
DeepFace Feature Extraction
       ↓
Criminal Database Matching
       ↓
Criminal Record Retrieval
```

---

## 🧠 Model Architecture

### Pix2Pix GAN

The Sketch-to-Face model uses a **Conditional Generative Adversarial Network (cGAN)** consisting of:

### Generator
- U-Net Architecture
- Encoder-Decoder Network
- Skip Connections
- Image-to-Image Translation

### Discriminator
- PatchGAN Discriminator
- Adversarial Learning

### Face Recognition
- DeepFace Framework
- FaceNet Embeddings
- Cosine Similarity Matching

---

## 📡 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Server Health Check |
| POST | `/api/generate` | Generate Face from Sketch |
| POST | `/api/check-criminal-records` | Search Criminal Database |
| GET | `/api/model-info` | Retrieve Model Information |

---

## 🎯 Applications

- Criminal Investigation
- Forensic Sketch Analysis
- Missing Person Identification
- Law Enforcement Support
- AI-Assisted Face Reconstruction
- Digital Forensics

---

## 🔮 Future Improvements

- Higher resolution image generation
- Real-time webcam support
- Multiple GAN model comparison
- Cloud deployment
- Enhanced facial recognition accuracy
- Multi-person identification

---

## ⚠️ Note

Due to GitHub file size limitations, the following files are not included in this repository:

- Trained Pix2Pix model weights (`.pth`)
- Face database (`.pkl`)
- Training datasets

Please download these files separately and place them in their respective directories.

---

## 🏷️ Tags

`Artificial Intelligence` • `Machine Learning` • `Deep Learning` • `Computer Vision` • `Pix2Pix GAN` • `DeepFace` • `PyTorch` • `Flask` • `React` • `Face Recognition`

---

### ⭐ If you found this project useful, please consider giving it a star.
