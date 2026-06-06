<div align="center">

# Emotion-Aware Object Detection Pipeline

### Real-Time Computer Vision using YOLOv8 + DeepFace

Detect people in real-time and recognize their facial emotions from webcam feeds or video files using modern deep learning techniques.

<img src="https://img.shields.io/badge/Python-3.10%2B-blue">
<img src="https://img.shields.io/badge/YOLOv8-Ultralytics-green">
<img src="https://img.shields.io/badge/DeepFace-Emotion%20Recognition-orange">
<img src="https://img.shields.io/badge/OpenCV-Computer%20Vision-red">

</div>

---

## Project Overview

This project combines:

### Person Detection

* YOLOv8 detects people in video frames.
* Multi-person tracking support.
* Real-time inference.

### Emotion Recognition

* DeepFace FER model classifies facial emotions.
* Confidence score generation.
* Supports multiple emotions.

### Visualization

* Bounding boxes around detected persons.
* Emotion labels and confidence scores.
* Tracking IDs for each detected individual.

---

## Features

✔ Real-time Webcam Support

✔ Video File Processing

✔ Person Detection using YOLOv8

✔ Emotion Recognition using DeepFace

✔ Person Tracking

✔ Emotion-based Color Coding

✔ Confidence Score Display

✔ FER2013 Dataset Evaluation

✔ Confusion Matrix Generation

✔ Performance Metrics Reporting

---

## Technology Stack

| Component           | Technology   |
| ------------------- | ------------ |
| Object Detection    | YOLOv8       |
| Emotion Recognition | DeepFace     |
| Computer Vision     | OpenCV       |
| Machine Learning    | Scikit-Learn |
| Data Processing     | NumPy        |
| Visualization       | Matplotlib   |
| Dataset             | FER2013      |

---

## Project Structure

```text
project/
│
├── cvProject.ipynb
├── confusion_matrix.png
├── README.md
│
├── fer2013/
│   ├── train/
│   └── test/
│
└── yolov8n.pt
```

---

## Dataset Information

### FER2013 Dataset

The Facial Expression Recognition 2013 (FER2013) dataset is a benchmark dataset for emotion recognition tasks.

### Dataset Statistics

| Category          | Count  |
| ----------------- | ------ |
| Training Images   | 28,709 |
| Validation Images | 3,589  |
| Test Images       | 3,589  |
| Total Images      | 35,887 |

### Supported Emotions

| Emotion  |
| -------- |
| Angry    |
| Disgust  |
| Fear     |
| Happy    |
| Sad      |
| Surprise |
| Neutral  |

### Image Specifications

* Resolution: **48 × 48 pixels**
* Format: Grayscale
* Face-centered images

---

## Dataset Setup

### Option 1: Download from Kaggle

Dataset Link:

https://www.kaggle.com/datasets/msambare/fer2013

After downloading:

```text
project/
└── fer2013/
    ├── train/
    └── test/
```

---

### Option 2: Download Programmatically

```python
import kagglehub

path = kagglehub.dataset_download("msambare/fer2013")

print(path)
```

---

## Requirements

### Python Version

```text
Python 3.10 – 3.12
```

> DeepFace may have compatibility issues with Python 3.13 and newer versions.

---

## Installation

### Clone Repository

```bash
git clone https://github.com/your-username/emotion-aware-object-detection.git

cd emotion-aware-object-detection
```

### Create Virtual Environment

Windows:

```bash
python -m venv venv

venv\Scripts\activate
```

Linux/Mac:

```bash
python3 -m venv venv

source venv/bin/activate
```

---

### Install Dependencies

```bash
pip install ultralytics
pip install deepface
pip install opencv-python
pip install numpy
pip install matplotlib
pip install scikit-learn
pip install kagglehub
```

Or:

```bash
pip install ultralytics deepface opencv-python numpy matplotlib scikit-learn kagglehub
```

---

## Model Downloads

### YOLOv8

Automatically downloads:

```text
yolov8n.pt
```

Approximate Size:

```text
~6 MB
```

---

### DeepFace Emotion Model

Downloads automatically during first execution.

Approximate Size:

```text
~500 MB
```

Internet connection is required during first use.

---

## How the System Works

### Step 1 — Frame Acquisition

Input source:

* Webcam
* Video File

---

### Step 2 — Person Detection

YOLOv8 detects:

```text
Class 0 = Person
```

Bounding boxes are generated around detected individuals.

---

### Step 3 — Face Region Extraction

The upper 40% of each detected person's bounding box is extracted as the probable facial region.

---

### Step 4 — Emotion Recognition

DeepFace predicts:

```text
Happy
Sad
Angry
Fear
Surprise
Disgust
Neutral
```

and returns confidence scores.

---

### Step 5 — Annotation

The system overlays:

* Bounding Boxes
* Emotion Labels
* Confidence Scores
* Tracking IDs

onto the video frame.

---

## Running the Project

### Webcam Mode

```bash
python main.py --source webcam
```

Starts real-time emotion-aware person detection.

---

### Video Mode

```bash
python main.py --source video --path videos/sample.mp4
```

Example:

```bash
python main.py --source video --path test_video.mp4
```

---

## Emotion Color Mapping

| Emotion  | Color  |
| -------- | ------ |
| Happy    | Green  |
| Sad      | Blue   |
| Angry    | Red    |
| Surprise | Orange |
| Fear     | Purple |
| Disgust  | Olive  |
| Neutral  | Gray   |
| Unknown  | Gray   |

---

## Evaluation

### YOLOv8 Evaluation

```python
evaluate_yolo_detector()
```

Metrics:

* mAP50
* mAP50-95
* Precision
* Recall

---

### Emotion Recognition Evaluation

```python
evaluate_emotion_recognizer(
    dataset_dir="fer2013/test"
)
```

Outputs:

* Classification Report
* Accuracy Score
* Confusion Matrix

---

## Sample Output

```text
Person #3

Emotion: Happy

Confidence: 96.4%
```

Displayed directly above the detected person.

---

## Performance

### Recommended Hardware

#### Minimum

* Intel i5 / Ryzen 5
* 8 GB RAM

#### Recommended

* NVIDIA GPU
* CUDA-enabled PyTorch

---

### Expected FPS

| Hardware      | FPS   |
| ------------- | ----- |
| CPU Only      | 5–15  |
| Mid-Range GPU | 20–40 |
| High-End GPU  | 40+   |

---

## Common Issues

### DeepFace Not Installed

Error:

```text
ModuleNotFoundError: No module named 'deepface'
```

Fix:

```bash
pip install deepface
```

---

### Webcam Cannot Open

Error:

```text
Cannot open webcam
```

Possible Causes:

* Webcam already in use
* Camera permissions disabled
* Wrong camera index

---

### Face Not Detected

Error:

```text
Face could not be detected
```

Fix:

```python
enforce_detection=False
```

inside DeepFace analysis.

---

### Slow Performance

Suggestions:

* Enable GPU acceleration
* Reduce frame resolution
* Skip alternate frames
* Use smaller YOLO models

---

## Future Improvements

* Custom Emotion Recognition Model
* Multi-Face Emotion Detection
* Emotion Analytics Dashboard
* Emotion Trend Analysis
* Age Prediction
* Gender Prediction
* Crowd Sentiment Analysis
* Raspberry Pi Deployment
* Jetson Nano Deployment

---

## Learning Outcomes

Through this project you will gain hands-on experience in:

* Computer Vision
* Deep Learning
* Object Detection
* Emotion Recognition
* OpenCV
* YOLOv8
* DeepFace
* Real-Time Video Processing
* Model Evaluation
* Dataset Benchmarking

---

## Author

Developed as a Computer Vision project demonstrating the integration of:

**YOLOv8 + DeepFace + OpenCV**

for real-time emotion-aware object detection.

---

<div align="center">

### If you found this project useful, consider giving it a star.

⭐ Star the Repository

</div>
