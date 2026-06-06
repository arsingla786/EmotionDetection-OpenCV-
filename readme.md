##Emotion-Aware Object Detection Pipeline

A real-time Computer Vision project that combines YOLOv8 Person Detection with DeepFace Emotion Recognition to detect people in a video stream and classify their facial emotions.

The system can work with:

Live Webcam Feed
Recorded Video Files
Emotion Recognition using DeepFace
Person Detection & Tracking using YOLOv8
Performance Evaluation using FER2013 Dataset
Project Overview

This project performs two tasks simultaneously:

Person Detection
Uses YOLOv8 to detect people in each frame.
Tracks detected persons across frames.
Emotion Recognition
Extracts the face region from detected persons.
Uses DeepFace's FER model to classify emotions.
Visualization
Draws bounding boxes around detected persons.
Displays detected emotions with confidence scores.
Features
Real-time webcam support
Video file processing
Person tracking
Emotion detection
Confidence score display
Emotion-based color coding
Model evaluation utilities
Confusion matrix generation
FER2013 benchmark testing
Tech Stack
Component	Technology
Object Detection	YOLOv8
Face Emotion Recognition	DeepFace
Computer Vision	OpenCV
Machine Learning	Scikit-Learn
Visualization	Matplotlib
Dataset	FER2013
Project Structure
project/
│
├── cvProject.ipynb
├── confusion_matrix.png
└── README.md
Requirements
Python Version
Python 3.10 – 3.12

DeepFace may have compatibility issues with Python 3.13+.

Required Libraries

Install all dependencies:

pip install ultralytics
pip install deepface
pip install opencv-python
pip install numpy
pip install matplotlib
pip install scikit-learn
pip install kagglehub

Or install everything at once:

pip install ultralytics deepface opencv-python numpy matplotlib scikit-learn kagglehub
Dataset Setup

This project uses the FER2013 dataset for emotion evaluation.

Option 1: Download from Kaggle

Dataset:

FER2013 Dataset

Download manually from:

https://www.kaggle.com/datasets/msambare/fer2013

Extract it into:

project/
└── fer2013/
    ├── train/
    └── test/
Option 2: Download Programmatically

The notebook contains code that automatically downloads FER2013 using KaggleHub:

import kagglehub

path = kagglehub.dataset_download("msambare/fer2013")
print(path)
Model Downloads
YOLOv8

The first run automatically downloads:

yolov8n.pt

Approximate size:

6 MB
DeepFace Emotion Model

On first execution DeepFace downloads pre-trained FER weights.

Approximate size:

~500 MB

Internet connection is required during the first run.

Running the Project
Webcam Mode
python main.py --source webcam

This opens the default webcam and starts real-time emotion-aware person detection.

Video File Mode
python main.py --source video --path videos/sample.mp4

Example:

python main.py --source video --path test_video.mp4
How It Works
Step 1: Frame Capture

Frames are captured from:

Webcam
Video File
Step 2: Person Detection

YOLOv8 detects:

Class 0 = Person

Bounding boxes are generated for each detected person.

Step 3: Face Region Extraction

For every detected person:

Upper 40% of body box

is cropped as the probable face region.

Step 4: Emotion Analysis

DeepFace predicts:

Happy
Sad
Angry
Fear
Surprise
Disgust
Neutral

and returns confidence scores.

Step 5: Annotation

The system draws:

Bounding Box
Emotion Label
Confidence Score
Tracking ID

on the frame.

Emotion Color Mapping
Emotion	Color
Happy	Green
Sad	Blue
Angry	Red
Surprise	Orange
Fear	Purple
Disgust	Olive
Neutral	Gray
Unknown	Gray
Evaluation

The notebook includes evaluation functions for both models.

YOLOv8 Evaluation

Run:

evaluate_yolo_detector()

Metrics reported:

mAP50
mAP50-95
Precision
Recall
Emotion Recognition Evaluation

Run:

evaluate_emotion_recognizer(
    dataset_dir="fer2013/test"
)

Outputs:

Classification Report
Accuracy Metrics
Confusion Matrix
Sample Output
Person #3
Emotion: Happy
Confidence: 96.4%

Displayed directly above the detected person.

Performance Notes
Recommended Hardware

Minimum:

Intel i5 / Ryzen 5
8 GB RAM

Recommended:

NVIDIA GPU
CUDA-enabled PyTorch
Expected FPS
Hardware	FPS
CPU Only	5–15 FPS
Mid-range GPU	20–40 FPS
High-end GPU	40+ FPS
Common Issues
DeepFace Not Installed
ModuleNotFoundError: No module named 'deepface'

Fix:

pip install deepface
Webcam Cannot Open
Error: Cannot open webcam

Possible causes:

Webcam already in use
Permission denied
Wrong camera index
Face Not Detected
Face could not be detected

Possible solutions:

Improve lighting
Move closer to camera
Set:
enforce_detection=False

inside DeepFace analysis.

Slow Performance

Try:

Using GPU acceleration
Reducing frame resolution
Skipping alternate frames
Future Improvements
Custom emotion classification model
Multi-face emotion detection
Emotion analytics dashboard
Emotion trend tracking
Age and gender prediction
Crowd sentiment analysis
Edge deployment on Raspberry Pi / Jetson Nano
Learning Outcomes

Through this project, you will gain experience with:

Computer Vision
Object Detection
Face Analysis
Emotion Recognition
Real-Time Video Processing
Model Evaluation
Deep Learning Applications