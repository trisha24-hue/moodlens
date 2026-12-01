# MoodLens: Real-Time Facial Emotion Detection with Mood-Based Suggestions

MoodLens is a real-time facial emotion recognition dashboard built using **Python**, **TensorFlow/Keras**, **OpenCV**, and **NumPy**. It uses a convolutional neural network (CNN) trained on the FER2013 dataset to identify 7 core human emotions (Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral) from a live webcam feed and dynamically responds with customized suggestions, phrases, and curated music.

## Features

1. **Real-Time Webcam Analysis**: Captures live video stream, detects faces using OpenCV's Haar Cascade classifier, and runs predictions at ~25 FPS.
2. **7-Class Emotion Model**: Performs neural network classification across 7 emotions.
3. **Temporal Smoothing Filter**: Applies a rolling window buffer to prevent erratic switching and ensure stable emotion transitions.
4. **Curated Music Player**: Features a built-in Spotify Embed Player that automatically switches tracks depending on the user's current mood.
5. **Interactive Guided Breathing Guide**: Prompts a breathing circle animation to guide users through stress relief exercises during high-stress states (Angry or Fear).
6. **Voice Synthesis (Text-to-Speech)**: Optional feature that uses the Web Speech API to read mood phrases aloud.
7. **Snapshot Capture**: Downloads the analyzed video frame overlaid with face tracking boxes and emotion confidence levels.
8. **Session Statistics Chart**: Integrates Chart.js to monitor and graph emotion distribution metrics during the webcam session.
9. **Sleek Glassmorphic Dashboard**: A fully responsive dark space-themed GUI with dynamic neon glows representing each emotion.

---

## Installation & Setup

### Prerequisites

Ensure you have **Python 3.8+** installed on your system.

### 1. Install Dependencies
Open your terminal in the project directory and run:
```bash
pip install -r requirements.txt
```

### 2. Download the Pre-trained Model Weights
Run the download script to retrieve the pre-trained FER2013 Keras model:
```bash
python download_model.py
```
This downloads a verified, pre-trained Convolutional Neural Network model (~20MB) from Hugging Face and saves it into the `models/` directory.

### Optional: Fine-tune the Model with FER2013

The backend and model training are Python. The dashboard uses JavaScript (not Java) for browser-side features; browsers require JavaScript for page updates and controls.

To fine-tune the existing 48x48 grayscale model, download FER2013 as a CSV with the `emotion`, `pixels`, and `Usage` columns. Put it at `data/fer2013.csv`, or pass its path to the training script:

```bash
python train_model.py
# Or: python train_model.py --data path/to/fer2013.csv --epochs 10
```

The script trains on `Training`, selects the best checkpoint using `PublicTest`, and reports a before/after score on the separate `PrivateTest` split. It saves the result as `models/emotion_model_candidate.h5` and does not replace the active model automatically. Only use the candidate if its held-out score improves and its webcam results are better for your use case.

Training cannot guarantee better real-world webcam predictions: lighting, camera angle, face detection, and the FER2013-to-webcam domain gap also matter. The webcam uses the existing model until you explicitly replace `models/emotion_model.h5` with a validated candidate.

### 3. Run the Application
Start the Flask backend and emotion recognition loop:
```bash
python app.py
```

### 4. Open the Dashboard
Once the server is running, open your web browser and navigate to:
```
http://127.0.0.1:5000/
```
Make sure to grant camera permissions to the browser if prompted.

---

## Technical Details

- **Face Detection**: Localized using `haarcascade_frontalface_default.xml` through OpenCV.
- **Preprocessing (NumPy)**: Crop region of interest -> Convert to grayscale -> Resize to `(48, 48)` -> Normalize pixels to `[0.0, 1.0]` -> Expand dimension batch shape `(1, 48, 48, 1)`.
- **Inference**: Executed on Keras Sequential Model.
- **Multithreading**: Flask serves HTTP clients while camera frame acquisition and ML inference run continuously on a dedicated background Python thread for maximum performance.
