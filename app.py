import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress all logs except fatal errors

import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from flask import Flask, render_template, Response, jsonify, send_file
import threading
import time
from collections import deque
import io


app = Flask(__name__)

# Model and Classifier paths
MODEL_PATH = os.path.join("models", "emotion_model_candidate.h5")
CASCADE_PATH = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'

# Emotion lists matching the FER2013 output format of the ravi86 model
EMOTIONS_LIST = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

# Custom Mood Suggestions Database
SUGGESTIONS = {
    "Happy": {
        "phrase": "Your smile is contagious! Keep shining and spreading those positive vibes today!",
        "song": "Happy",
        "artist": "Pharrell Williams",
        "spotify_id": "60nZcImufyMA1w2lHGzJv3",
        "spotify_url": "https://open.spotify.com/track/60nZcImufyMA1w2lHGzJv3",
        "youtube_url": "https://www.youtube.com/watch?v=ZbZSe6N_BXs",
        "tip": "Share this amazing energy! Give someone a compliment, or do something creative while you feel inspired.",
        "color": "#FBBF24"  # Amber/Yellow
    },
    "Sad": {
        "phrase": "It's completely okay to have down days. Remember, after every storm comes a rainbow. Here's a cheerful song to lift your spirits!",
        "song": "Walking on Sunshine",
        "artist": "Katrina and the Waves",
        "spotify_id": "05wIrhr59oAX55O74rOvjS",
        "spotify_url": "https://open.spotify.com/track/05wIrhr59oAX55O74rOvjS",
        "youtube_url": "https://www.youtube.com/watch?v=iPUmE-tRJ5U",
        "tip": "Drink a warm cup of tea/water, stand up to stretch, and let this upbeat tune lift your mood.",
        "color": "#60A5FA"  # Blue
    },
    "Angry": {
        "phrase": "Take a deep breath in... and let it go. Don't let temporary emotions drive permanent decisions. Let's find your center.",
        "song": "Weightless",
        "artist": "Marconi Union",
        "spotify_id": "6kkwzB6h7szkLMR7kW24jQ",
        "spotify_url": "https://open.spotify.com/track/6kkwzB6h7szkLMR7kW24jQ",
        "youtube_url": "https://www.youtube.com/watch?v=UfcAVejslrU",
        "tip": "Follow the guided breathing tool on your dashboard. Breathe in for 4s, hold for 4s, exhale for 4s.",
        "color": "#EF4444"  # Red
    },
    "Fear": {
        "phrase": "You are safe, and you are stronger than you think. Ground yourself in this present moment. You've got this!",
        "song": "Count on Me",
        "artist": "Bruno Mars",
        "spotify_id": "0Siy25vS6HjUjR3446ta1E",
        "spotify_url": "https://open.spotify.com/track/0Siy25vS6HjUjR3446ta1E",
        "youtube_url": "https://www.youtube.com/watch?v=6k8cpUkKK4c",
        "tip": "Try the 3-3-3 rule: Look around and name 3 things you see, 3 things you hear, and move 3 parts of your body.",
        "color": "#A78BFA"  # Purple
    },
    "Disgust": {
        "phrase": "Whatever just happened, let's shake it off! Time for a clean slate and a fresh, fun track to reset your day.",
        "song": "Uptown Funk",
        "artist": "Mark Ronson ft. Bruno Mars",
        "spotify_id": "32OaW373wJoi575Hu75m65",
        "spotify_url": "https://open.spotify.com/track/32OaW373wJoi575Hu75m65",
        "youtube_url": "https://www.youtube.com/watch?v=OPf0YbXqDm0",
        "tip": "Take a quick break away from your screen, stretch your shoulders, and clear your mind.",
        "color": "#10B981"  # Emerald Green
    },
    "Surprise": {
        "phrase": "Wow! That was unexpected! Life is full of surprises—embrace the spark and ride this wave of excitement!",
        "song": "I Feel It Coming",
        "artist": "The Weeknd",
        "spotify_id": "3dhjNA0jGA8vHBQ1V9d6zV",
        "spotify_url": "https://open.spotify.com/track/3dhjNA0jGA8vHBQ1V9d6zV",
        "youtube_url": "https://www.youtube.com/watch?v=qFLhGq0060w",
        "tip": "Capture this snapshot! It's a keeper. Channel this high-energy state into something you enjoy.",
        "color": "#22D3EE"  # Cyan
    },
    "Neutral": {
        "phrase": "Peaceful, balanced, and steady. A perfect canvas to focus on your goals or enjoy a calm, productive moment.",
        "song": "Sunflower",
        "artist": "Post Malone & Swae Lee",
        "spotify_id": "3K4aL2j5Z6Z6g3VwR3t1L0",
        "spotify_url": "https://open.spotify.com/track/3K4aL2j5Z6Z6g3VwR3t1L0",
        "youtube_url": "https://www.youtube.com/watch?v=ApXoWvfEYVU",
        "tip": "Write down a single target task for the next 30 minutes. You have the perfect focus to get it done now!",
        "color": "#9CA3AF"  # Gray
    }
}

# Global State Variables for Camera Stream & Inference
class CameraStream:
    def __init__(self):
        self.video = None
        self.running = False
        self.model = None
        self.face_cascade = None
        self.latest_frame = None
        self.latest_raw_frame = None
        
        # Threat-safe state outputs
        self.current_emotion = "Neutral"
        self.current_confidence = 100.0
        
        # Buffer for temporal smoothing
        self.emotion_history = deque(maxlen=15)
        self.lock = threading.Lock()

    def try_open_camera(self):
        # List of camera indices and backends to try
        # DSHOW is highly recommended on Windows for webcams to prevent MSMF grab frame errors
        backends = [cv2.CAP_DSHOW, cv2.CAP_ANY]
        
        for idx in range(4):
            for backend in backends:
                print(f"Trying camera index {idx} with backend {backend}...")
                cap = cv2.VideoCapture(idx, backend)
                if cap.isOpened():
                    # Warm up camera and verify if we can read a valid frame
                    # Sometimes the first frame is empty, so we test read up to 3 times
                    success = False
                    for _ in range(3):
                        ret, frame = cap.read()
                        if ret and frame is not None:
                            success = True
                            break
                        time.sleep(0.1)
                    
                    if success:
                        print(f"Webcam successfully opened at index {idx} using backend {backend}")
                        return cap
                    
                    cap.release()
        return None

    def start(self):
        # Load Model
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Model file not found at {MODEL_PATH}. Please run download_model.py first.")
        
        print("Loading TensorFlow Keras model...")
        self.model = load_model(MODEL_PATH)
        print("Model loaded successfully.")
        
        # Load Haar Cascade face classifier
        self.face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
        if self.face_cascade.empty():
            raise FileNotFoundError("Haar Cascade XML not loaded successfully.")

        # Initialize Webcam
        print("Initializing webcam...")
        self.video = self.try_open_camera()
        if self.video is None:
            raise RuntimeError("Could not open any webcam or read frames. Please ensure a camera is connected and not in use by another app.")

        self.running = True
        self.thread = threading.Thread(target=self.update, args=())
        self.thread.daemon = True
        self.thread.start()
        print("Webcam frame acquisition thread started.")

    def stop(self):
        self.running = False
        if self.video:
            self.video.release()
            self.video = None
        print("Webcam thread stopped.")

    def update(self):
        while self.running:
            success, frame = self.video.read()
            if not success or frame is None:
                time.sleep(0.01)
                continue

            # Mirror frame for intuitive webcam view
            frame = cv2.flip(frame, 1)
            
            # Save raw frame for snapshot
            with self.lock:
                self.latest_raw_frame = frame.copy()

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(
                gray, 
                scaleFactor=1.3, 
                minNeighbors=5, 
                minSize=(60, 60),
                flags=cv2.CASCADE_SCALE_IMAGE
            )

            detected_emotion = None
            detected_confidence = 0.0

            # Process only the largest face if multiple faces are present to keep it simple and clean
            if len(faces) > 0:
                # Sort by area (width * height) and get the largest
                faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
                (x, y, w, h) = faces[0]

                # Extract Region of Interest (ROI) from color frame
                roi_color = frame[y:y+h, x:x+w]
                
                try:
                    # Convert to grayscale (since this 7-class model expects grayscale 48x48x1 input)
                    roi_gray = cv2.cvtColor(roi_color, cv2.COLOR_BGR2GRAY)
                    roi_gray = cv2.resize(roi_gray, (48, 48), interpolation=cv2.INTER_AREA)
                    
                    # Normalize pixels to [0.0, 1.0] and expand shape to (1, 48, 48, 1)
                    roi_gray = roi_gray.astype("float32") / 255.0
                    roi_input = np.expand_dims(np.expand_dims(roi_gray, axis=-1), axis=0)

                    # Perform inference
                    predictions = self.model.predict(roi_input, verbose=0)[0]
                    
                    # Print prediction probabilities to console logs for real-time debugging
                    pred_dict = {EMOTIONS_LIST[i]: f"{p*100:.1f}%" for i, p in enumerate(predictions)}
                    print(f"Predictions: {pred_dict}")

                    max_index = int(np.argmax(predictions))
                    detected_emotion = EMOTIONS_LIST[max_index]
                    detected_confidence = float(predictions[max_index] * 100)
                except Exception as e:
                    print(f"Error during Keras inference: {e}")

                # Temporal smoothing logic
                if detected_emotion:
                    self.emotion_history.append((detected_emotion, detected_confidence))
                
                # Determine current smoothed emotion state
                if len(self.emotion_history) > 0:
                    # Count frequency of each emotion in history
                    counts = {}
                    conf_sums = {}
                    for emo, conf in self.emotion_history:
                        counts[emo] = counts.get(emo, 0) + 1
                        conf_sums[emo] = conf_sums.get(emo, 0) + conf
                    
                    # Sort emotions by count, break ties with total confidence
                    smoothed_emo = max(counts.keys(), key=lambda e: (counts[e], conf_sums[e]))
                    # Compute average confidence for the dominant smoothed emotion
                    smoothed_conf = conf_sums[smoothed_emo] / counts[smoothed_emo]
                    
                    with self.lock:
                        self.current_emotion = smoothed_emo
                        self.current_confidence = smoothed_conf
                
                # Draw bounding box and overlays (always green)
                bgr_color = (0, 255, 0)

                # Draw main rectangle
                cv2.rectangle(frame, (x, y), (x+w, y+h), bgr_color, 2)
                
                # Draw stylized corners
                corner_len = 15
                # Top Left
                cv2.line(frame, (x, y), (x + corner_len, y), bgr_color, 4)
                cv2.line(frame, (x, y), (x, y + corner_len), bgr_color, 4)
                # Top Right
                cv2.line(frame, (x+w, y), (x+w - corner_len, y), bgr_color, 4)
                cv2.line(frame, (x+w, y), (x+w, y + corner_len), bgr_color, 4)
                # Bottom Left
                cv2.line(frame, (x, y+h), (x + corner_len, y+h), bgr_color, 4)
                cv2.line(frame, (x, y+h), (x, y+h - corner_len), bgr_color, 4)
                # Bottom Right
                cv2.line(frame, (x+w, y+h), (x+w - corner_len, y+h), bgr_color, 4)
                cv2.line(frame, (x+w, y+h), (x+w, y+h - corner_len), bgr_color, 4)

                # Draw Text Label
                label_text = f"{self.current_emotion} ({self.current_confidence:.0f}%)"
                cv2.putText(frame, label_text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.75, bgr_color, 2, cv2.LINE_AA)
            else:
                # No face detected: clear history slowly or just default to Neutral
                if len(self.emotion_history) > 0:
                    self.emotion_history.popleft() # slowly drain buffer

            # Cache processed frame
            with self.lock:
                self.latest_frame = frame.copy()

            # Cap frame rate to ~25-30 FPS to save CPU
            time.sleep(0.04)

    def get_latest_frame_jpeg(self):
        with self.lock:
            if self.latest_frame is None:
                return None
            success, jpeg = cv2.imencode('.jpg', self.latest_frame)
            if success:
                return jpeg.tobytes()
            return None

    def get_latest_raw_frame_jpeg(self):
        with self.lock:
            if self.latest_raw_frame is None:
                return None
            success, jpeg = cv2.imencode('.jpg', self.latest_raw_frame)
            if success:
                return jpeg.tobytes()
            return None

    def get_state(self):
        with self.lock:
            return self.current_emotion, self.current_confidence

# Instantiate Camera Stream Manager
stream_manager = CameraStream()

@app.route('/')
def index():
    return render_template('index.html')

def gen_frame_feed():
    while True:
        frame_bytes = stream_manager.get_latest_frame_jpeg()
        if frame_bytes is None:
            # Serve a placeholder gray frame if webcam is loading
            placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(placeholder, "Connecting to camera...", (150, 240), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            success, jpeg = cv2.imencode('.jpg', placeholder)
            frame_bytes = jpeg.tobytes()
            
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n\r\n')
        # Stream at roughly 25 FPS
        time.sleep(0.04)

@app.route('/video_feed')
def video_feed():
    return Response(gen_frame_feed(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/state')
def api_state():
    emotion, confidence = stream_manager.get_state()
    
    # Get suggestion mapping
    details = SUGGESTIONS.get(emotion, SUGGESTIONS["Neutral"])
    
    return jsonify({
        "emotion": emotion,
        "confidence": round(confidence, 1),
        "phrase": details["phrase"],
        "song": details["song"],
        "artist": details["artist"],
        "spotify_id": details["spotify_id"],
        "spotify_url": details["spotify_url"],
        "youtube_url": details["youtube_url"],
        "tip": details["tip"],
        "color": details["color"]
    })

@app.route('/api/snapshot')
def api_snapshot():
    # Capture snapshot of raw video frame
    raw_frame_bytes = stream_manager.get_latest_frame_jpeg()
    if raw_frame_bytes is None:
        return jsonify({"error": "Camera stream not available"}), 503
        
    return send_file(
        io.BytesIO(raw_frame_bytes),
        mimetype='image/jpeg',
        as_attachment=True,
        download_name=f'moodlens_snapshot_{int(time.time())}.jpg'
    )

if __name__ == '__main__':
    # Initialize background camera acquisition thread
    try:
        stream_manager.start()
        # Run Flask server
        app.run(host='127.0.0.1', port=5000, debug=False, threaded=True)
    except Exception as ex:
        print(f"Failed to start MoodLens: {ex}")
    finally:
        stream_manager.stop()
