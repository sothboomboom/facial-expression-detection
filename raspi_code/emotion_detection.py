#!/usr/bin/env python3
"""
Emotion-Controlled Robot with Raspberry Pi
Detects emotions from camera and controls AUPPBot accordingly

Emotion Behaviors:
- Happy: Move forward
- Sad: Move backward
- Neutral: Stay idle
- Angry: Turn away (left or right randomly)
- Surprised: Spin 180 degrees
"""
import os, time, cv2
import numpy as np
from threading import Thread, Lock
from flask import Flask, Response, jsonify, make_response
import onnxruntime as ort
import random

# Import the robot controller
from auppbot import AUPPBot

# -------- config --------
MODEL_PATH = "fer_model.onnx"
CAM_INDEX  = 0
IMG_SIZE   = 224
CONFIDENCE_THRESHOLD = 0.5  # Higher threshold to avoid false triggers

# Robot serial port (adjust to your setup)
ROBOT_PORT = "/dev/ttyUSB0"  # Change if needed (try /dev/ttyUSB0, /dev/ttyUSB1, etc.)

# Performance settings
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
SKIP_FRAMES = 2
JPEG_QUALITY = 75
DETECTION_SCALE = 1.3
FLIP_CAMERA = True

# Robot behavior settings
FORWARD_SPEED = 15        # Speed for happy (forward)
BACKWARD_SPEED = 15       # Speed for sad (backward)
TURN_SPEED = 20           # Speed for angry (turning)
SPIN_SPEED = 20           # Speed for surprised (spinning)
SPIN_TIME = 2.0           # Time to spin 180 degrees (adjust based on your robot)

# Emotion debouncing (prevent rapid changes)
EMOTION_HOLD_TIME = 2.0   # Hold emotion for 2 seconds before changing behavior
EMOTION_COOLDOWN = 1.0    # Wait 1 second after action before detecting new emotion

# Emotion classes
EMOTIONS = ['angry', 'happy', 'neutral', 'sad', 'surprised']

# ImageNet normalization
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Colors for each emotion (BGR format)
EMOTION_COLORS = {
    'angry':     (0, 0, 255),      # Red
    'happy':     (0, 255, 0),      # Green
    'neutral':   (255, 255, 0),    # Cyan
    'sad':       (255, 0, 0),      # Blue
    'surprised': (0, 165, 255),    # Orange
}

# -------- initialize robot --------
print("Connecting to robot...")
try:
    robot = AUPPBot(port=ROBOT_PORT, baud=115200, auto_safe=True)
    print(f"✓ Robot connected on {ROBOT_PORT}")
    ROBOT_ENABLED = True
except Exception as e:
    print(f"⚠ Robot connection failed: {e}")
    print("⚠ Running in simulation mode (no robot control)")
    robot = None
    ROBOT_ENABLED = False

# -------- load model --------
print("Loading emotion recognition model...")
ort_session = ort.InferenceSession(MODEL_PATH)
input_name = ort_session.get_inputs()[0].name
print(f"✓ Model loaded: {MODEL_PATH}")

# -------- face detection --------
try:
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    USE_FACE_DETECTION = True
    print("✓ Face detection enabled")
except:
    USE_FACE_DETECTION = False
    print("⚠ Face detection disabled")

# -------- emotion prediction --------
def preprocess_face(face_img):
    """Preprocess face image for model input"""
    img = cv2.resize(face_img, (IMG_SIZE, IMG_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    img = (img - MEAN) / STD
    img = np.transpose(img, (2, 0, 1))
    img = np.expand_dims(img, axis=0)
    return img

def predict_emotion(face_img):
    """Predict emotion from face image"""
    input_data = preprocess_face(face_img)
    outputs = ort_session.run(None, {input_name: input_data})
    logits = outputs[0][0]
    exp_logits = np.exp(logits - np.max(logits))
    probabilities = exp_logits / np.sum(exp_logits)
    predicted_idx = np.argmax(probabilities)
    emotion = EMOTIONS[predicted_idx]
    confidence = probabilities[predicted_idx]
    return emotion, confidence, probabilities

# -------- robot controller --------
class EmotionRobotController:
    def __init__(self, robot):
        self.robot = robot
        self.current_emotion = "neutral"
        self.last_emotion_time = time.time()
        self.last_action_time = 0
        self.is_acting = False
        self.lock = Lock()
        
        # Start control thread
        self.running = True
        self.control_thread = Thread(target=self._control_loop, daemon=True)
        self.control_thread.start()
    
    def update_emotion(self, emotion, confidence):
        """Update detected emotion if confidence is high enough"""
        with self.lock:
            current_time = time.time()
            
            # Check if we're in cooldown period
            if current_time - self.last_action_time < EMOTION_COOLDOWN:
                return
            
            # Check if emotion has been stable for enough time
            if emotion != self.current_emotion:
                self.last_emotion_time = current_time
                self.current_emotion = emotion
            elif confidence >= CONFIDENCE_THRESHOLD:
                time_held = current_time - self.last_emotion_time
                if time_held >= EMOTION_HOLD_TIME and not self.is_acting:
                    self.is_acting = True
                    self._trigger_action(emotion)
    
    def _trigger_action(self, emotion):
        """Trigger robot action based on emotion"""
        if not ROBOT_ENABLED or self.robot is None:
            print(f"[SIMULATION] Would perform action for: {emotion}")
            self.is_acting = False
            return
        
        print(f"🤖 Detected {emotion.upper()} - Performing action...")
        
        # Run action in separate thread to avoid blocking
        action_thread = Thread(target=self._execute_action, args=(emotion,), daemon=True)
        action_thread.start()
    
    def _execute_action(self, emotion):
        """Execute the robot action (runs in separate thread)"""
        try:
            if emotion == "happy":
                self._move_forward()
            elif emotion == "sad":
                self._move_backward()
            elif emotion == "neutral":
                self._stay_idle()
            elif emotion == "angry":
                self._turn_away()
            elif emotion == "surprised":
                self._spin_around()
        except Exception as e:
            print(f"Error performing action: {e}")
        finally:
            self.is_acting = False
            self.last_action_time = time.time()
    
    def _move_forward(self):
        """Happy: Move forward"""
        print("  → Moving forward (Happy!)")
        self.robot.motor1.forward(FORWARD_SPEED)
        self.robot.motor2.forward(FORWARD_SPEED)
        self.robot.motor3.forward(FORWARD_SPEED)
        self.robot.motor4.forward(FORWARD_SPEED)
        time.sleep(1.5)  # Move for 1.5 seconds
        self.robot.stop_all()
    
    def _move_backward(self):
        """Sad: Move backward"""
        print("  → Moving backward (Sad...)")
        self.robot.motor1.backward(BACKWARD_SPEED)
        self.robot.motor2.backward(BACKWARD_SPEED)
        self.robot.motor3.backward(BACKWARD_SPEED)
        self.robot.motor4.backward(BACKWARD_SPEED)
        time.sleep(1.5)  # Move for 1.5 seconds
        self.robot.stop_all()
    
    def _stay_idle(self):
        """Neutral: Stay idle"""
        print("  → Staying idle (Neutral)")
        self.robot.stop_all()
        time.sleep(0.5)
    
    def _turn_away(self):
        """Angry: Turn away (randomly left or right)"""
        direction = random.choice(["left", "right"])
        print(f"  → Turning {direction} (Angry!)")
        print(f"     Speed: {TURN_SPEED}")
        
        if direction == "left":
            # Turn left: left wheels (1&2) backward, right wheels (3&4) forward
            print("     Motors: 1&2 backward (left), 3&4 forward (right)")
            self.robot.motor1.backward(TURN_SPEED)
            self.robot.motor2.backward(TURN_SPEED)
            self.robot.motor3.forward(TURN_SPEED)
            self.robot.motor4.forward(TURN_SPEED)
        else:
            # Turn right: left wheels (1&2) forward, right wheels (3&4) backward
            print("     Motors: 1&2 forward (left), 3&4 backward (right)")
            self.robot.motor1.forward(TURN_SPEED)
            self.robot.motor2.forward(TURN_SPEED)
            self.robot.motor3.backward(TURN_SPEED)
            self.robot.motor4.backward(TURN_SPEED)
        
        time.sleep(1.0)  # Turn for 1 second
        print("     Stopping motors...")
        self.robot.stop_all()
        print("     Turn complete!")
    
    def _spin_around(self):
        """Surprised: Spin 180 degrees"""
        print("  → Spinning 180° (Surprised!)")
        print(f"     Speed: {SPIN_SPEED}, Time: {SPIN_TIME}s")
        
        # Spin in place: left wheels (1&2) forward, right wheels (3&4) backward
        print("     Motors: 1&2 forward (left), 3&4 backward (right)")
        self.robot.motor1.forward(SPIN_SPEED)
        self.robot.motor2.forward(SPIN_SPEED)
        self.robot.motor3.backward(SPIN_SPEED)
        self.robot.motor4.backward(SPIN_SPEED)
        
        time.sleep(SPIN_TIME)  # Spin for configured time
        print("     Stopping motors...")
        self.robot.stop_all()
        print("     Spin complete!")
    
    def _control_loop(self):
        """Background control loop"""
        while self.running:
            time.sleep(0.1)
    
    def stop(self):
        """Stop the controller"""
        self.running = False
        if ROBOT_ENABLED and self.robot:
            self.robot.stop_all()

# Initialize robot controller
emotion_controller = EmotionRobotController(robot)

# -------- camera thread --------
class Camera:
    def __init__(self, index=0, width=640, height=480):
        self.cap = cv2.VideoCapture(index)
        if width:  self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  width)
        if height: self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.ok, self.frame = self.cap.read()
        self.lock = Lock()
        self.running = True
        self.t = Thread(target=self.update, daemon=True)
        self.t.start()

    def update(self):
        while self.running:
            ok, f = self.cap.read()
            if ok:
                with self.lock:
                    self.ok, self.frame = ok, f
            else:
                time.sleep(0.01)

    def read(self):
        with self.lock:
            return self.ok, None if self.frame is None else self.frame.copy()

    def release(self):
        self.running = False
        time.sleep(0.05)
        self.cap.release()

cam = Camera(CAM_INDEX, width=CAMERA_WIDTH, height=CAMERA_HEIGHT)

# -------- flask --------
app = Flask(__name__)

INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>🤖 Emotion-Controlled Robot</title>
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <style>
    :root { color-scheme: light dark; }
    body { margin:0; min-height:100vh; display:grid; place-items:center;
           background:#0b0c10; color:#eaf0f6; font-family:system-ui,Segoe UI,Roboto,sans-serif; }
    .card { width:min(96vw,900px); background:#111417; border-radius:16px; padding:14px;
            border:1px solid rgba(255,255,255,0.08); box-shadow:0 10px 40px rgba(0,0,0,.35); }
    h1 { margin:6px 0 10px; font-size:1.05rem; display:flex; align-items:center; gap:8px; }
    .emoji { font-size:1.4rem; }
    .row { display:flex; gap:10px; justify-content:space-between; align-items:center; }
    .btn { border:1px solid rgba(255,255,255,.12); background:#1b2229; color:#eaf0f6;
           padding:6px 12px; border-radius:10px; cursor:pointer; font-weight:600; }
    .btn:hover { background:#222b33; }
    .frame { width:100%; aspect-ratio:16/9; background:#0d1117; border-radius:12px; overflow:hidden;
             border:1px solid rgba(255,255,255,0.08); display:grid; place-items:center; }
    img { width:100%; height:100%; object-fit:contain; }
    small { opacity:.65; }
    .stats { display:grid; grid-template-columns:repeat(auto-fit,minmax(100px,1fr)); 
             gap:8px; margin-top:10px; }
    .stat { background:#1b2229; padding:8px; border-radius:8px; text-align:center;
            border:1px solid rgba(255,255,255,0.08); }
    .stat-label { font-size:0.7rem; opacity:0.6; }
    .stat-value { font-size:1.1rem; font-weight:700; margin-top:2px; }
    .happy { color:#4ade80; }
    .sad { color:#60a5fa; }
    .angry { color:#f87171; }
    .surprised { color:#fb923c; }
    .neutral { color:#a3a3a3; }
    .behaviors { background:#1b2229; padding:12px; border-radius:10px; margin-top:10px;
                 border:1px solid rgba(255,255,255,0.08); }
    .behaviors h3 { margin:0 0 8px 0; font-size:0.9rem; opacity:0.8; }
    .behavior-list { display:flex; flex-direction:column; gap:6px; }
    .behavior-item { display:flex; align-items:center; gap:8px; font-size:0.85rem; }
    .behavior-emoji { font-size:1.2rem; }
  </style>
</head>
<body>
  <div class="card">
    <div class="row">
      <h1><span class="emoji">🤖</span> Emotion-Controlled Robot</h1>
      <button class="btn" onclick="reloadStream()">Reload</button>
    </div>
    <div class="frame">
      <img id="stream" src="/stream" alt="Stream">
    </div>
    <div class="stats" id="stats">
      <div class="stat">
        <div class="stat-label">Status</div>
        <div class="stat-value" id="health">...</div>
      </div>
      <div class="stat">
        <div class="stat-label">Robot</div>
        <div class="stat-value" id="robot">""" + ("✓ ON" if ROBOT_ENABLED else "✗ OFF") + """</div>
      </div>
      <div class="stat">
        <div class="stat-label">Current</div>
        <div class="stat-value" id="emotion">-</div>
      </div>
    </div>
    <div class="behaviors">
      <h3>🎭 Robot Behaviors</h3>
      <div class="behavior-list">
        <div class="behavior-item"><span class="behavior-emoji">😊</span> <strong>Happy:</strong> Move forward</div>
        <div class="behavior-item"><span class="behavior-emoji">😢</span> <strong>Sad:</strong> Move backward</div>
        <div class="behavior-item"><span class="behavior-emoji">😐</span> <strong>Neutral:</strong> Stay idle</div>
        <div class="behavior-item"><span class="behavior-emoji">😠</span> <strong>Angry:</strong> Turn away</div>
        <div class="behavior-item"><span class="behavior-emoji">😲</span> <strong>Surprised:</strong> Spin 180°</div>
      </div>
    </div>
    <div class="row" style="margin-top:8px;">
      <small>Hold emotion for """ + str(EMOTION_HOLD_TIME) + """s to trigger action</small>
      <small>URL: <code id="url"></code></small>
    </div>
  </div>
<script>
  async function checkHealth() {
    try {
      const r = await fetch('/health', {cache:'no-store'});
      const j = await r.json();
      document.getElementById('health').textContent = j.camera_ok ? '✓ OK' : '✗ Error';
      if (j.current_emotion) {
        document.getElementById('emotion').textContent = j.current_emotion.toUpperCase();
        document.getElementById('emotion').className = 'stat-value ' + j.current_emotion;
      }
    } catch (e) {
      document.getElementById('health').textContent = '✗ Offline';
    }
  }
  
  function reloadStream() {
    document.getElementById('stream').src = '/stream?ts=' + Date.now();
  }
  
  document.getElementById('url').textContent = location.href;
  checkHealth(); 
  setInterval(checkHealth, 500);
</script>
</body></html>
"""

@app.route("/")
def index():
    return make_response(INDEX_HTML, 200)

@app.route("/health")
def health():
    ok, _ = cam.read()
    return jsonify({
        "camera_ok": bool(ok),
        "robot_enabled": ROBOT_ENABLED,
        "current_emotion": emotion_controller.current_emotion
    })

def gen_mjpeg():
    """Generate MJPEG stream with emotion detection and robot control"""
    frame_count = 0
    last_emotion = None
    last_confidence = 0
    last_faces = []
    
    while True:
        ok, frame = cam.read()
        if not ok or frame is None:
            time.sleep(0.02)
            continue
        
        if FLIP_CAMERA:
            frame = cv2.flip(frame, -1)
        
        annotated = frame.copy()
        frame_count += 1
        
        # Only run inference every SKIP_FRAMES frames
        if frame_count % SKIP_FRAMES == 0:
            if USE_FACE_DETECTION:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, DETECTION_SCALE, 4, minSize=(50, 50))
                last_faces = faces
                
                if len(faces) > 0:
                    # Process largest face only
                    faces = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)[:1]
                    
                    for (x, y, w, h) in faces:
                        face_img = frame[y:y+h, x:x+w]
                        emotion, confidence, probs = predict_emotion(face_img)
                        
                        last_emotion = emotion
                        last_confidence = confidence
                        
                        # Update robot controller
                        emotion_controller.update_emotion(emotion, confidence)
                        
                        if confidence >= CONFIDENCE_THRESHOLD:
                            color = EMOTION_COLORS.get(emotion, (255, 255, 255))
                            cv2.rectangle(annotated, (x, y), (x+w, y+h), color, 2)
                            
                            label = f"{emotion.upper()} {confidence:.0%}"
                            (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                            cv2.rectangle(annotated, (x, y-text_h-10), (x+text_w+10, y), color, -1)
                            cv2.putText(annotated, label, (x+5, y-5), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            else:
                emotion, confidence, probs = predict_emotion(frame)
                last_emotion = emotion
                last_confidence = confidence
                emotion_controller.update_emotion(emotion, confidence)
                
                label = f"Emotion: {emotion.upper()} ({confidence:.0%})"
                color = EMOTION_COLORS.get(emotion, (255, 255, 255))
                cv2.putText(annotated, label, (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
        else:
            # Use cached results
            if USE_FACE_DETECTION and last_faces is not None and len(last_faces) > 0:
                for (x, y, w, h) in last_faces[:1]:  # Only show first face
                    if last_emotion and last_confidence >= CONFIDENCE_THRESHOLD:
                        color = EMOTION_COLORS.get(last_emotion, (255, 255, 255))
                        cv2.rectangle(annotated, (x, y), (x+w, y+h), color, 2)
                        label = f"{last_emotion.upper()} {last_confidence:.0%}"
                        (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                        cv2.rectangle(annotated, (x, y-text_h-10), (x+text_w+10, y), color, -1)
                        cv2.putText(annotated, label, (x+5, y-5), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Show robot status
        status_text = "Robot: " + ("ACTIVE" if ROBOT_ENABLED else "DISABLED")
        cv2.putText(annotated, status_text, (10, annotated.shape[0]-10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if ROBOT_ENABLED else (128, 128, 128), 2)
        
        # Encode to JPEG
        ok, jpg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if not ok:
            continue
        
        b = jpg.tobytes()
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n"
               b"Cache-Control: no-cache\r\n"
               b"Content-Length: " + str(len(b)).encode() + b"\r\n\r\n" + b + b"\r\n")

@app.route("/stream")
def stream():
    return Response(gen_mjpeg(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/api/emotion")
def api_emotion():
    """API endpoint to get current emotion"""
    return jsonify({
        "emotion": emotion_controller.current_emotion,
        "robot_enabled": ROBOT_ENABLED
    })

if __name__ == "__main__":
    print("\n" + "="*60)
    print("🤖 Emotion-Controlled Robot System")
    print("="*60)
    print(f"Model: {MODEL_PATH}")
    print(f"Camera: {CAM_INDEX}")
    print(f"Robot: {'ENABLED' if ROBOT_ENABLED else 'DISABLED (simulation mode)'}")
    print(f"Port: {ROBOT_PORT if ROBOT_ENABLED else 'N/A'}")
    print(f"\n🌐 Web interface: http://raspberrypi.local:5000")
    print(f"📡 API endpoint: http://raspberrypi.local:5000/api/emotion")
    print("\nRobot Behaviors:")
    print("  😊 Happy     → Move forward")
    print("  😢 Sad       → Move backward")
    print("  😐 Neutral   → Stay idle")
    print("  😠 Angry     → Turn away")
    print("  😲 Surprised → Spin 180°")
    print(f"\nEmotion must be held for {EMOTION_HOLD_TIME}s to trigger action")
    print("="*60 + "\n")
    
    try:
        app.run(host="0.0.0.0", port=5000, threaded=True)
    finally:
        emotion_controller.stop()
        cam.release()
        if ROBOT_ENABLED and robot:
            robot.close()