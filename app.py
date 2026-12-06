"""
NavEye - Standalone AI Assistive Navigation System
Core Features:
  - YOLOv4-Tiny Multi-Object Detection & Tracking
  - Hybrid Depth Engine (Ultrasonic Center + Optical Pinhole Peripherals)
  - 3-Zone Spatial Partitioning (Left, Center, Right)
  - Smart Danger Classification & TTC Estimation
  - Directional Guidance & Clear Path Finding
  - Stair & Ground Drop-Off Hazard Edge Detection
  - Natural Language AI Scene Describer
  - Offline Vosk STT Voice Commands
  - Dual Voice Engine & Pi Hardware Telemetry
"""

from flask import Flask, Response, jsonify, render_template, request
import cv2
import numpy as np
import threading
import time
import subprocess
import shutil
import queue
import signal
import sys
import os
import math
import json
from collections import deque

from vosk import Model as VoskModel, KaldiRecognizer
import sounddevice as sd

try:
    import lgpio
except ImportError:
    print("[ERROR] lgpio is required. Install with: sudo apt install python3-lgpio")
    sys.exit(1)


# ============================================================
# CONFIGURATION & CONSTANTS
# ============================================================

MODEL_CONFIG = "models/yolov4-tiny.cfg"
MODEL_WEIGHTS = "models/yolov4-tiny.weights"
CLASS_FILE = "models/coco.names"
VOSK_MODEL_PATH = "models/vosk-model"
HISTORY_FILE = "history_log.json"

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
YOLO_SIZE = 320

CONFIDENCE_THRESHOLD = 0.50
NMS_THRESHOLD = 0.35

ALLOWED_CLASSES = {
    "person", "bicycle", "car", "motorcycle", "bus", "truck",
    "chair", "couch", "dining table", "desk", "potted plant",
    "backpack", "handbag", "suitcase", "bottle", "cup",
    "cell phone", "laptop"
}

# Standard Real-World Object Heights (cm) for Pinhole Depth Estimation
OBJECT_REAL_HEIGHT_CM = {
    "person": 170.0, "car": 150.0, "truck": 260.0, "bus": 280.0,
    "motorcycle": 110.0, "bicycle": 105.0, "chair": 75.0, "couch": 80.0,
    "dining table": 75.0, "desk": 75.0, "potted plant": 50.0,
    "backpack": 45.0, "handbag": 30.0, "suitcase": 60.0,
    "bottle": 22.0, "cup": 12.0, "laptop": 25.0, "cell phone": 15.0
}

CAMERA_FOCAL_LENGTH_PX = 580.0  # Calibrated for standard 640x480 UVC webcams

# Tracking Parameters
MAX_TRACK_AGE = 8
TRACK_MATCH_DISTANCE = 90
MIN_CONFIRMATIONS = 2
CONFIDENCE_HISTORY = 10
TRACK_HISTORY = 20

# HC-SR04 Hardware Pins & Limits
TRIG = 23
ECHO = 25
MIN_DISTANCE_CM = 2.0
MAX_DISTANCE_CM = 400.0

DIST_CRITICAL_CM = 25.0
DIST_WARNING_CM = 80.0

# Time-to-Collision (TTC) Parameters
TTC_HISTORY = 8
MIN_APPROACH_SPEED_CM_S = 6.0
MAX_TTC_SECONDS = 20.0
TTC_CRITICAL = 2.0
TTC_WARNING = 4.0

CLASS_RISK_WEIGHT = {
    "car": 3.0, "truck": 3.2, "bus": 3.2, "motorcycle": 2.8,
    "bicycle": 2.3, "person": 1.8, "chair": 1.0, "bottle": 0.8,
    "laptop": 0.7, "cell phone": 0.5
}

# Voice Output Settings
VOICE_ENABLED = True
VOICE_RATE = 150
VOICE_VOLUME = 180
VOICE_COOLDOWN_SECONDS = 3.5

MAX_BACKEND_HISTORY = 200


# ============================================================
# APP STATE & PERSISTENCE
# ============================================================

app = Flask(__name__, template_folder="templates", static_folder="static")

system_running = True
system_paused = False

frame_lock = threading.Lock()
latest_frame = None

history_lock = threading.Lock()
backend_history_log = deque(maxlen=MAX_BACKEND_HISTORY)

if os.path.exists(HISTORY_FILE):
    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            saved = json.load(f)
            backend_history_log.extend(saved[-MAX_BACKEND_HISTORY:])
    except Exception:
        pass

def persist_history_event(event):
    with history_lock:
        backend_history_log.append(event)
        try:
            with open(HISTORY_FILE, "w", encoding="utf-8") as f:
                json.dump(list(backend_history_log), f, indent=2)
        except Exception:
            pass

voice_event_seq = 0
latest_voice_text = "Starting NavEye..."

state_lock = threading.Lock()
latest_state = {
    "objects": [],
    "summary": "Starting NavEye...",
    "safe_path": "UNKNOWN",
    "navigation_action": "CALCULATING",
    "zone_clearance": {"LEFT": "CLEAR", "CENTER": "CLEAR", "RIGHT": "CLEAR"},
    "history": [],
    "fps": 0.0,
    "distance_cm": None,
    "raw_distance_cm": None,
    "distance_stable": False,
    "system_status": "Running",
    "voice_seq": 0,
    "latest_voice_alert": "",
    "last_recognized_command": "None",
    "cpu_temp": "0.0°C",
    "ram_usage": "0%"
}

distance_lock = threading.Lock()
latest_distance_cm = None
latest_raw_distance_cm = None
distance_stable = False
gpio_handle = None


# ============================================================
# HARDWARE TELEMETRY HELPER
# ============================================================

def get_pi_telemetry():
    temp_str = "N/A"
    ram_str = "N/A"
    try:
        with open("/sys/class/thermal/thermal_zone0/temp", "r") as f:
            temp_c = int(f.read().strip()) / 1000.0
            temp_str = f"{temp_c:.1f}°C"
    except Exception:
        pass

    try:
        meminfo = {}
        with open("/proc/meminfo", "r") as f:
            for line in f:
                parts = line.split(":")
                if len(parts) == 2:
                    meminfo[parts[0].strip()] = int(parts[1].split()[0])
        total = meminfo.get("MemTotal", 1)
        avail = meminfo.get("MemAvailable", 1)
        used_pct = ((total - avail) / total) * 100
        ram_str = f"{used_pct:.0f}%"
    except Exception:
        pass

    return temp_str, ram_str


# ============================================================
# DUAL AUDIO ENGINE
# ============================================================

AUDIO_COMMAND = shutil.which("espeak-ng") or shutil.which("espeak")
audio_queue = queue.Queue(maxsize=2)
audio_process_lock = threading.Lock()

def audio_worker():
    while True:
        text = audio_queue.get()
        try:
            if text is None:
                return
            if not VOICE_ENABLED or system_paused:
                continue
            if AUDIO_COMMAND is not None:
                with audio_process_lock:
                    subprocess.run(
                        [AUDIO_COMMAND, "-s", str(VOICE_RATE), "-a", str(VOICE_VOLUME), text],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=5,
                    )
        except Exception:
            pass
        finally:
            audio_queue.task_done()

threading.Thread(target=audio_worker, daemon=True).start()

def trigger_voice(text, priority=False):
    global voice_event_seq, latest_voice_text
    if not VOICE_ENABLED or system_paused:
        return

    with state_lock:
        voice_event_seq += 1
        latest_voice_text = text
        latest_state["voice_seq"] = voice_event_seq
        latest_state["latest_voice_alert"] = text

    if priority:
        while True:
            try:
                audio_queue.get_nowait()
                audio_queue.task_done()
            except queue.Empty:
                break

    try:
        if audio_queue.full():
            audio_queue.get_nowait()
            audio_queue.task_done()
        audio_queue.put_nowait(text)
    except (queue.Empty, queue.Full):
        pass


# ============================================================
# SCENE AI & HAZARD DETECTION
# ============================================================

def describe_full_scene():
    with state_lock:
        objects = list(latest_state.get("objects", []))
        safe_path = latest_state.get("safe_path", "CENTER")

    if not objects:
        msg = "The path ahead is clear. Direct path is open in the center."
        trigger_voice(msg, priority=True)
        return msg

    descriptions = []
    for obj in objects[:3]:
        d_str = f"at {int(round(obj['distance_cm']))} centimeters" if obj['distance_cm'] else "nearby"
        descriptions.append(f"{obj['label']} is {obj['behavior'].lower()} {d_str} on your {obj['zone'].lower()}")

    msg = ". ".join(descriptions) + f". Recommended clear direction is {safe_path.lower()}."
    trigger_voice(msg, priority=True)
    return msg

def detect_ground_hazards(frame):
    h, w = frame.shape[:2]
    roi = frame[int(h * 0.65):h, :]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)

    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180, threshold=40,
        minLineLength=int(w * 0.25), maxLineGap=25
    )

    horizontal_lines = 0
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            angle = abs(math.degrees(math.atan2(y2 - y1, x2 - x1)))
            if angle < 15 or angle > 165:
                horizontal_lines += 1

    return (horizontal_lines >= 3)


# ============================================================
# OFFLINE VOICE COMMAND LISTENER (VOSK)
# ============================================================

def voice_command_loop():
    if not os.path.exists(VOSK_MODEL_PATH):
        print(f"[VOSK] Model path not found at {VOSK_MODEL_PATH}. Voice commands disabled.")
        return

    try:
        vosk_model = VoskModel(VOSK_MODEL_PATH)
        rec = KaldiRecognizer(vosk_model, 16000)
    except Exception as e:
        print("[VOSK] Initialization failed:", e)
        return

    mic_queue = queue.Queue()

    def mic_callback(indata, frames, time_info, status):
        mic_queue.put(bytes(indata))

    try:
        with sd.RawInputStream(samplerate=16000, blocksize=8000, dtype='int16',
                               channels=1, callback=mic_callback):
            print("[VOSK] Offline voice command listener active.")
            while True:
                data = mic_queue.get()
                if rec.AcceptWaveform(data):
                    res = json.loads(rec.Result())
                    phrase = res.get("text", "").lower().strip()
                    if not phrase:
                        continue

                    print(f"[VOICE COMMAND]: {phrase}")
                    with state_lock:
                        latest_state["last_recognized_command"] = phrase

                    if "what is ahead" in phrase or "describe" in phrase:
                        describe_full_scene()
                    elif "stop" in phrase or "pause" in phrase:
                        global system_paused
                        system_paused = True
                        trigger_voice("Navigation paused", priority=True)
                    elif "start" in phrase or "resume" in phrase:
                        system_paused = False
                        trigger_voice("Navigation resumed", priority=True)
                    elif "distance" in phrase:
                        d = get_distance()
                        msg = f"Center obstacle distance is {int(round(d))} centimeters" if d is not None else "Center path clear"
                        trigger_voice(msg, priority=True)
    except Exception as e:
        print("[VOSK] Microphone notice:", e)


# ============================================================
# YOLO MODEL INITIALIZATION
# ============================================================

for path in (MODEL_CONFIG, MODEL_WEIGHTS, CLASS_FILE):
    if not os.path.exists(path):
        print(f"[ERROR] Missing required model file: {path}")
        sys.exit(1)

print("[MODEL] Loading YOLOv4-Tiny...")
net = cv2.dnn.readNet(MODEL_WEIGHTS, MODEL_CONFIG)
net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

with open(CLASS_FILE, "r", encoding="utf-8") as f:
    classes = [x.strip().lower() for x in f if x.strip()]

layer_names = net.getLayerNames()
unconnected = net.getUnconnectedOutLayers()

if len(unconnected.shape) == 1:
    output_layers = [layer_names[int(i) - 1] for i in unconnected]
else:
    output_layers = [layer_names[int(i[0]) - 1] for i in unconnected]

print(f"[MODEL] Ready. Loaded {len(classes)} classes.")


# ============================================================
# CAMERA & SENSOR DRIVERS
# ============================================================

def open_camera():
    for idx in [0, 1, 2, 4]:
        cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap = cv2.VideoCapture(idx)

        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cap.set(cv2.CAP_PROP_FPS, 30)

            for _ in range(5):
                ret, test_frame = cap.read()
                if ret and test_frame is not None and test_frame.size > 0:
                    print(f"[CAMERA] Streaming from /dev/video{idx}")
                    return cap
                time.sleep(0.05)
            cap.release()

    print("[ERROR] Could not start webcam stream on /dev/video0.")
    sys.exit(1)

camera = open_camera()

try:
    gpio_handle = lgpio.gpiochip_open(0)
    lgpio.gpio_claim_output(gpio_handle, TRIG, 0)
    lgpio.gpio_claim_input(gpio_handle, ECHO)
except Exception as exc:
    print("[ERROR] HC-SR04 GPIO initialization failed:", exc)
    sys.exit(1)

def read_ultrasonic_single():
    try:
        lgpio.gpio_write(gpio_handle, TRIG, 0)
        time.sleep(0.04)

        lgpio.gpio_write(gpio_handle, TRIG, 1)
        time.sleep(0.000010)
        lgpio.gpio_write(gpio_handle, TRIG, 0)

        t0 = time.perf_counter()
        timeout_start = t0 + 0.035
        while lgpio.gpio_read(gpio_handle, ECHO) == 0:
            if time.perf_counter() > timeout_start:
                return None

        start_time = time.perf_counter()
        timeout_end = start_time + 0.035
        while lgpio.gpio_read(gpio_handle, ECHO) == 1:
            if time.perf_counter() > timeout_end:
                return None

        end_time = time.perf_counter()
        dist_cm = ((end_time - start_time) * 34300.0) / 2.0

        if MIN_DISTANCE_CM <= dist_cm <= MAX_DISTANCE_CM:
            return dist_cm
        return None
    except Exception:
        return None

class StableDeadbandDistanceFilter:
    def __init__(self):
        self.samples = deque(maxlen=7)
        self.displayed_cm = None

    def update(self, raw):
        if raw is None or raw < MIN_DISTANCE_CM or raw > MAX_DISTANCE_CM:
            return self.displayed_cm, False

        self.samples.append(float(raw))
        if len(self.samples) < 3:
            if self.displayed_cm is None:
                self.displayed_cm = round(raw, 1)
            return self.displayed_cm, False

        arr = sorted(list(self.samples))
        trimmed = arr[1:-1] if len(arr) >= 5 else arr
        mean_val = float(np.mean(trimmed))

        if self.displayed_cm is None:
            self.displayed_cm = round(mean_val, 1)
            return self.displayed_cm, True

        if abs(mean_val - self.displayed_cm) >= 3.0:
            self.displayed_cm = round((0.5 * mean_val) + (0.5 * self.displayed_cm), 1)
            return self.displayed_cm, True

        return self.displayed_cm, True

distance_filter = StableDeadbandDistanceFilter()

def get_distance():
    with distance_lock:
        return latest_distance_cm

def distance_loop():
    global latest_distance_cm, latest_raw_distance_cm, distance_stable
    while True:
        if not system_running or system_paused:
            time.sleep(0.1)
            continue

        readings = []
        for _ in range(3):
            val = read_ultrasonic_single()
            if val is not None:
                readings.append(val)
            time.sleep(0.02)

        if not readings:
            time.sleep(0.05)
            continue

        raw_median = float(np.median(readings))
        stable_val, is_valid = distance_filter.update(raw_median)

        with distance_lock:
            latest_raw_distance_cm = raw_median
            latest_distance_cm = stable_val
            distance_stable = is_valid

        time.sleep(0.05)


# ============================================================
# MULTI-OBJECT TRACKING & SPATIAL ENGINE
# ============================================================

def zone_for(cx, width):
    if cx < width / 3.0:
        return "LEFT"
    elif cx < 2.0 * (width / 3.0):
        return "CENTER"
    return "RIGHT"

def estimate_optical_distance(label, box_h):
    if box_h <= 5:
        return None
    real_h = OBJECT_REAL_HEIGHT_CM.get(label.lower(), 50.0)
    dist_cm = (real_h * CAMERA_FOCAL_LENGTH_PX) / float(box_h)
    return round(float(np.clip(dist_cm, 15.0, 450.0)), 1)

class Track:
    def __init__(self, track_id, det):
        self.id = track_id
        self.label = det["label"]
        self.x = det["x"]
        self.y = det["y"]
        self.w = det["w"]
        self.h = det["h"]
        self.confidence = det["confidence"]
        self.conf_history = deque(maxlen=CONFIDENCE_HISTORY)
        self.positions = deque(maxlen=TRACK_HISTORY)
        self.times = deque(maxlen=TRACK_HISTORY)
        self.distances = deque(maxlen=TTC_HISTORY)
        self.hits = 0
        self.missed = 0
        self.last_seen = time.time()
        self.logged_initial = False
        self.last_logged_distance = None
        self.last_logged_time = 0.0
        self.update(det)

    @property
    def cx(self):
        return self.x + self.w / 2.0

    @property
    def cy(self):
        return self.y + self.h / 2.0

    def update(self, det):
        now = time.time()
        self.x = det["x"]
        self.y = det["y"]
        self.w = det["w"]
        self.h = det["h"]
        self.confidence = det["confidence"]
        self.label = det["label"]
        self.conf_history.append(self.confidence)
        self.positions.append((self.cx, self.cy))
        self.times.append(now)
        self.hits += 1
        self.missed = 0
        self.last_seen = now

    def confirmed(self):
        return self.hits >= MIN_CONFIRMATIONS

    def smoothed_confidence(self):
        return float(np.mean(self.conf_history)) if self.conf_history else 0.0

    def velocity_px_s(self):
        if len(self.positions) < 2:
            return 0.0
        x1, y1 = self.positions[-2]
        x2, y2 = self.positions[-1]
        dt = max(0.001, self.times[-1] - self.times[-2])
        return math.hypot(x2 - x1, y2 - y1) / dt

    def behavior(self, ttc):
        if not self.confirmed():
            return "CONFIRMING"
        if ttc is not None and ttc <= TTC_CRITICAL:
            return "APPROACHING"
        if len(self.distances) >= 3:
            recent_d = [d for _, d in list(self.distances)[-3:] if d is not None]
            if len(recent_d) >= 2 and (recent_d[0] - recent_d[-1]) > 5.0:
                return "APPROACHING"
        speed = self.velocity_px_s()
        return "STATIC" if speed < 18 else "MOVING"

tracks = {}
next_track_id = 1
tracker_lock = threading.Lock()

def update_tracker(detections):
    global next_track_id
    with tracker_lock:
        candidates = []
        for tid, track in tracks.items():
            for i, det in enumerate(detections):
                if track.label != det["label"]:
                    continue
                d = math.hypot(track.cx - (det["x"] + det["w"] / 2.0), track.cy - (det["y"] + det["h"] / 2.0))
                if d <= TRACK_MATCH_DISTANCE:
                    candidates.append((d, tid, i))

        candidates.sort(key=lambda x: x[0])
        used_tracks = set()
        used_dets = set()

        for _, tid, i in candidates:
            if tid in used_tracks or i in used_dets:
                continue
            tracks[tid].update(detections[i])
            used_tracks.add(tid)
            used_dets.add(i)

        for tid, track in list(tracks.items()):
            if tid not in used_tracks:
                track.missed += 1
                if track.missed > MAX_TRACK_AGE:
                    del tracks[tid]

        for i, det in enumerate(detections):
            if i not in used_dets:
                tracks[next_track_id] = Track(next_track_id, det)
                next_track_id += 1

        return list(tracks.values())

def calculate_ttc(track):
    valid = [(t, d) for t, d in track.distances if d is not None]
    if len(valid) < 3:
        return None
    valid = valid[-TTC_HISTORY:]
    t0 = valid[0][0]
    xs = np.array([t - t0 for t, _ in valid], dtype=np.float64)
    ys = np.array([d for _, d in valid], dtype=np.float64)

    if np.ptp(xs) < 0.15:
        return None
    slope = float(np.polyfit(xs, ys, 1)[0])
    if slope >= -MIN_APPROACH_SPEED_CM_S:
        return None

    ttc = ys[-1] / (-slope)
    if not math.isfinite(ttc) or ttc <= 0 or ttc > MAX_TTC_SECONDS:
        return None
    return float(ttc)

def evaluate_navigation(objects):
    zone_risks = {"LEFT": 0.0, "CENTER": 0.0, "RIGHT": 0.0}
    zone_status = {"LEFT": "CLEAR", "CENTER": "CLEAR", "RIGHT": "CLEAR"}
    critical_in_front = False

    for obj in objects:
        z = obj["zone"]
        zone_risks[z] += obj["risk_score"]
        if obj["risk_level"] == "CRITICAL":
            zone_status[z] = "BLOCKED"
            if z == "CENTER":
                critical_in_front = True
        elif obj["risk_level"] == "WARNING":
            if zone_status[z] != "BLOCKED":
                zone_status[z] = "CAUTION"

    if critical_in_front:
        action = "STOP - OBSTACLE CLOSE"
        safe_path = "LEFT" if zone_risks["LEFT"] <= zone_risks["RIGHT"] else "RIGHT"
    elif zone_status["CENTER"] == "CLEAR":
        action = "PROCEED FORWARD"
        safe_path = "CENTER"
    elif zone_risks["LEFT"] < zone_risks["RIGHT"]:
        action = "STEER LEFT"
        safe_path = "LEFT"
    else:
        action = "STEER RIGHT"
        safe_path = "RIGHT"

    return safe_path, action, zone_status

def build_voice_sentence(obj):
    label = obj["label"]
    d = obj["distance_cm"]
    zone = obj["zone"].lower()
    behavior = obj["behavior"].lower()

    if d is not None:
        return f"{label} is {behavior} at a distance of {int(round(d))} centimeters on your {zone}."
    return f"{label} is {behavior} on your {zone}."


# ============================================================
# VISION DETECTION THREAD
# ============================================================

last_voice_time = 0.0
last_spoken_signature = None
fps_value = 0.0

def detection_loop():
    global latest_frame, latest_state, last_voice_time, last_spoken_signature, fps_value
    frame_times = deque(maxlen=20)

    while True:
        if not system_running or system_paused:
            time.sleep(0.1)
            continue

        ret, frame = camera.read()
        if not ret:
            time.sleep(0.05)
            continue

        height, width = frame.shape[:2]

        blob = cv2.dnn.blobFromImage(
            frame, 1 / 255.0, (YOLO_SIZE, YOLO_SIZE), (0, 0, 0), swapRB=True, crop=False
        )
        net.setInput(blob)
        outs = net.forward(output_layers)

        boxes, confidences, class_ids = [], [], []

        for out in outs:
            for detection in out:
                scores = detection[5:]
                if len(scores) == 0:
                    continue
                class_id = int(np.argmax(scores))
                confidence = float(scores[class_id])
                if not 0 <= class_id < len(classes):
                    continue

                label = classes[class_id]
                if label not in ALLOWED_CLASSES:
                    continue

                if confidence < CONFIDENCE_THRESHOLD:
                    continue

                cx, cy = detection[0] * width, detection[1] * height
                bw, bh = detection[2] * width, detection[3] * height

                if bw < 14 or bh < 14:
                    continue

                x = int(max(0, cx - bw / 2))
                y = int(max(0, cy - bh / 2))
                boxes.append([x, y, int(min(width - x, bw)), int(min(height - y, bh))])
                confidences.append(confidence)
                class_ids.append(class_id)

        indices = cv2.dnn.NMSBoxes(boxes, confidences, CONFIDENCE_THRESHOLD, NMS_THRESHOLD)
        detections = []

        if len(indices) > 0:
            for raw in indices:
                idx = int(raw[0]) if isinstance(raw, (list, tuple, np.ndarray)) else int(raw)
                x, y, bw, bh = boxes[idx]
                detections.append({
                    "label": classes[class_ids[idx]],
                    "confidence": confidences[idx],
                    "x": x, "y": y, "w": bw, "h": bh,
                })

        current_tracks = update_tracker(detections)
        objects = []
        hw_ultrasonic_distance = get_distance()

        for track in current_tracks:
            if track.missed > 0 or not track.confirmed():
                continue

            zone = zone_for(track.cx, width)
            optical_dist = estimate_optical_distance(track.label, track.h)
            
            if zone == "CENTER" and hw_ultrasonic_distance is not None:
                final_distance = hw_ultrasonic_distance
            else:
                final_distance = optical_dist

            now = time.time()
            if final_distance is not None:
                track.distances.append((now, final_distance))

            ttc = calculate_ttc(track)
            behavior = track.behavior(ttc)

            weight = CLASS_RISK_WEIGHT.get(track.label, 1.0)
            zone_factor = 1.4 if zone == "CENTER" else 0.9

            if final_distance is not None:
                if final_distance < DIST_CRITICAL_CM or (ttc is not None and ttc <= TTC_CRITICAL):
                    score, risk = weight * 4.0 * zone_factor, "CRITICAL"
                elif DIST_CRITICAL_CM <= final_distance <= DIST_WARNING_CM or (ttc is not None and ttc <= TTC_WARNING):
                    score, risk = weight * 2.5 * zone_factor, "WARNING"
                else:
                    score, risk = weight * 1.0 * zone_factor, "SAFE"
            else:
                score, risk = weight * 1.0, "SAFE"

            should_log = False
            if not track.logged_initial:
                should_log = True
                track.logged_initial = True
                track.last_logged_distance = final_distance
                track.last_logged_time = now
            elif final_distance is not None and track.last_logged_distance is not None:
                if abs(final_distance - track.last_logged_distance) >= 12.0 and (now - track.last_logged_time >= 3.0):
                    should_log = True
                    track.last_logged_distance = final_distance
                    track.last_logged_time = now

            if should_log:
                dist_str = f" at {round(final_distance)}cm" if final_distance is not None else ""
                evt = {
                    "id": f"{track.id}-{int(now*1000)}",
                    "track_id": track.id,
                    "time": time.strftime("%H:%M:%S"),
                    "timestamp": round(now, 2),
                    "label": track.label.title(),
                    "zone": zone,
                    "distance_cm": round(final_distance, 1) if final_distance is not None else None,
                    "risk_level": risk,
                    "behavior": behavior,
                    "description": f"{track.label.title()} ({behavior.lower()}){dist_str} on {zone.lower()}"
                }
                persist_history_event(evt)

            objects.append({
                "id": track.id,
                "label": track.label.title(),
                "confidence": round(track.smoothed_confidence(), 3),
                "x": int(track.x), "y": int(track.y), "w": int(track.w), "h": int(track.h),
                "cx": round(track.cx, 1), "cy": round(track.cy, 1),
                "zone": zone,
                "distance_cm": round(final_distance, 1) if final_distance is not None else None,
                "behavior": behavior,
                "risk_score": round(score, 2),
                "risk_level": risk,
            })

        safe_path, nav_action, zone_status = evaluate_navigation(objects)

        now = time.time()
        stairs_ahead = detect_ground_hazards(frame)
        if stairs_ahead and (now - last_voice_time >= VOICE_COOLDOWN_SECONDS):
            trigger_voice("Caution: Stairs or ground drop off ahead", priority=True)
            last_voice_time = now
            nav_action = "CAUTION - STAIRS AHEAD"

        summary_text = "Path clear. Proceed forward."
        if objects:
            top_obstacle = max(objects, key=lambda o: o["risk_score"])
            summary_text = build_voice_sentence(top_obstacle)
            speech_sig = (top_obstacle["id"], top_obstacle["risk_level"], round(top_obstacle["distance_cm"] or -1, -1))

            if now - last_voice_time >= VOICE_COOLDOWN_SECONDS:
                if speech_sig != last_spoken_signature or top_obstacle["risk_level"] == "CRITICAL":
                    trigger_voice(summary_text, priority=(top_obstacle["risk_level"] == "CRITICAL"))
                    last_voice_time = now
                    last_spoken_signature = speech_sig

        third = width // 3
        cv2.line(frame, (third, 0), (third, height), (255, 180, 0), 1)
        cv2.line(frame, (2 * third, 0), (2 * third, height), (255, 180, 0), 1)

        for obj in objects:
            color = {"CRITICAL": (0, 0, 255), "WARNING": (0, 165, 255), "SAFE": (0, 255, 0)}[obj["risk_level"]]
            cv2.rectangle(frame, (obj["x"], obj["y"]), (obj["x"] + obj["w"], obj["y"] + obj["h"]), color, 2)
            tag = f"ID{obj['id']} {obj['label']} {obj['behavior']}"
            if obj["distance_cm"] is not None:
                tag += f" {obj['distance_cm']:.0f}cm"
            cv2.putText(frame, tag, (obj["x"], max(18, obj["y"] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)

        frame_times.append(time.time())
        if len(frame_times) >= 2:
            elapsed = frame_times[-1] - frame_times[0]
            if elapsed > 0:
                fps_value = (len(frame_times) - 1) / elapsed

        with distance_lock:
            d, raw_d, stable_flag = latest_distance_cm, latest_raw_distance_cm, distance_stable

        with history_lock:
            history_snapshot = list(backend_history_log)[-30:]

        cpu_t, ram_u = get_pi_telemetry()

        with state_lock:
            latest_state["objects"] = objects
            latest_state["summary"] = summary_text
            latest_state["safe_path"] = safe_path
            latest_state["navigation_action"] = nav_action
            latest_state["zone_clearance"] = zone_status
            latest_state["history"] = history_snapshot
            latest_state["fps"] = round(fps_value, 1)
            latest_state["distance_cm"] = round(d, 1) if d is not None else None
            latest_state["raw_distance_cm"] = round(raw_d, 1) if raw_d is not None else None
            latest_state["distance_stable"] = stable_flag
            latest_state["system_status"] = "Paused" if system_paused else ("Running" if system_running else "Stopped")
            latest_state["cpu_temp"] = cpu_t
            latest_state["ram_usage"] = ram_u

        with frame_lock:
            latest_frame = frame.copy()

        time.sleep(0.005)


# ============================================================
# FLASK REST APIS & STREAMING
# ============================================================

def generate_frames():
    while True:
        with frame_lock:
            frame = None if latest_frame is None else latest_frame.copy()
        if frame is None:
            time.sleep(0.02)
            continue
        ok, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if not ok:
            continue
        yield (b"--frame
Content-Type: image/jpeg

" + buffer.tobytes() + b"
")

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/status")
def status():
    with state_lock:
        return jsonify(latest_state)

@app.route("/api/history")
def get_history():
    with history_lock:
        return jsonify(list(backend_history_log))

@app.route("/api/action/<command>", methods=["POST"])
def trigger_action(command):
    if command == "describe_scene":
        return jsonify({"status": "ok", "message": describe_full_scene()})
    return jsonify({"status": "error", "message": "Unknown action"}), 400

@app.route("/api/control/<action>", methods=["POST", "GET"])
def control_action(action):
    global system_running, system_paused
    if action == "start":
        system_running, system_paused = True, False
        trigger_voice("System started")
    elif action == "stop":
        system_running = False
        trigger_voice("System stopped")
    elif action == "pause":
        system_paused = not system_paused
        trigger_voice("System paused" if system_paused else "System resumed")
    elif action == "restart":
        trigger_voice("System restarted")
    elif action == "test_voice":
        trigger_voice("NavEye operational on local and browser speakers", priority=True)
    elif action == "clear_history":
        with history_lock:
            backend_history_log.clear()
            if os.path.exists(HISTORY_FILE):
                try:
                    os.remove(HISTORY_FILE)
                except Exception:
                    pass
    return jsonify({"status": "ok", "action": action})


# ============================================================
# SHUTDOWN & CLEANUP
# ============================================================

def cleanup():
    print("
[NavEye] Shutting down cleanly...")
    try:
        camera.release()
    except Exception:
        pass
    try:
        if gpio_handle is not None:
            lgpio.gpio_write(gpio_handle, TRIG, 0)
            lgpio.gpiochip_close(gpio_handle)
    except Exception:
        pass
    try:
        audio_queue.put_nowait(None)
    except Exception:
        pass

def signal_handler(sig, frame):
    cleanup()
    sys.exit(0)

signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)

if __name__ == "__main__":
    print("=" * 65)
    print("          NAVEYE HYBRID ASSISTIVE SYSTEM RUNNING")
    print("=" * 65)
    threading.Thread(target=distance_loop, daemon=True, name="distance").start()
    threading.Thread(target=detection_loop, daemon=True, name="detection").start()
    threading.Thread(target=voice_command_loop, daemon=True, name="vosk_mic").start()

    try:
        app.run(host="0.0.0.0", port=5000, threaded=True, debug=False, use_reloader=False)
    finally:
        cleanup()
