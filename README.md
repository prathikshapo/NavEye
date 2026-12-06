# NavEye — Standalone AI Assistive Navigation System

NavEye is a wearable, edge-AI assistive navigation system designed for visually impaired users running on a **Raspberry Pi 4**. It fuses computer vision, ultrasonic distance sensing, offline speech recognition, and real-time voice guidance into a self-contained headless device with an optional web telemetry dashboard.

---

## Core Features

* **Real-Time Object Detection & Tracking:** Full-width **YOLOv4-Tiny** (OpenCV DNN CPU) with multi-object Euclidean tracking, confidence smoothing, and movement behavior classification (`STATIC`, `MOVING`, `APPROACHING`).
* **Hybrid Depth Engine:** Combines **HC-SR04 Ultrasonic** distance measurements (for millimeter-accurate center ground truth) with **Optical Pinhole Geometry** (for independent distance estimation of objects in the Left and Right zones).
* **3-Zone Spatial Partitioning & Smart Path Guidance:** Divides the field of view into `LEFT`, `CENTER`, and `RIGHT` zones, evaluates zone risk scores, and recommends steering actions (`PROCEED FORWARD`, `STEER LEFT`, `STEER RIGHT`, `STOP - OBSTACLE CLOSE`).
* **Smart Danger Classification & TTC:** Categorizes obstacles into `CRITICAL` (`<25 cm`), `WARNING` (`25–80 cm`), and `SAFE` (`>80 cm`), incorporating Time-to-Collision (TTC) trajectory estimation.
* **Stair & Ground Drop-Off Detection:** Uses Canny edge detection and Hough line transforms on the lower floor plane to detect stairs and horizontal drop-off hazards.
* **Hands-Free Offline Voice Commands (Vosk STT):** Supports spoken queries without internet access (`"What is ahead"`, `"Distance"`, `"Pause"`, `"Resume"`).
* **Dual Audio Engine & Web Dashboard:** Speaks alerts locally via `espeak-ng` to wired/Bluetooth earphones while streaming live video, telemetry (CPU temp, RAM, FPS), sonar beeps, and threat history to `http://<PI_IP>:5000`.

---

## Project Structure

```text
NavEye/
├── app.py                  # Flask server, YOLOv4-Tiny vision, HC-SR04 driver, Vosk STT & audio worker
├── requirements.txt        # Python dependencies
├── setup_models.sh         # Script to download YOLOv4-Tiny weights, COCO names & Vosk model
├── .gitignore              # Git exclusion rules
├── README.md               # Documentation & setup instructions
├── models/                 # AI model directory (populated by setup_models.sh)
├── systemd/
│   └── naveye.service      # Systemd unit file for headless auto-start on boot
├── templates/
│   └── index.html          # Real-time web monitoring dashboard
└── static/
    ├── css/
    │   └── style.css       # Dark-mode dashboard styling
    └── js/
        └── dashboard.js    # Live polling, Web Speech synthesis, sonar radar & history sync
```

---

## Hardware Requirements & Wiring

* **Compute:** Raspberry Pi 4 Model B (2GB/4GB/8GB RAM) + $5	ext{V}/3	ext{A}$ portable power bank
* **Camera:** Standard USB UVC Webcam (`/dev/video0`)
* **Ultrasonic Sensor:** HC-SR04
  * `VCC` $ightarrow$ Pin 2 ($5	ext{V}$)
  * `GND` $ightarrow$ Pin 6 (`GND`)
  * `TRIG` $ightarrow$ **GPIO 23** (Physical Pin 16)
  * `ECHO` $ightarrow$ **GPIO 25** (Physical Pin 22 — *use a $1	ext{k}\Omega / 2	ext{k}\Omega$ voltage divider to step $5	ext{V}$ down to $3.3	ext{V}$*)
* **Audio:** USB Microphone + Wired/Bluetooth Headphones

---

## Installation & Execution

### 1. Install System Packages (Raspberry Pi OS)
```bash
sudo apt update
sudo apt install -y python3-pip python3-opencv python3-lgpio espeak-ng libportaudio2 curl unzip
```

### 2. Install Python Dependencies
```bash
pip3 install -r requirements.txt --break-system-packages
```

### 3. Download AI Models (YOLOv4-Tiny & Vosk)
```bash
chmod +x setup_models.sh
./setup_models.sh
```

### 4. Run Manually
```bash
python3 app.py
```
Open `http://<YOUR_PI_IP>:5000` in any browser on the same network.

### 5. Enable Auto-Start on Boot (Headless Wearable Mode)
```bash
sudo cp systemd/naveye.service /etc/systemd/system/naveye.service
sudo systemctl daemon-reload
sudo systemctl enable naveye.service
sudo systemctl start naveye.service
```
Check live logs anytime with:
```bash
journalctl -u naveye.service -f
```
