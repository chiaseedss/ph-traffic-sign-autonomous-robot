# Vision-Based Autonomous 4WD Traffic-Sign-Following Robot
### Philippine Traffic Sign Detection, Recognition, and Response

**Course:** CSEC 5 — Computer Vision (`BS Computer Science – 4A`)  
**Team:** Robopuff Girls — Rovilyn Agnote, Ivy Doroin, Mary Joyce Moico, Tischia Ann Olivares, Rona Mae Quite, Michelle Tercero  

**Demonstration Video:** [Watch on Google Drive](https://drive.google.com/file/d/1ZQhmg5EYZ8TE0tfnPIdYO3SRSBxAG0Rh/view?usp=sharing)

**Datasets:** [Training/Val/Test (Roboflow Universe)](https://universe.roboflow.com/tischias-workspace/ph-traffic-sign-recognition) · [Unseen Holdout Set (Roboflow Universe)](https://universe.roboflow.com/tischias-workspace/unseen-ph-traffic-signs)


---

## Overview

This project implements a complete **SEE → RECOGNIZE / INTERPRET → DECIDE → ACT** autonomous four-wheel-drive (4WD) robot that detects five Philippine traffic signs from a live onboard camera stream and executes corresponding driving maneuvers in real time.

The system distributes perception and control across three decoupled layers:
1. **ESP32-CAM (AI Thinker, OV2640):** Streams `320×240` QVGA MJPEG video over Wi-Fi (**port 81**, `/stream`) and receives motor commands on a separate HTTP server (**port 80**, `/cmd`) before forwarding `#<cmd>[<pwm>]\n` packets over single-way UART (`9600` baud).
2. **Host Laptop (Python Local Controller):** Runs a fine-tuned **YOLOv8n** detector (`yolov8n_merged_5class_optB`, `imgsz=416`) locally on the newest frame via a threaded reader (`LatestFrameStream`), applies height gating and multi-frame debouncing, runs a cooldown-protected Finite State Machine (FSM), and renders a live OpenCV telemetry HUD (`SPACE` emergency stop + stale-stream fail-safe braking).
3. **Arduino Uno + L298N Dual H-Bridge:** Drives four DC gear motors with PWM soft-start ramping (`RAMP_STEP_MS = 15 ms`, `RAMP_DELTA = 12`) and enforces a `500 ms` communication watchdog that halts the robot if host heartbeats drop.

```text
Physical Signs ──► ESP32-CAM (OV2640, isolated 5 V power bank)
                        │                           ▲
       :81/stream (Wi-Fi MJPEG)           :80/cmd (HTTP + PWM override)
                        ▼                           │
            Host Laptop: LatestFrameStream ──► YOLOv8n (best.pt) ──► FSM + HUD
                        │
         (Onboard UART: GPIO 14 TX ──► Arduino Uno Pin 2 RX @ 9600 baud)
                        ▼
               Arduino Uno (500 ms watchdog & soft-start) ──► L298N ──► 4WD Motors
```

---

## Repository Contents

| File | Description |
| :--- | :--- |
| `run_autonomous.py` | Main host controller: threaded MJPEG capture, YOLOv8n inference, height gating, debouncing, FSM, HTTP command sender, and OpenCV HUD |
| `esp32cam_robot_bridge.ino` | ESP32-CAM firmware serving MJPEG (`:81/stream`), command endpoint (`:80/cmd`), and single-way UART TX (`GPIO 14`, `9600` baud) |
| `robopuff.ino` | Arduino Uno motor controller firmware (`SoftwareSerial` RX `Pin 2`), `500 ms` watchdog, PWM soft-start ramping, and L298N driver logic |
| `best.pt` | Fine-tuned YOLOv8n `optB` weights (best epoch `28`, `3,006,623` fused params, `8.1 GFLOPs`, `5.93 MB`) |
| `data.yaml` | Master 5-class dataset configuration (`STOP`, `NO_ENTRY`, `PEDESTRIAN_CROSSING`, `TURN_LEFT`, `TURN_RIGHT`) |
| `args.yaml` | Ultralytics training hyperparameters for `yolov8n_merged_5class_optB` |
| `results.csv` | Epoch-by-epoch training and validation metrics (epochs `1–43`, early-stopped) |
| `results.png` | Training and validation loss/metric curves |
| `F1_curve.png` | F1-Confidence curve (`S02` validation) |
| `PR_curve.png` | Precision–Recall curve (`S02` validation) |
| `confusion_matrix.png` | Validation confusion matrix (`S02`) |
| `build_merged_class.py` | Offline script for class-ID remapping, `75/class` legacy capping (`SEED = 42`), and merging with `S01` OV2640 captures |
| `train_finetune.py` | Offline YOLOv8n fine-tuning script initialized from balanced Midterm weights |
| `eval_unseen.py` | Offline script for remapping and evaluating the quarantined `S_UNSEEN` test split |
| `requirements.txt` | Python package dependencies |

---

## Hardware & Pin Mapping

- **Camera & Wi-Fi Bridge:** AI Thinker ESP32-CAM (OV2640, PSRAM enabled, `FRAMESIZE_QVGA` `320×240`, `jpeg_quality=12`, `CAMERA_GRAB_LATEST`, `fb_count=2`, `WIFI_POWER_11dBm`, `WiFi.setSleep(false)`).
- **Power Isolation:** Dedicated `5 V` power bank powers the ESP32-CAM separately from the motor bus (sharing a common `GND` reference with the Arduino Uno and L298N) to prevent Wi-Fi brownout resets during high-torque maneuvers.
- **Logic & Motor Power:** `5 V → 12 V` step-up cable from power bank supplying the Arduino Uno / L298N motor rail.
- **Single-Way UART Link:** ESP32-CAM `GPIO 14 (TX)` → Arduino Uno `Pin 2 (RX)` at `9600` baud (`#<cmd>[<pwm>]\n`).
- **L298N Dual H-Bridge (ENA/ENB jumpers removed):**

| Motor Side | L298N Channel | Enable (PWM) | Forward Pin | Reverse Pin |
| :--- | :--- | :---: | :---: | :---: |
| **Left Motors** | Channel B | `ENA = 6` | `IN1 = 12` | `IN2 = 11` |
| **Right Motors** | Channel A | `ENB = 5` | `IN3 = 7` | `IN4 = 8` |

---

## Target Classes & Autonomous Maneuver Mapping

Baseline configuration in `run_autonomous.py` (`CONF_THRESH = 0.72` hardened final setting; `0.65` was active during the recorded home demo video; `DEBOUNCE_WINDOW = 4`, `DEBOUNCE_HITS = 3`, `HEARTBEAT_SEC = 0.15 s`, `STREAM_STALE_SEC = 0.80 s`, `imgsz = 416`, `agnostic_nms = True`, `iou = 0.70`):

| Class ID | Sign | Min Height Ratio (`%` of `240 px`) | Approx. Trigger Distance | Action Sequence `(CMD, Duration)` | PWM (`&p=`) | Cooldown |
| :---: | :--- | :---: | :---: | :--- | :--- | :---: |
| `0` | `STOP` | `0.15` (`~36 px`) | `~47–56 cm` | `S (4.50 s)` | `0` (brake) | `6.0 s` |
| `1` | `NO_ENTRY` | `0.22` (`~53 px`) | `~32–38 cm` | `S (0.35 s) → K (0.90 s) → S (0.25 s) → L (1.15 s) → S (0.20 s)` | `K=200`, `L=190` | `4.5 s` |
| `2` | `PEDESTRIAN_CROSSING` | `0.15` (`~36 px`) | `~47–56 cm` | `S (1.50 s) → C (3.00 s)` | `C=80` (crawl) | `4.5 s` |
| `3` | `TURN_LEFT` | `0.18` (`~43 px`) | `~39–47 cm` | `S (0.25 s) → L (0.85 s) → S (0.20 s)` | `L=190` (pivot) | `2.5 s` |
| `4` | `TURN_RIGHT` | `0.18` (`~43 px`) | `~39–47 cm` | `S (0.25 s) → R (0.85 s) → S (0.20 s)` | `R=190` (pivot) | `2.5 s` |
| — | *Default Cruise / Rev* | — | — | `F` / `B` | `F=95`, `B=95` | — |

---

## Dataset Summary (`merged_5class` & `S_UNSEEN`)

Raw image splits are kept outside this lightweight code repository; `build_merged_class.py`, `eval_unseen.py`, and `data.yaml` define the exact merging and class-remapping pipeline (`filtered_5class` legacy Roboflow pool capped at `75` training images/class + self-collected native `320×240` OV2640 captures).

| Split | Source | Images (Pos / Neg) | Sign Instances | Class Counts (`0 / 1 / 2 / 3 / 4`) |
| :--- | :--- | :---: | :---: | :--- |
| **Train** | `375` capped legacy + `253` OV2640 `S01` | `628` (`602 / 26`) | `611` | `138 / 121 / 129 / 113 / 110` |
| **Validation (`S02`)** | Native OV2640 Session `S02` | `83` (`77 / 6`) | `80` | `18 / 16 / 17 / 15 / 14` |
| **Held-Out Test (`S03`)** | Native OV2640 Session `S03` | `85` (`81 / 4`) | `83` | `18 / 17 / 15 / 16 / 17` |
| **Quarantined Unseen (`S_UNSEEN`)** | Native OV2640 (separate room, lighting & stand) | `60` (`50 / 10`) | `52` | `10 / 11 / 10 / 11 / 10` |

- **Class balancing:** Max-to-min training class ratio reduced from `3.51:1` (Midterm original) and `2.75:1` (uncapped `filtered_5class`) to **`1.25:1`** (`STOP` increased from `121` to `138`).
- **Leakage check:** SHA-256 hash audit confirmed **`0`** exact-duplicate overlaps across all 6 split pairs.
- **Orientation integrity:** `fliplr = 0.0` and `flipud = 0.0` enforced during training to preserve directional sign semantics.

---

## Model Evaluation (`best.pt`, `imgsz=416`)

### 1. Ultralytics `model.val()` (`conf=0.001`, `iou=0.70`)

| Split / NMS Mode | Precision | Recall | mAP@0.50 | mAP@0.50:0.95 | Inf / Post (ms, RTX 2050) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `S02` Val (class-aware) | `0.98738` | `0.98889` | `0.98629` | `0.66247` | `3.59 / 2.99` |
| `S02` Val (`agnostic_nms=True`) | `0.98740` | `0.98889` | `0.98778` | **`0.67301`** | `2.44 / 0.91` |
| `S03` Test (class-aware) | `0.98196` | `1.00000` | `0.99500` | `0.63960` | `2.92 / 1.19` |
| `S03` Test (`agnostic_nms=True`) | `0.98245` | `1.00000` | **`0.99500`** | **`0.64882`** | `2.43 / 1.29` |
| `S_UNSEEN` (class-aware) | `0.97976` | `0.91057` | `0.98065` | `0.61142` | `2.75 / 0.99` |
| `S_UNSEEN` (`agnostic_nms=True`) | `0.97226` | `0.92789` | **`0.98762`** | **`0.62380`** | `2.45 / 1.44` |

### 2. Operating Threshold Selection (`model.predict()`, `agnostic_nms=True`, `iou=0.70`, matching IoU `≥ 0.50`)

Rather than image-level binary ROC curves (where bounding-box true negatives are ill-defined), thresholds were justified via PR/F1-Confidence curves and detection-level sweeps including empty clutter negatives:

| `conf` | `S02` Val (`TP/FP/FN`, F1) | `S03` Test (`TP/FP/FN`, F1) | `S_UNSEEN` (`TP/FP/FN`, P / R / F1) | Clutter Neg. FP |
| :---: | :--- | :--- | :--- | :---: |
| `0.423` *(unseen F1 peak)* | `79/0/1` (`0.9937`) | `83/3/0` (`0.9822`) | `46/0/6` (`1.0000 / 0.8846 / 0.9388`) | `0/6 · 0/4 · 0/10` |
| **`0.650`** *(home demo)* | `79/0/1` (`0.9937`) | `78/0/5` (`0.9689`) | `40/0/12` (`1.0000 / 0.7692 / 0.8696`) | `0/6 · 0/4 · 0/10` |
| **`0.720`** *(hardened final)* | `75/0/5` (`0.9677`) | `74/0/9` (`0.9427`) | `39/0/13` (`1.0000 / 0.7500 / 0.8571`) | `0/6 · 0/4 · 0/10` |

Lowering confidence to `0.423` produced `3` false positives on `S03` (which trigger unintended robot maneuvers), whereas `0.65–0.72` achieved **`0` false positives** across all splits and `0/20` false triggers on empty clutter negatives. On `S_UNSEEN`, Ultralytics `model.val()` at `conf = 0.72` recorded `38/52` TP (`0` FP, `14` FN)—a 1-detection difference from the single-image `model.predict()` sweep (`39/52` TP) due to letterboxing/batch padding. An NMS IoU sweep (`0.30, 0.50, 0.70, 0.85`) produced identical results at `0.65` and `0.72`.

### Training & Validation Curves (`S02`)

![Training Results](results.png)

| F1-Confidence Curve | Precision–Recall Curve | Confusion Matrix |
| :---: | :---: | :---: |
| ![F1 Curve](F1_curve.png) | ![PR Curve](PR_curve.png) | ![Confusion Matrix](confusion_matrix.png) |

---

## Live Robot Demonstration Results

In the recorded home demonstration ([Google Drive video](https://drive.google.com/file/d/1ZQhmg5EYZ8TE0tfnPIdYO3SRSBxAG0Rh/view?usp=sharing)), all five physical sign trials executed autonomously:
- **`STOP`:** Full brake held (`S`), resumed afterward — **Pass**
- **`PEDESTRIAN_CROSSING`:** Brief brake followed by slow crawl (`C`) — **Pass**
- **`NO_ENTRY`:** Halt, reverse-right K-turn (`K`), settle, left pivot (`L`) — **Pass**
- **`TURN_LEFT`:** Settle and in-place left pivot (`L`) — **Pass**
- **`TURN_RIGHT`:** Settle and right pivot (`R`) — **Pass** *(partial angle `< 90°` due to open-loop timing and smooth vinyl traction)*
- **Live HUD Telemetry:** `19.7–25.6 CAM_FPS` under controlled home Wi-Fi (`3.1–3.7 CAM_FPS` in a secondary lower-FPS clip with occasional `0.25 s` `/cmd` `ConnectTimeoutError`).

---

## Setup & Usage

### Verified Environment
Python `3.12.10`, Ultralytics `8.3.130`, PyTorch `2.5.1+cu121` (CUDA `12.1`, RTX 2050), OpenCV `4.11.0`, NumPy `1.26.4`, Requests `2.34.2`.

### 1. Flash Firmware
1. Open `esp32cam_robot_bridge.ino` in Arduino IDE (AI Thinker ESP32-CAM board), set your local Wi-Fi credentials in `WIFI_SSID` and `WIFI_PASSWORD` (replacing the placeholders), flash, and note the printed IP address from Serial Monitor.
2. Open `robopuff.ino` and flash it to the Arduino Uno. Disconnect the programmer and verify common `GND` between the ESP32-CAM, Uno, and L298N.

### 2. Install Python Dependencies
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Run Autonomous Controller
Update `MODEL_PATH` (to `best.pt` in this root directory if running directly from a fresh clone) and `ESP32_IP` inside `run_autonomous.py`, then run:
```bash
python run_autonomous.py
```
- Press **`SPACE`** to toggle manual emergency stop (`MANUAL_ESTOP`).
- Press **`q`** to stop motors and exit.

*(Note: `build_merged_class.py`, `train_finetune.py`, and `eval_unseen.py` are provided for reproducibility and expect the local dataset directories referenced inside each script.)*

---

## Known Limitations & Environmental Notes

- **Open-loop turn control:** Pivot and K-turn angles are time-based without wheel encoders or an IMU, making turn precision sensitive to floor friction and battery voltage.
- **Lighting & exposure sensitivity:** Classroom stress testing showed that strong window backlighting washes out red/blue sign saturation on the OV2640 sensor, lowering confidence relative to controlled lighting.
- **2.4 GHz Wi-Fi contention:** Sharing one ESP32 radio for MJPEG streaming and HTTP commands dropped throughput to `~1.7–2.0 CAM_FPS` with occasional `/cmd` timeouts under crowded classroom Wi-Fi, underscoring the value of the `500 ms` Arduino watchdog and `0.80 s` stale-stream fail-safe.
- **Same-sensor unseen benchmark:** `S_UNSEEN` evaluates out-of-session room, lighting, and clutter-negative generalization using the same OV2640 sensor rather than third-party outdoor street photos.

---

## References

- Chen, Q., Dai, Z., Xu, Y., & Gao, Y. (2024). CTM-YOLOv8n: A lightweight pedestrian traffic-sign detection and recognition model with advanced optimization. *World Electric Vehicle Journal*, *15*(7), Article 285. https://doi.org/10.3390/wevj15070285
- Ultralytics YOLOv8 Documentation: https://docs.ultralytics.com/models/yolov8/
- Espressif `esp_http_server` API Reference: https://docs.espressif.com/projects/esp-idf/en/latest/esp32/api-reference/protocols/esp_http_server.html
