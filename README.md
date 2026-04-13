# 👁️ Eye Blink Detection System

A full-featured real-time eye blink counter built with OpenCV, dlib, and Python.

---

## Features

| Feature | Details |
|---|---|
| **Accurate blink counting** | EAR (Eye Aspect Ratio) algorithm with configurable threshold & frame gate |
| **Live HUD overlay** | Blink count, rate, EAR value, face count, session timer |
| **EAR sparkline graph** | Live mini-plot of EAR history with threshold line |
| **Eye contour drawing** | Highlights left & right eye boundaries in real-time |
| **Health alerts** | Drowsiness warning (low rate), eye strain warning (high rate), dry-eye reminder |
| **Session CSV logging** | Auto-saves `logs/blink_log_<timestamp>.csv` every 5 seconds |
| **Session summary** | Printed and logged at exit with total blinks & average rate |
| **Configurable** | All thresholds live in `config.py` — no code changes needed |
| **Keyboard controls** | `q` quit · `r` reset counter |

---

## Quick Start

### 1 · Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** Installing `dlib` may require CMake. On Ubuntu/Debian:
> ```bash
> sudo apt-get install cmake build-essential
> ```
> On macOS: `brew install cmake`

### 2 · Download the landmark model

```bash
# Download (~100 MB)
wget http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2

# Extract
bzip2 -d shape_predictor_68_face_landmarks.dat.bz2
```

Place the `.dat` file in the **same folder** as `blink_detector.py`.

### 3 · Run

```bash
python blink_detector.py
```

---

## Controls

| Key | Action |
|---|---|
| `q` | Quit and show session summary |
| `r` | Reset blink counter (keeps logging) |

---

## Configuration (`config.py`)

| Parameter | Default | Description |
|---|---|---|
| `ear_threshold` | `0.28` | EAR below this → eye closed. Lower = less sensitive |
| `consec_frames_min` | `2` | Min consecutive closed frames = one blink |
| `drowsiness_blink_rate_low` | `10` | Blinks/min below this triggers drowsiness alert |
| `eye_strain_blink_rate_high` | `25` | Blinks/min above this triggers eye strain alert |
| `no_blink_alert_sec` | `10` | Seconds without a blink → dry-eye reminder |
| `log_interval_sec` | `5` | How often to write a CSV row |
| `camera_index` | `0` | Change if you have multiple cameras |

---

## Output Files (`logs/`)

| File | Contents |
|---|---|
| `blink_log_<ts>.csv` | timestamp, elapsed_sec, blinks, rate, EAR, faces, alert |
| `session_<ts>.log` | Full text log with blink events and session summary |

---

## Project Structure

```
eye_blink_detection/
├── blink_detector.py   # Main application
├── config.py           # All tunable parameters
├── requirements.txt    # Python dependencies
├── README.md           # This file
└── logs/               # Auto-created at runtime
    ├── blink_log_*.csv
    └── session_*.log
```

---

## How It Works

The **Eye Aspect Ratio (EAR)** is computed from 6 facial landmark points around each eye:

```
EAR = (||p2-p6|| + ||p3-p5||) / (2 × ||p1-p4||)
```

When both eyes are open, EAR ≈ 0.30–0.40.  
When blinking, EAR drops sharply below the threshold (default 0.28).  
A blink is registered when EAR stays below threshold for at least `consec_frames_min` frames, then rises again.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `Model not found` | Download the `.dat` file (see Step 2) |
| `Cannot open camera` | Try `camera_index: 1` or `2` in `config.py` |
| Blinks not detected | Lower `ear_threshold` (try 0.24) |
| Too many false blinks | Raise `ear_threshold` or `consec_frames_min` |
| dlib install fails | Install CMake first (see Step 1 note) |
