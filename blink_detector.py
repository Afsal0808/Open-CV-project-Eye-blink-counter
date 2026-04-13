"""
Eye Blink Detection System
==========================
Full-featured blink counter with:
- Configurable EAR threshold & consecutive-frame gate
- Per-session CSV logging
- Drowsiness / eye-strain alerts
- On-screen HUD with stats
- Graceful multi-face handling
- Clean exit & session summary
"""

import cv2
import dlib
import numpy as np
import csv
import time
import os
import sys
import logging
from datetime import datetime
from collections import deque
from scipy.spatial import distance
from imutils import face_utils

# ─────────────────────────────────────────────────────────
#  Configuration
# ─────────────────────────────────────────────────────────
CONFIG = {
    # Path to dlib's 68-point landmark model
    "landmark_model": "shape_predictor_68_face_landmarks.dat",

    # Eye Aspect Ratio below this → eye is "closed"
    "ear_threshold": 0.28,

    # Consecutive frames below threshold to count as one blink
    "consec_frames_min": 2,

    # Alert thresholds
    "drowsiness_blink_rate_low": 10,   # blinks/min below this → possible drowsiness
    "eye_strain_blink_rate_high": 25,  # blinks/min above this → eye strain warning
    "no_blink_alert_sec": 10,          # seconds without a blink → reminder

    # Display
    "font": cv2.FONT_HERSHEY_SIMPLEX,
    "hud_color": (0, 255, 180),        # cyan-green
    "alert_color": (0, 80, 255),       # red-orange
    "normal_color": (180, 255, 100),

    # Logging
    "log_dir": "logs",
    "log_interval_sec": 5,             # write a CSV row every N seconds
}


# ─────────────────────────────────────────────────────────
#  Logging setup
# ─────────────────────────────────────────────────────────
os.makedirs(CONFIG["log_dir"], exist_ok=True)
session_ts = datetime.now().strftime("%Y%m%d_%H%M%S")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(os.path.join(CONFIG["log_dir"], f"session_{session_ts}.log")),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)

CSV_PATH = os.path.join(CONFIG["log_dir"], f"blink_log_{session_ts}.csv")


# ─────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────

def eye_aspect_ratio(eye_pts: np.ndarray) -> float:
    """Compute Eye Aspect Ratio (EAR) for a set of 6 eye landmarks."""
    A = distance.euclidean(eye_pts[1], eye_pts[5])
    B = distance.euclidean(eye_pts[2], eye_pts[4])
    C = distance.euclidean(eye_pts[0], eye_pts[3])
    return (A + B) / (2.0 * C)


def draw_eye_contour(frame: np.ndarray, eye_pts: np.ndarray, color=(0, 255, 180)) -> None:
    hull = cv2.convexHull(eye_pts)
    cv2.drawContours(frame, [hull], -1, color, 1)


def put_text(frame, text, pos, scale=0.6, color=(255, 255, 255), thickness=1):
    cv2.putText(frame, text, pos, CONFIG["font"], scale, (0, 0, 0), thickness + 2)
    cv2.putText(frame, text, pos, CONFIG["font"], scale, color, thickness)


def draw_hud(frame, stats: dict, alert: str = "") -> None:
    """Draw a semi-transparent HUD panel with stats."""
    h, w = frame.shape[:2]
    overlay = frame.copy()

    # Panel background
    cv2.rectangle(overlay, (0, 0), (260, 190), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    c = CONFIG["hud_color"]
    put_text(frame, "EYE BLINK MONITOR", (10, 22), 0.55, c, 1)
    cv2.line(frame, (10, 30), (250, 30), c, 1)

    put_text(frame, f"Blinks      : {stats['total_blinks']}", (10, 55), 0.52, (220, 220, 220))
    put_text(frame, f"Rate        : {stats['blink_rate']:.1f} / min", (10, 78), 0.52, (220, 220, 220))
    put_text(frame, f"EAR         : {stats['ear']:.3f}", (10, 101), 0.52, (220, 220, 220))
    put_text(frame, f"Faces       : {stats['faces']}", (10, 124), 0.52, (220, 220, 220))
    put_text(frame, f"Session     : {stats['elapsed']}", (10, 147), 0.52, (220, 220, 220))
    put_text(frame, f"Last blink  : {stats['since_last']:.1f}s ago", (10, 170), 0.52, (220, 220, 220))

    # Alert banner
    if alert:
        banner_y = h - 40
        cv2.rectangle(frame, (0, banner_y - 5), (w, h), (0, 0, 180), -1)
        put_text(frame, f"⚠  {alert}", (10, banner_y + 18), 0.58, (255, 255, 255), 1)

    # Eye-closed indicator
    if stats.get("eye_closed"):
        cv2.circle(frame, (w - 30, 30), 12, (0, 50, 220), -1)
        put_text(frame, "CLOSED", (w - 95, 35), 0.42, (255, 80, 80))


# ─────────────────────────────────────────────────────────
#  Session logger
# ─────────────────────────────────────────────────────────

class SessionLogger:
    def __init__(self, path: str):
        self.path = path
        self._file = open(path, "w", newline="")
        self.writer = csv.writer(self._file)
        self.writer.writerow(["timestamp", "elapsed_sec", "total_blinks",
                              "blink_rate_per_min", "mean_ear", "faces_detected", "alert"])
        log.info(f"CSV log → {path}")

    def write(self, elapsed, blinks, rate, ear, faces, alert):
        self.writer.writerow([
            datetime.now().isoformat(timespec="seconds"),
            round(elapsed, 1), blinks, round(rate, 2),
            round(ear, 3), faces, alert,
        ])
        self._file.flush()

    def close(self):
        self._file.close()


# ─────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────

def main():
    # ── Model load ──────────────────────────────────────
    model_path = CONFIG["landmark_model"]
    if not os.path.exists(model_path):
        log.error(f"Landmark model not found: {model_path}")
        log.error("Download from: http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2")
        sys.exit(1)

    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(model_path)

    (lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
    (rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]

    # ── Camera ──────────────────────────────────────────
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        log.error("Cannot open camera.")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # ── State ───────────────────────────────────────────
    total_blinks = 0
    consec_count = 0
    ear_history   = deque(maxlen=90)   # ~3 s at 30 fps
    blink_times   = deque(maxlen=200)
    last_blink_t  = time.time()
    last_log_t    = time.time()
    session_start = time.time()
    current_alert = ""

    logger = SessionLogger(CSV_PATH)
    log.info("Session started. Press [q] to quit, [r] to reset counter.")

    # ── Main loop ────────────────────────────────────────
    while True:
        ret, frame = cap.read()
        if not ret:
            log.warning("Frame read failed.")
            break

        frame = cv2.flip(frame, 1)
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector(gray, 0)

        elapsed  = time.time() - session_start
        now      = time.time()
        ear_avg  = float(np.mean(ear_history)) if ear_history else 0.0
        eye_closed_flag = False
        current_ear = 0.0

        # ── Per-face processing ──────────────────────────
        for face in faces:
            landmarks = predictor(gray, face)
            landmarks = face_utils.shape_to_np(landmarks)

            left_eye  = landmarks[lStart:lEnd]
            right_eye = landmarks[rStart:rEnd]

            left_ear  = eye_aspect_ratio(left_eye)
            right_ear = eye_aspect_ratio(right_eye)
            ear       = (left_ear + right_ear) / 2.0
            current_ear = ear
            ear_history.append(ear)

            draw_eye_contour(frame, left_eye)
            draw_eye_contour(frame, right_eye)

            # Blink detection
            if ear < CONFIG["ear_threshold"]:
                consec_count += 1
                eye_closed_flag = True
            else:
                if consec_count >= CONFIG["consec_frames_min"]:
                    total_blinks += 1
                    blink_times.append(now)
                    last_blink_t = now
                    log.info(f"Blink #{total_blinks} detected | EAR={ear:.3f}")
                consec_count = 0

        # Only use first face for EAR (multi-face: count all blinks but display first face EAR)
        displayed_ear = current_ear if faces else 0.0

        # ── Blink rate (last 60 s) ───────────────────────
        one_min_ago = now - 60
        recent_blinks = sum(1 for t in blink_times if t > one_min_ago)
        # Scale to per-minute if session < 60 s
        rate_denom = min(elapsed, 60.0) if elapsed > 0 else 1
        blink_rate = (recent_blinks / rate_denom) * 60.0

        # ── Alert logic ──────────────────────────────────
        since_last = now - last_blink_t
        current_alert = ""
        if elapsed > 30:  # give 30 s warm-up
            if since_last >= CONFIG["no_blink_alert_sec"]:
                current_alert = f"Blink! Eyes dry ({since_last:.0f}s without blink)"
            elif blink_rate < CONFIG["drowsiness_blink_rate_low"] and elapsed > 60:
                current_alert = f"Low blink rate ({blink_rate:.1f}/min) — possible drowsiness"
            elif blink_rate > CONFIG["eye_strain_blink_rate_high"]:
                current_alert = f"High blink rate ({blink_rate:.1f}/min) — eye strain?"

        # ── HUD ─────────────────────────────────────────
        elapsed_str = time.strftime("%M:%S", time.gmtime(elapsed))
        stats = {
            "total_blinks": total_blinks,
            "blink_rate":   blink_rate,
            "ear":          displayed_ear,
            "faces":        len(faces),
            "elapsed":      elapsed_str,
            "since_last":   since_last,
            "eye_closed":   eye_closed_flag,
        }
        draw_hud(frame, stats, current_alert)

        # ── Periodic CSV logging ─────────────────────────
        if now - last_log_t >= CONFIG["log_interval_sec"]:
            logger.write(elapsed, total_blinks, blink_rate,
                         displayed_ear, len(faces), current_alert)
            last_log_t = now

        # ── Threshold line (EAR plot) ────────────────────
        # Mini EAR sparkline top-right
        if len(ear_history) > 2:
            h_frame, w_frame = frame.shape[:2]
            plot_w, plot_h = 160, 50
            px0, py0 = w_frame - plot_w - 10, 10
            cv2.rectangle(frame, (px0 - 2, py0 - 2),
                          (px0 + plot_w + 2, py0 + plot_h + 2), (30, 30, 30), -1)
            vals = list(ear_history)[-plot_w:]
            for i in range(1, len(vals)):
                y1 = py0 + plot_h - int(min(vals[i-1], 0.5) / 0.5 * plot_h)
                y2 = py0 + plot_h - int(min(vals[i],   0.5) / 0.5 * plot_h)
                cv2.line(frame, (px0 + i - 1, y1), (px0 + i, y2), CONFIG["hud_color"], 1)
            # threshold line
            th_y = py0 + plot_h - int(CONFIG["ear_threshold"] / 0.5 * plot_h)
            cv2.line(frame, (px0, th_y), (px0 + plot_w, th_y), (0, 80, 255), 1)
            put_text(frame, "EAR", (px0 + 2, py0 + 12), 0.38, (180, 180, 180))

        cv2.imshow("Eye Blink Detection", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        elif key == ord("r"):
            total_blinks = 0
            blink_times.clear()
            ear_history.clear()
            log.info("Counter reset by user.")

    # ── Cleanup ──────────────────────────────────────────
    elapsed_total = time.time() - session_start
    logger.write(elapsed_total, total_blinks,
                 blink_rate if 'blink_rate' in dir() else 0,
                 0, 0, "SESSION_END")
    logger.close()
    cap.release()
    cv2.destroyAllWindows()

    log.info("=" * 50)
    log.info("SESSION SUMMARY")
    log.info(f"  Duration       : {time.strftime('%M:%S', time.gmtime(elapsed_total))}")
    log.info(f"  Total blinks   : {total_blinks}")
    log.info(f"  Avg blink rate : {(total_blinks / elapsed_total * 60):.1f} / min")
    log.info(f"  CSV log saved  : {CSV_PATH}")
    log.info("=" * 50)


if __name__ == "__main__":
    main()
