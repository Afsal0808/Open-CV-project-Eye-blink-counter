# config.py — tweak these without touching blink_detector.py

CONFIG = {
    # ── Model ───────────────────────────────────────────
    "landmark_model": "shape_predictor_68_face_landmarks.dat",

    # ── Detection tuning ────────────────────────────────
    # EAR value below which the eye is considered closed.
    # Typical range: 0.20–0.30. Lower = less sensitive.
    "ear_threshold": 0.28,

    # Minimum consecutive frames the EAR must be below threshold
    # to register as one blink. Increase to ignore fast flickers.
    "consec_frames_min": 2,

    # ── Health alerts ────────────────────────────────────
    # Blinks per minute below this value → drowsiness warning
    "drowsiness_blink_rate_low": 10,
    # Blinks per minute above this value → eye strain warning
    "eye_strain_blink_rate_high": 25,
    # Seconds since last blink before a reminder is shown
    "no_blink_alert_sec": 10,

    # ── Camera ───────────────────────────────────────────
    "camera_index": 0,
    "frame_width": 1280,
    "frame_height": 720,

    # ── Display ──────────────────────────────────────────
    "hud_color":    (0, 255, 180),   # BGR cyan-green
    "alert_color":  (0, 80, 255),    # BGR red-orange
    "normal_color": (180, 255, 100),

    # ── Logging ──────────────────────────────────────────
    "log_dir": "logs",
    # Write a CSV row every N seconds
    "log_interval_sec": 5,
}
