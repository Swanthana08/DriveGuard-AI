"""Real-time drowsiness and distraction detection.

Run a standalone OpenCV window:   python -m src.drowsiness_detection
Keys: q or Esc = quit,  c = calibrate neutral head position.

Signals: eye state (CNN and/or EAR), yawning (MAR), head pose (looking away/down).
An alert is raised only after a condition lasts longer than its threshold, and each
alert category has a cooldown, so one closed-eye frame never triggers an alarm.
These rules are heuristics for an educational prototype, not a validated safety system.
"""
import argparse
import csv
import os
import time
from collections import deque
from datetime import datetime

import cv2
import numpy as np

from config import settings
from src.alerts import AlertManager
from src.face_detection import (LEFT_EYE, RIGHT_EYE, FaceLandmarker, crop_eye, eye_aspect_ratio,
                                head_pose, mouth_aspect_ratio)
from src.preprocessing import preprocess_eye

CALIBRATION_FRAMES = 20     # frames used to learn the neutral head pose
EVENT_COLUMNS = ["timestamp", "category", "duration_s", "alert_count", "eye_mode", "model"]


# ---------------------------------------------------------------- helpers
def load_eye_model(model_name: str):
    """Load a trained .keras model, or return None if the file does not exist."""
    path = settings.MODEL_PATHS.get(model_name)
    if path is None or not path.exists():
        return None
    from tensorflow import keras
    return keras.models.load_model(path, compile=False)


def available_models() -> list:
    return [name for name, path in settings.MODEL_PATHS.items() if path.exists()]


def open_camera(index: int = settings.CAMERA_INDEX):
    """Open the webcam with clear errors. Caller must call cap.release()."""
    backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if os.name == "nt" else [cv2.CAP_ANY]
    for backend in backends:
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, settings.FRAME_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, settings.FRAME_HEIGHT)
            return cap
        cap.release()
    raise RuntimeError(
        f"Could not open webcam {index}. Close other apps using the camera (Zoom, Teams, "
        "Camera app), check Windows Settings > Privacy > Camera permissions, or try another "
        "camera index.")


class EventLogger:
    """Appends incidents to outputs/event_logs/events.csv."""

    def __init__(self, path=settings.EVENT_LOG_PATH):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            with open(path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(EVENT_COLUMNS)

    def log(self, category, duration, alerts, eye_mode, model):
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), category,
                                    round(float(duration), 2), int(alerts), eye_mode, model])


class EpisodeTracker:
    """Tracks one continuous condition, e.g. 'eyes closed'."""

    def __init__(self):
        self.start = None
        self.alerts = 0

    def update(self, active: bool, now: float):
        """Return (current_duration, ended) where ended = (duration, alerts) once it stops."""
        ended = None
        if active:
            if self.start is None:
                self.start, self.alerts = now, 0
        elif self.start is not None:
            ended = (now - self.start, self.alerts)
            self.start, self.alerts = None, 0
        return (0.0 if self.start is None else now - self.start), ended


# ---------------------------------------------------------------- detector
class DrowsinessDetector:
    def __init__(self, cfg: dict = None, model=None, logger: EventLogger = None,
                 landmarker: FaceLandmarker = None, alert_manager: AlertManager = None):
        self.cfg = settings.default_config()
        if cfg:
            self.cfg.update(cfg)
        self.model = model
        self.warning = ""
        if self.cfg["eye_mode"] in ("CNN", "Hybrid") and self.model is None:
            self.warning = ("No trained model found - using EAR (landmark) eye detection. "
                            "Train a model with: python train_models.py")
            self.cfg["eye_mode"] = "EAR"
        self.landmarker = landmarker or FaceLandmarker()
        self.alerts = alert_manager or AlertManager(self.cfg["sound_enabled"])
        self.logger = logger
        self._eye_hist = deque(maxlen=self.cfg["smoothing_window"])
        self._mouth_hist = deque(maxlen=self.cfg["smoothing_window"])
        self._away_hist = deque(maxlen=self.cfg["smoothing_window"])
        self.eye_ep, self.mouth_ep, self.away_ep = EpisodeTracker(), EpisodeTracker(), EpisodeTracker()
        self.yawn_times = []
        self._yawn_counted = False
        self.baseline = None                # neutral (pitch, yaw); None = still calibrating
        self._calib_buf = []
        self._last_pose = None
        self._prev_t = time.perf_counter()
        self.fps = 0.0

    # --- configuration ---------------------------------------------------
    def update_config(self, cfg: dict) -> None:
        self.cfg.update(cfg)
        if self.cfg["eye_mode"] in ("CNN", "Hybrid") and self.model is None:
            self.cfg["eye_mode"] = "EAR"
        if self._eye_hist.maxlen != self.cfg["smoothing_window"]:
            n = self.cfg["smoothing_window"]
            self._eye_hist = deque(self._eye_hist, maxlen=n)
            self._mouth_hist = deque(self._mouth_hist, maxlen=n)
            self._away_hist = deque(self._away_hist, maxlen=n)

    def calibrate(self) -> None:
        """Re-learn the 'looking straight ahead' pose from the next few frames.

        This also runs automatically at start-up, because the generic 3D face model
        used for head pose has a small built-in offset that differs per person/camera."""
        self.baseline = None
        self._calib_buf = []

    # --- internals ---------------------------------------------------------
    def _log(self, category, duration, alerts):
        if self.logger:
            self.logger.log(category, duration, alerts, self.cfg["eye_mode"], self.cfg["model_name"])

    def _predict_open(self, crops):
        batch = np.stack([preprocess_eye(c) for c in crops])
        return self.model(batch, training=False).numpy().ravel()

    @staticmethod
    def _majority(hist) -> bool:
        return len(hist) > 0 and sum(hist) > len(hist) / 2

    # --- main entry ----------------------------------------------------------
    def process_frame(self, frame_bgr: np.ndarray):
        """Analyse one frame. Returns (annotated_frame, state_dict)."""
        cfg, now = self.cfg, time.monotonic()
        t = time.perf_counter()
        self.fps = 0.9 * self.fps + 0.1 * (1.0 / max(t - self._prev_t, 1e-6))
        self._prev_t = t
        h, w = frame_bgr.shape[:2]
        triggered = []

        state = {"face_found": False, "eye_state": "Unknown", "p_open": None, "ear": None,
                 "mar": None, "mouth_open": False, "yawn_count": len(self.yawn_times),
                 "pitch": None, "yaw": None, "head_status": "No face detected",
                 "closure_seconds": 0.0, "distraction_seconds": 0.0, "status": "Alert",
                 "alerts": triggered, "fps": self.fps, "boxes": [], "warning": self.warning}

        pts = self.landmarker.detect(frame_bgr)
        eye_closed_raw = False
        mouth_open_raw = False
        away_raw = True                         # no face => driver is not watching the road

        if pts is not None:
            state["face_found"] = True
            ear = (eye_aspect_ratio(pts, LEFT_EYE) + eye_aspect_ratio(pts, RIGHT_EYE)) / 2
            mar = mouth_aspect_ratio(pts)
            state["ear"], state["mar"] = ear, mar

            ear_closed = ear < cfg["ear_threshold"]
            cnn_closed = None
            if cfg["eye_mode"] in ("CNN", "Hybrid") and self.model is not None:
                crops, boxes = [], []
                for idx in (LEFT_EYE, RIGHT_EYE):
                    crop, box = crop_eye(frame_bgr, pts, idx)
                    if crop is not None:
                        crops.append(crop)
                        boxes.append(box)
                state["boxes"] = boxes
                if crops:
                    p_open = float(np.mean(self._predict_open(crops)))
                    state["p_open"] = p_open
                    cnn_closed = p_open < cfg["cnn_open_threshold"]
            else:
                for idx in (LEFT_EYE, RIGHT_EYE):
                    _, box = crop_eye(frame_bgr, pts, idx)
                    if box:
                        state["boxes"].append(box)

            if cfg["eye_mode"] == "EAR":
                eye_closed_raw = ear_closed
            elif cfg["eye_mode"] == "CNN":
                eye_closed_raw = bool(cnn_closed)
            else:                                # Hybrid: both must agree
                eye_closed_raw = bool(cnn_closed) and ear_closed

            mouth_open_raw = mar > cfg["yawn_mar_threshold"]

            pose = head_pose(pts, w, h)
            if pose is not None:
                self._last_pose = pose
                if self.baseline is None:                  # learning the neutral pose
                    self._calib_buf.append(pose)
                    if len(self._calib_buf) >= CALIBRATION_FRAMES:
                        arr = np.array(self._calib_buf)
                        self.baseline = (float(np.median(arr[:, 0])), float(np.median(arr[:, 1])))
                        self._calib_buf = []
                    away_raw = False
                    state["head_status"] = "Calibrating - look straight ahead"
                else:
                    pitch, yaw = pose[0] - self.baseline[0], pose[1] - self.baseline[1]
                    state["pitch"], state["yaw"] = pitch, yaw
                    looking_down = pitch > cfg["pitch_limit_deg"]
                    looking_away = abs(yaw) > cfg["yaw_limit_deg"]
                    away_raw = looking_down or looking_away
                    state["head_status"] = ("Looking down" if looking_down else
                                            "Looking away" if looking_away else "Facing road")
            else:
                away_raw = False
                state["head_status"] = "Pose unavailable"

        # ---- temporal smoothing (majority vote over the last few frames)
        self._eye_hist.append(eye_closed_raw)
        self._mouth_hist.append(mouth_open_raw)
        self._away_hist.append(away_raw)
        eye_closed = self._majority(self._eye_hist)
        mouth_open = self._majority(self._mouth_hist)
        away = self._majority(self._away_hist)
        if pts is not None:
            state["eye_state"] = "Closed" if eye_closed else "Open"
        state["mouth_open"] = mouth_open

        # ---- prolonged eye closure
        closure, ended = self.eye_ep.update(eye_closed, now)
        state["closure_seconds"] = closure
        prolonged_closure = closure >= cfg["eye_closed_seconds"]
        if prolonged_closure and self.alerts.trigger("eye", cfg["alert_cooldown_seconds"]):
            self.eye_ep.alerts += 1
            triggered.append("Prolonged eye closure")
        if ended and ended[0] >= cfg["eye_closed_seconds"]:
            self._log("Prolonged Eye Closure", ended[0], ended[1])

        # ---- yawning (mouth wide open for a sustained time)
        open_for, _ = self.mouth_ep.update(mouth_open, now)
        if mouth_open and open_for >= cfg["yawn_min_seconds"] and not self._yawn_counted:
            self.yawn_times.append(now)
            self._yawn_counted = True
        if not mouth_open:
            self._yawn_counted = False
        self.yawn_times = [x for x in self.yawn_times if now - x <= cfg["yawn_window_seconds"]]
        state["yawn_count"] = len(self.yawn_times)
        repeated_yawning = len(self.yawn_times) >= cfg["yawns_for_alert"]
        if repeated_yawning:
            span = self.yawn_times[-1] - self.yawn_times[0]
            fired = self.alerts.trigger("yawn", cfg["alert_cooldown_seconds"])
            if fired:
                triggered.append("Repeated yawning")
            self._log("Repeated Yawning", span, 1 if fired else 0)
            self.yawn_times = []
            state["yawn_count"] = 0

        # ---- distraction (looking away / down, or face not visible)
        away_for, ended_away = self.away_ep.update(away, now)
        state["distraction_seconds"] = away_for
        prolonged_away = away_for >= cfg["distraction_seconds"]
        if prolonged_away and self.alerts.trigger("distraction", cfg["alert_cooldown_seconds"]):
            self.away_ep.alerts += 1
            triggered.append("Prolonged distraction")
        if ended_away and ended_away[0] >= cfg["distraction_seconds"]:
            self._log("Distraction", ended_away[0], ended_away[1])

        # ---- combined status
        nodding = (eye_closed and state["head_status"] == "Looking down"
                   and closure >= 0.5 * cfg["eye_closed_seconds"])
        if prolonged_closure or repeated_yawning or nodding:
            state["status"] = "Potential drowsiness"
        elif prolonged_away:
            state["status"] = "Distracted"
        elif pts is None:
            state["status"] = "No face detected"

        return self.draw(frame_bgr.copy(), state), state

    # --- drawing ---------------------------------------------------------------
    def draw(self, frame, state):
        closed = state["eye_state"] == "Closed"
        for (x1, y1, x2, y2) in state["boxes"]:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255) if closed else (0, 200, 0), 2)
        colors = {"Alert": (0, 170, 0), "No face detected": (0, 140, 255),
                  "Distracted": (0, 140, 255), "Potential drowsiness": (0, 0, 220)}
        color = colors.get(state["status"], (0, 170, 0))
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 34), color, -1)
        cv2.putText(frame, f"STATUS: {state['status']}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2)
        lines = [f"Eyes: {state['eye_state']}  closed for {state['closure_seconds']:.1f}s",
                 f"Yawns (window): {state['yawn_count']}   mouth open: {state['mouth_open']}",
                 f"Head: {state['head_status']}",
                 f"FPS: {state['fps']:.0f}   mode: {self.cfg['eye_mode']}"]
        if state["ear"] is not None:
            lines.insert(1, f"EAR {state['ear']:.2f}   MAR {state['mar']:.2f}" +
                         (f"   P(open) {state['p_open']:.2f}" if state["p_open"] is not None else ""))
        for i, text in enumerate(lines):
            cv2.putText(frame, text, (10, 58 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                        (255, 255, 255), 3)
            cv2.putText(frame, text, (10, 58 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                        (20, 20, 20), 1)
        if state["alerts"]:
            cv2.putText(frame, "ALERT: " + ", ".join(state["alerts"]), (10, frame.shape[0] - 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        return frame

    # --- shutdown --------------------------------------------------------------
    def finish(self) -> None:
        """Log episodes that were still running when monitoring stopped."""
        now = time.monotonic()
        for tracker, name, key in ((self.eye_ep, "Prolonged Eye Closure", "eye_closed_seconds"),
                                   (self.away_ep, "Distraction", "distraction_seconds")):
            _, ended = tracker.update(False, now)
            if ended and ended[0] >= self.cfg[key]:
                self._log(name, ended[0], ended[1])

    def close(self) -> None:
        self.finish()
        self.landmarker.close()
        self.alerts.close()


# ---------------------------------------------------------------- standalone app
def run_webcam(model_name: str, eye_mode: str, camera: int) -> None:
    cfg = {"model_name": model_name, "eye_mode": eye_mode}
    detector = DrowsinessDetector(cfg, model=load_eye_model(model_name), logger=EventLogger())
    if detector.warning:
        print("NOTE:", detector.warning)
    try:
        cap = open_camera(camera)
    except RuntimeError as exc:
        detector.close()
        raise SystemExit(f"ERROR: {exc}")
    print("Monitoring started. Press q or Esc to quit, c to calibrate head position.")
    failures = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                failures += 1
                if failures > 30:
                    print("ERROR: the webcam stopped returning frames.")
                    break
                continue
            failures = 0
            annotated, _ = detector.process_frame(frame)
            cv2.imshow("DriveGuard AI (q = quit, c = calibrate)", annotated)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("c"):
                detector.calibrate()
    finally:
        cap.release()
        cv2.destroyAllWindows()
        detector.close()
        print(f"Stopped. Incidents are in {settings.EVENT_LOG_PATH}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="DriveGuard AI webcam monitor")
    ap.add_argument("--model", default="Custom CNN", choices=list(settings.MODEL_PATHS))
    ap.add_argument("--mode", default="CNN", choices=["CNN", "EAR", "Hybrid"])
    ap.add_argument("--camera", type=int, default=settings.CAMERA_INDEX)
    a = ap.parse_args()
    run_webcam(a.model, a.mode, a.camera)
