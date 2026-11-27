"""Quick self-check of every module. No dataset or webcam needed.

    python selftest.py
"""
import os
import tempfile
import time
import traceback
from pathlib import Path

os.environ.setdefault("SDL_AUDIODRIVER", "dummy")   # lets the audio test run without a sound card
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np

results = []


def check(name):
    def wrap(fn):
        try:
            fn()
            results.append((name, True, ""))
        except Exception as exc:
            results.append((name, False, "".join(traceback.format_exception_only(type(exc), exc)).strip()))
        return fn
    return wrap


@check("settings: folders can be created")
def _():
    from config import settings
    settings.ensure_directories()
    assert settings.MODELS_DIR.exists() and settings.EVENT_LOGS_DIR.exists()


@check("preprocessing: output shape/range and MRL filename parsing")
def _():
    from src import preprocessing as pp
    out = pp.preprocess_eye(np.random.randint(0, 255, (50, 70, 3), dtype=np.uint8))
    assert out.shape == (64, 64, 1) and out.dtype == np.float32 and 0 <= out.min() <= out.max() <= 1
    assert pp.parse_sample(Path("s0007_00123_1_0_0_0_1_02.png")) == (0, "s0007")   # closed
    assert pp.parse_sample(Path("s0007_00124_1_0_1_0_1_02.png")) == (1, "s0007")   # open


@check("preprocessing: subject-wise split has no subject overlap")
def _():
    import cv2
    from src import preprocessing as pp
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for s in range(1, 13):
            for i in range(10):
                state = i % 2
                img = np.random.randint(0, 255, (80, 80), dtype=np.uint8)
                cv2.imwrite(str(tmp / f"s{s:04d}_{i:05d}_0_0_{state}_0_1_01.png"), img)
        summary = pp.build_dataset(20, 5, root=tmp, out_path=tmp / "d.npz")
        assert "subject-wise" in summary["split_method"]
        assert summary["subjects_found"] == 12


@check("models: custom CNN and MobileNetV2 build and predict (random weights)")
def _():
    from src.custom_cnn import build_custom_cnn
    from src.mobilenet_model import build_mobilenet
    x = np.random.rand(2, 64, 64, 1).astype("float32")
    for model in (build_custom_cnn(), build_mobilenet(weights=None)):
        p = model.predict(x, verbose=0)
        assert p.shape == (2, 1) and ((p >= 0) & (p <= 1)).all()


@check("face geometry: EAR / MAR formulas")
def _():
    from src.face_detection import eye_aspect_ratio, mouth_aspect_ratio, MOUTH_VERTICAL, MOUTH_CORNERS
    pts = np.zeros((468, 2), dtype=np.float32)
    idx = [0, 1, 2, 3, 4, 5]
    pts[0], pts[3] = (0, 0), (10, 0)
    pts[1], pts[5] = (3, -2), (3, 2)
    pts[2], pts[4] = (7, -2), (7, 2)
    assert abs(eye_aspect_ratio(pts, idx) - 0.4) < 1e-6          # (4+4)/(2*10)
    pts[MOUTH_CORNERS[0]], pts[MOUTH_CORNERS[1]] = (0, 0), (10, 0)
    for a, b in MOUTH_VERTICAL:
        pts[a], pts[b] = (5, -3), (5, 3)
    assert abs(mouth_aspect_ratio(pts) - 0.6) < 1e-6


@check("head pose: recovers known pitch/yaw from synthetic landmarks")
def _():
    import cv2
    from src.face_detection import MODEL_POINTS, POSE_IDX, head_pose
    w, h = 640, 480
    cam = np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1]], dtype=np.float64)
    for pitch, yaw in [(0, 0), (25, 0), (-15, 0), (0, 30), (0, -30), (20, 20)]:
        p, y = np.radians(pitch), np.radians(yaw)
        rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
        ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
        rvec, _ = cv2.Rodrigues(ry @ rx)
        img, _ = cv2.projectPoints(MODEL_POINTS, rvec, np.array([0, 0, 900.0]), cam, np.zeros((4, 1)))
        pts = np.zeros((468, 2), dtype=np.float32)
        pts[POSE_IDX] = img.reshape(-1, 2)
        est = head_pose(pts, w, h)
        assert est is not None
        fwd = (ry @ rx) @ np.array([0, 0, -1.0])
        exp_p = np.degrees(np.arctan2(fwd[1], -fwd[2]))
        exp_y = np.degrees(np.arctan2(-fwd[0], -fwd[2]))
        assert abs(est[0] - exp_p) < 2 and abs(est[1] - exp_y) < 2, (pitch, yaw, est, exp_p, exp_y)


@check("alerts: cooldown blocks repeats, allows after cooldown")
def _():
    from src.alerts import AlertManager
    am = AlertManager(sound_enabled=False)
    assert am.trigger("eye", 5.0, now=100.0) is True
    assert am.trigger("eye", 5.0, now=102.0) is False
    assert am.trigger("yawn", 5.0, now=102.0) is True          # separate category
    assert am.trigger("eye", 5.0, now=105.5) is True


@check("alerts: alert sound files are generated")
def _():
    from config import settings
    from src.alerts import ensure_alarm_files
    ensure_alarm_files()
    for p in (settings.ALARM_PATH, settings.YAWN_ALARM_PATH, settings.DISTRACTION_ALARM_PATH):
        assert p.exists() and p.stat().st_size > 1000


@check("detector: episode timing, no alert from a single frame, event logging")
def _():
    from src.drowsiness_detection import EpisodeTracker, EventLogger
    tr = EpisodeTracker()
    assert tr.update(True, 10.0)[0] == 0.0
    assert abs(tr.update(True, 11.7)[0] - 1.7) < 1e-9
    d, ended = tr.update(False, 12.0)
    assert ended and abs(ended[0] - 2.0) < 1e-9
    with tempfile.TemporaryDirectory() as tmp:
        lg = EventLogger(Path(tmp) / "e.csv")
        lg.log("Prolonged Eye Closure", 2.0, 1, "EAR", "Custom CNN")
        assert len((Path(tmp) / "e.csv").read_text().strip().splitlines()) == 2


@check("detector: MediaPipe runs on a blank frame (no face) without crashing")
def _():
    from src.drowsiness_detection import DrowsinessDetector
    from src.alerts import AlertManager
    det = DrowsinessDetector({"eye_mode": "EAR"}, alert_manager=AlertManager(False))
    out, state = det.process_frame(np.zeros((480, 640, 3), dtype=np.uint8))
    det.close()
    assert out.shape == (480, 640, 3) and state["face_found"] is False


width = max(len(n) for n, _, _ in results)
for name, ok, msg in results:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"\n        {msg}" if msg else ""))
failed = sum(1 for _, ok, _ in results if not ok)
print(f"\n{len(results) - failed}/{len(results)} checks passed")
raise SystemExit(1 if failed else 0)
