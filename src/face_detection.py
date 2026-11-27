"""MediaPipe face landmarks plus the geometry used for drowsiness signals.

Everything works on a landmark array of shape (468, 2) in PIXEL coordinates.
The camera frame is NOT mirrored, so "image-left" is the left side of the frame.
"""
import math

import cv2
import numpy as np

# Landmark indices of MediaPipe Face Mesh (6 points per eye: corner, 2 upper, corner, 2 lower)
RIGHT_EYE = [33, 160, 158, 133, 153, 144]    # subject's right eye (image-left)
LEFT_EYE = [362, 385, 387, 263, 373, 380]    # subject's left eye (image-right)
MOUTH_VERTICAL = [(81, 178), (13, 14), (311, 402)]
MOUTH_CORNERS = (78, 308)
POSE_IDX = [1, 152, 33, 263, 61, 291]        # nose tip, chin, eye corners, mouth corners

# Generic 3D face model in a camera-like frame (x right, y down, z forward), arbitrary units.
MODEL_POINTS = np.array([
    (0.0, 0.0, 0.0),         # nose tip
    (0.0, 330.0, 65.0),      # chin
    (-225.0, -170.0, 135.0), # eye corner, image-left
    (225.0, -170.0, 135.0),  # eye corner, image-right
    (-150.0, 150.0, 125.0),  # mouth corner, image-left
    (150.0, 150.0, 125.0),   # mouth corner, image-right
], dtype=np.float64)


class FaceLandmarker:
    """Thin wrapper around MediaPipe FaceMesh (detects the face AND its 468 landmarks)."""

    def __init__(self):
        import mediapipe as mp
        self._mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False, max_num_faces=1, refine_landmarks=False,
            min_detection_confidence=0.5, min_tracking_confidence=0.5)

    def detect(self, frame_bgr: np.ndarray):
        """Return (468, 2) float32 pixel landmarks, or None when no face is found."""
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)   # MediaPipe expects RGB
        rgb.flags.writeable = False
        result = self._mesh.process(rgb)
        if not result.multi_face_landmarks:
            return None
        pts = result.multi_face_landmarks[0].landmark
        return np.array([[p.x * w, p.y * h] for p in pts], dtype=np.float32)

    def close(self):
        self._mesh.close()


def _dist(a, b) -> float:
    return float(np.linalg.norm(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)))


def eye_aspect_ratio(pts: np.ndarray, idx) -> float:
    """EAR = (|p2-p6| + |p3-p5|) / (2*|p1-p4|). Small value => eye closed."""
    p1, p2, p3, p4, p5, p6 = (pts[i] for i in idx)
    horizontal = _dist(p1, p4)
    return (_dist(p2, p6) + _dist(p3, p5)) / (2.0 * horizontal) if horizontal > 1e-6 else 0.0


def mouth_aspect_ratio(pts: np.ndarray) -> float:
    """MAR = mean vertical lip gap / mouth width. Large value => mouth wide open."""
    width = _dist(pts[MOUTH_CORNERS[0]], pts[MOUTH_CORNERS[1]])
    if width < 1e-6:
        return 0.0
    gaps = [_dist(pts[a], pts[b]) for a, b in MOUTH_VERTICAL]
    return float(np.mean(gaps) / width)


def crop_eye(frame: np.ndarray, pts: np.ndarray, idx, scale: float = 1.7):
    """Crop a square region around one eye. Returns (crop, (x1, y1, x2, y2)) or (None, None)."""
    eye = pts[idx]
    center = eye.mean(axis=0)
    side = max(_dist(eye[0], eye[3]) * scale, 16.0)
    h, w = frame.shape[:2]
    x1, y1 = int(max(center[0] - side / 2, 0)), int(max(center[1] - side / 2, 0))
    x2, y2 = int(min(center[0] + side / 2, w)), int(min(center[1] + side / 2, h))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None, None
    return frame[y1:y2, x1:x2], (x1, y1, x2, y2)


def head_pose(pts: np.ndarray, frame_w: int, frame_h: int):
    """Estimate (pitch, yaw) in degrees with solvePnP, or None if it fails.

    pitch > 0  : head tilted DOWN       yaw > 0 : face turned toward image-left
    Computed from the direction the nose points, which avoids Euler-angle ambiguity.
    """
    image_points = pts[POSE_IDX].astype(np.float64)
    focal = float(frame_w)
    cam = np.array([[focal, 0, frame_w / 2], [0, focal, frame_h / 2], [0, 0, 1]], dtype=np.float64)
    ok, rvec, tvec = cv2.solvePnP(MODEL_POINTS, image_points, cam, np.zeros((4, 1)),
                                  flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok or tvec[2, 0] <= 0:
        return None
    rot, _ = cv2.Rodrigues(rvec)
    forward = rot @ np.array([0.0, 0.0, -1.0])        # where the nose points
    pitch = math.degrees(math.atan2(forward[1], -forward[2]))
    yaw = math.degrees(math.atan2(-forward[0], -forward[2]))
    return pitch, yaw
