from __future__ import annotations

import logging
from pathlib import Path
import urllib.request

import cv2
import numpy as np

from vision_scrub.anchors.base import BaseAnchorDetector, clamp_bbox, expand_bbox
from vision_scrub.schemas import Detection

logger = logging.getLogger(__name__)

# MediaPipe FaceMesh / FaceLandmarker indices covering the nose bridge, tip, and alae
_NOSE_LANDMARK_IDS = [1, 2, 4, 5, 6, 19, 45, 48, 64, 94, 97, 98, 115, 168, 195, 197, 220, 275, 278, 294, 326, 327, 344, 440]
# MediaPipe HandLandmarker fingertip + DIP + PIP indices (excludes wrist/palm base)
_FINGERTIP_LANDMARK_IDS = [2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15, 16, 18, 19, 20]

_FACE_TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
_HAND_TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)


def _normalize_hand_landmarks(landmarks: list[tuple[float, float, float]]) -> list[float]:
    """Normalize 21 3D hand landmarks relative to wrist (0) and hand scale."""
    pts = np.asarray(landmarks, dtype=np.float32)
    if pts.shape[0] == 0:
        return []
    origin = pts[0].copy()
    pts = pts - origin
    scale = float(np.max(np.linalg.norm(pts, axis=1)))
    if scale > 1e-6:
        pts = pts / scale
    return [float(v) for v in pts.reshape(-1)]


def _landmarks_to_bbox(
    landmarks: list[tuple[float, float, float]],
    indices: list[int] | None,
    img_w: int,
    img_h: int,
    pad_scale: float = 1.25,
) -> tuple[int, int, int, int]:
    subset = [landmarks[i] for i in indices if i < len(landmarks)] if indices else landmarks
    xs = [p[0] * img_w for p in subset]
    ys = [p[1] * img_h for p in subset]
    bbox = clamp_bbox((int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))), img_w, img_h)
    return expand_bbox(bbox, img_w, img_h, scale=pad_scale)


def _ensure_model_file(url: str, dest: Path) -> Path | None:
    if dest.exists() and dest.stat().st_size > 10_000:
        return dest
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Downloading MediaPipe task model to %s ...", dest)
        urllib.request.urlretrieve(url, dest)
        return dest
    except Exception as exc:
        logger.warning("Could not download MediaPipe model %s: %s", url, exc)
        return None


class MediaPipeAnchorDetector(BaseAnchorDetector):
    """MediaPipe face/nose/hand/fingertip anchor supporting both mp.solutions and mp.tasks APIs."""

    def __init__(
        self,
        anchor: str = "face",
        model_dir: str | Path = "cache/models",
        max_num: int = 4,
        min_confidence: float = 0.4,
    ) -> None:
        if anchor not in {"face", "face_nose", "hands", "hands_fingertips"}:
            raise ValueError(f"Unsupported MediaPipe anchor: {anchor}")
        self.anchor = anchor
        self.is_face = anchor.startswith("face")
        self.model_dir = Path(model_dir)
        self.max_num = max_num
        self.min_confidence = min_confidence

        self._backend: str = "uninitialized"
        self._mp_module = None
        self._solutions_model = None
        self._tasks_model = None
        self._haar_cascade = None
        self._init_backend()

    def _init_backend(self) -> None:
        try:
            import mediapipe as mp

            self._mp_module = mp
        except ImportError:
            logger.warning("mediapipe not installed; falling back to OpenCV Haar cascade for faces.")
            self._init_haar_fallback()
            return

        if hasattr(self._mp_module, "solutions"):
            if self.is_face:
                self._solutions_model = self._mp_module.solutions.face_mesh.FaceMesh(
                    static_image_mode=True,
                    max_num_faces=self.max_num,
                    refine_landmarks=False,
                    min_detection_confidence=self.min_confidence,
                )
            else:
                self._solutions_model = self._mp_module.solutions.hands.Hands(
                    static_image_mode=True,
                    max_num_hands=self.max_num,
                    min_detection_confidence=self.min_confidence,
                )
            self._backend = "solutions"
            return

        # MediaPipe >= 0.10.30 Tasks API
        try:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            if self.is_face:
                model_path = _ensure_model_file(
                    _FACE_TASK_URL, self.model_dir / "face_landmarker.task"
                )
                if model_path is None:
                    self._init_haar_fallback()
                    return
                options = vision.FaceLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
                    num_faces=self.max_num,
                    min_face_detection_confidence=self.min_confidence,
                )
                self._tasks_model = vision.FaceLandmarker.create_from_options(options)
            else:
                model_path = _ensure_model_file(
                    _HAND_TASK_URL, self.model_dir / "hand_landmarker.task"
                )
                if model_path is None:
                    self._backend = "unavailable"
                    return
                options = vision.HandLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
                    num_hands=self.max_num,
                    min_hand_detection_confidence=self.min_confidence,
                )
                self._tasks_model = vision.HandLandmarker.create_from_options(options)
            self._backend = "tasks"
        except Exception as exc:
            logger.warning("Failed to initialize MediaPipe Tasks backend: %s", exc)
            if self.is_face:
                self._init_haar_fallback()
            else:
                self._backend = "unavailable"

    def _init_haar_fallback(self) -> None:
        if self.is_face and hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
            cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
            if cascade_path.exists():
                self._haar_cascade = cv2.CascadeClassifier(str(cascade_path))
                self._backend = "haar"
                return
        logger.warning(
            "No offline face fallback available (MediaPipe task model missing and "
            "OpenCV CascadeClassifier unavailable in this cv2 build). "
            "Ensure internet access once to download MediaPipe .task models into %s.",
            self.model_dir,
        )
        self._backend = "unavailable"

    def _landmarks_to_detection(
        self, pts: list[tuple[float, float, float]], img_w: int, img_h: int
    ) -> Detection:
        if self.anchor == "face_nose":
            bbox = _landmarks_to_bbox(pts, _NOSE_LANDMARK_IDS, img_w, img_h, pad_scale=1.35)
            face_bbox = _landmarks_to_bbox(pts, None, img_w, img_h, pad_scale=1.5)
            return Detection(bbox=bbox, context_bbox=face_bbox, score=0.95, label="face_nose")
        if self.anchor == "face":
            bbox = _landmarks_to_bbox(pts, None, img_w, img_h, pad_scale=1.2)
            ctx = _landmarks_to_bbox(pts, None, img_w, img_h, pad_scale=1.8)
            return Detection(bbox=bbox, context_bbox=ctx, score=0.95, label="face")
        if self.anchor == "hands_fingertips":
            bbox = _landmarks_to_bbox(pts, _FINGERTIP_LANDMARK_IDS, img_w, img_h, pad_scale=1.25)
            ctx = _landmarks_to_bbox(pts, None, img_w, img_h, pad_scale=1.6)
            return Detection(
                bbox=bbox,
                context_bbox=ctx,
                score=0.95,
                label="hands_fingertips",
                landmarks=_normalize_hand_landmarks(pts),
            )
        # "hands"
        bbox = _landmarks_to_bbox(pts, None, img_w, img_h, pad_scale=1.2)
        ctx = _landmarks_to_bbox(pts, None, img_w, img_h, pad_scale=1.75)
        return Detection(
            bbox=bbox,
            context_bbox=ctx,
            score=0.95,
            label="hands",
            landmarks=_normalize_hand_landmarks(pts),
        )

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        h, w = frame_bgr.shape[:2]
        if self._backend == "solutions" and self._solutions_model is not None:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            res = self._solutions_model.process(rgb)
            landmarks_attr = "multi_face_landmarks" if self.is_face else "multi_hand_landmarks"
            items = getattr(res, landmarks_attr, None) or []
            return [
                self._landmarks_to_detection(
                    [(lm.x, lm.y, lm.z) for lm in item.landmark], w, h
                )
                for item in items
            ]

        if self._backend == "tasks" and self._tasks_model is not None:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            mp_image = self._mp_module.Image(
                image_format=self._mp_module.ImageFormat.SRGB, data=rgb
            )
            res = self._tasks_model.detect(mp_image)
            items = res.face_landmarks if self.is_face else res.hand_landmarks
            return [
                self._landmarks_to_detection([(lm.x, lm.y, lm.z) for lm in item], w, h)
                for item in (items or [])
            ]

        if self._backend == "haar" and self._haar_cascade is not None:
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            faces = self._haar_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
            detections: list[Detection] = []
            for x, y, fw, fh in faces:
                face_bbox = clamp_bbox((x, y, x + fw, y + fh), w, h)
                if self.anchor == "face_nose":
                    nx1 = int(x + fw * 0.30)
                    ny1 = int(y + fh * 0.35)
                    nx2 = int(x + fw * 0.70)
                    ny2 = int(y + fh * 0.72)
                    bbox = clamp_bbox((nx1, ny1, nx2, ny2), w, h)
                    ctx = expand_bbox(face_bbox, w, h, scale=1.5)
                else:
                    bbox = expand_bbox(face_bbox, w, h, scale=1.15)
                    ctx = expand_bbox(face_bbox, w, h, scale=1.7)
                detections.append(Detection(bbox=bbox, context_bbox=ctx, score=0.75, label=self.anchor))
            return detections

        return []

    def close(self) -> None:
        if self._solutions_model is not None:
            self._solutions_model.close()
            self._solutions_model = None
        if self._tasks_model is not None:
            self._tasks_model.close()
            self._tasks_model = None
