from __future__ import annotations

from abc import ABC, abstractmethod
import cv2
import numpy as np

from vision_scrub.schemas import Detection


def clamp_bbox(
    bbox: tuple[int, int, int, int], img_w: int, img_h: int
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(img_w - 1, int(round(x1))))
    y1 = max(0, min(img_h - 1, int(round(y1))))
    x2 = max(x1 + 1, min(img_w, int(round(x2))))
    y2 = max(y1 + 1, min(img_h, int(round(y2))))
    return (x1, y1, x2, y2)


def expand_bbox(
    bbox: tuple[int, int, int, int],
    img_w: int,
    img_h: int,
    scale: float = 1.5,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    w = (x2 - x1) * scale
    h = (y2 - y1) * scale
    return clamp_bbox((int(cx - w / 2), int(cy - h / 2), int(cx + w / 2), int(cy + h / 2)), img_w, img_h)


class BaseAnchorDetector(ABC):
    """Base interface for spatial anchor detectors."""

    @abstractmethod
    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        """Return detections in native frame pixel coordinates."""

    def close(self) -> None:
        """Release any underlying model resources."""


class FullFrameAnchorDetector(BaseAnchorDetector):
    """Fallback anchor returning the full native frame."""

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        h, w = frame_bgr.shape[:2]
        return [
            Detection(
                bbox=(0, 0, w, h),
                context_bbox=(0, 0, w, h),
                score=1.0,
                label="full_frame",
            )
        ]


class ColorBlobAnchorDetector(BaseAnchorDetector):
    """Deterministic HSV saturated-blob detector for smoke tests and colored markers."""

    def __init__(self, min_area: int = 120, min_saturation: int = 100, min_value: int = 80) -> None:
        self.min_area = min_area
        self.min_saturation = min_saturation
        self.min_value = min_value

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        h, w = frame_bgr.shape[:2]
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(
            hsv,
            np.array([0, self.min_saturation, self.min_value], dtype=np.uint8),
            np.array([179, 255, 255], dtype=np.uint8),
        )
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections: list[Detection] = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.min_area:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            bbox = expand_bbox((x, y, x + bw, y + bh), w, h, scale=1.2)
            ctx = expand_bbox((x, y, x + bw, y + bh), w, h, scale=2.5)
            detections.append(
                Detection(
                    bbox=bbox,
                    context_bbox=ctx,
                    score=min(1.0, float(area) / 2500.0),
                    label="color_blob",
                )
            )
        detections.sort(key=lambda d: d.score, reverse=True)
        return detections
