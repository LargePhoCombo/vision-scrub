from __future__ import annotations

import logging

import cv2
import numpy as np
from PIL import Image

from vision_scrub.anchors.base import BaseAnchorDetector, clamp_bbox, expand_bbox
from vision_scrub.schemas import Detection

logger = logging.getLogger(__name__)


class GroundingDINOAnchorDetector(BaseAnchorDetector):
    """Pure-PyTorch HuggingFace Grounding DINO open-vocabulary anchor detector."""

    def __init__(
        self,
        prompt: str,
        model_id: str = "IDEA-Research/grounding-dino-tiny",
        device: str = "auto",
        box_threshold: float = 0.30,
        text_threshold: float = 0.25,
        max_detect_width: int = 1024,
    ) -> None:
        try:
            import torch
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        except ImportError as exc:
            raise RuntimeError(
                "Grounding DINO requires optional ML dependencies. "
                "Install with: uv sync --extra ml"
            ) from exc

        self._torch = torch
        self.prompt = prompt if prompt.strip().endswith(".") else f"{prompt.strip()}."
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.max_detect_width = max_detect_width

        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        logger.info("Loading %s on %s for prompt %r ...", model_id, self.device, self.prompt)
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            model_id, low_cpu_mem_usage=False
        ).to(self.device)
        self.model.eval()

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        h, w = frame_bgr.shape[:2]
        if w > self.max_detect_width:
            scale = self.max_detect_width / float(w)
            resized = cv2.resize(frame_bgr, (int(w * scale), int(h * scale)))
        else:
            scale = 1.0
            resized = frame_bgr

        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        inputs = self.processor(images=pil_img, text=self.prompt, return_tensors="pt").to(self.device)

        with self._torch.no_grad():
            outputs = self.model(**inputs)

        target_sizes = [(pil_img.height, pil_img.width)]
        try:
            results = self.processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                threshold=self.box_threshold,
                text_threshold=self.text_threshold,
                target_sizes=target_sizes,
            )[0]
        except TypeError:
            # Older transformers versions use box_threshold instead of threshold
            results = self.processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                box_threshold=self.box_threshold,
                text_threshold=self.text_threshold,
                target_sizes=target_sizes,
            )[0]

        detections: list[Detection] = []
        boxes = results.get("boxes", [])
        scores = results.get("scores", [])
        labels = results.get("labels", [])
        inv = 1.0 / scale
        for box, score, label in zip(boxes, scores, labels):
            x1, y1, x2, y2 = (float(c) * inv for c in box.tolist())
            bbox = expand_bbox(clamp_bbox((int(x1), int(y1), int(x2), int(y2)), w, h), w, h, scale=1.15)
            ctx = expand_bbox(bbox, w, h, scale=2.0)
            detections.append(
                Detection(
                    bbox=bbox,
                    context_bbox=ctx,
                    score=float(score),
                    label=str(label),
                )
            )
        detections.sort(key=lambda d: d.score, reverse=True)
        return detections
