from __future__ import annotations

from abc import ABC, abstractmethod
import logging
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from vision_scrub.schemas import Tracklet

logger = logging.getLogger(__name__)


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vec, axis=-1, keepdims=True)
    return vec / np.maximum(norm, 1e-8)


class BaseEmbedder(ABC):
    name: str = "base"

    @abstractmethod
    def embed_images(self, paths: list[str | Path]) -> np.ndarray:
        """Return L2-normalized float32 embeddings of shape (N, D)."""

    def embed_bgr_arrays(self, images_bgr: list[np.ndarray]) -> np.ndarray:
        """Optional fast path for in-memory crops (defaults to temp PIL conversion)."""
        raise NotImplementedError


class ColorHogEmbedder(BaseEmbedder):
    """Lightweight pure-OpenCV/NumPy embedder (HSV histogram + spatial grid + Sobel orientations).

    Used automatically when torch/transformers are not installed (e.g. fast CPU smoke tests).
    """

    name = "color_hog"

    def _featurize(self, img_bgr: np.ndarray) -> np.ndarray:
        resized = cv2.resize(img_bgr, (64, 64), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)

        # Global HSV histograms (hue weighted slightly higher for color traits like red nails)
        h_hist = cv2.calcHist([hsv], [0], None, [18], [0, 180]).flatten()
        s_hist = cv2.calcHist([hsv], [1], None, [8], [0, 256]).flatten()
        v_hist = cv2.calcHist([hsv], [2], None, [8], [0, 256]).flatten()
        h_hist = _l2_normalize(h_hist.astype(np.float32))
        s_hist = _l2_normalize(s_hist.astype(np.float32))
        v_hist = _l2_normalize(v_hist.astype(np.float32))

        # 2x2 spatial mean HSV (captures rough layout)
        grid_feats: list[float] = []
        for gy in range(2):
            for gx in range(2):
                cell = hsv[gy * 32 : (gy + 1) * 32, gx * 32 : (gx + 1) * 32]
                mean_hsv = cell.mean(axis=(0, 1)) / np.array([180.0, 255.0, 255.0], dtype=np.float32)
                grid_feats.extend(mean_hsv.tolist())
        grid_vec = _l2_normalize(np.asarray(grid_feats, dtype=np.float32))

        # Coarse gradient orientation histogram (captures edges/pose shape)
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
        orient_hist, _ = np.histogram(ang % 180.0, bins=9, range=(0.0, 180.0), weights=mag)
        orient_vec = _l2_normalize(orient_hist.astype(np.float32))

        feat = np.concatenate([h_hist * 1.4, s_hist * 0.8, v_hist * 0.6, grid_vec * 0.7, orient_vec * 0.9])
        return _l2_normalize(feat.astype(np.float32))

    def embed_images(self, paths: list[str | Path]) -> np.ndarray:
        arrays: list[np.ndarray] = []
        for p in paths:
            img = cv2.imread(str(p))
            if img is None:
                arrays.append(np.zeros((64, 64, 3), dtype=np.uint8))
            else:
                arrays.append(img)
        return self.embed_bgr_arrays(arrays)

    def embed_bgr_arrays(self, images_bgr: list[np.ndarray]) -> np.ndarray:
        if not images_bgr:
            return np.zeros((0, 55), dtype=np.float32)
        feats = [self._featurize(img) for img in images_bgr]
        return np.stack(feats, axis=0)


class DINOv2Embedder(BaseEmbedder):
    """Frozen HuggingFace DINOv2 vision encoder for fine-grained visual matching and Tier 2 classifiers."""

    def __init__(self, model_name: str = "facebook/dinov2-small", device: str = "auto", batch_size: int = 32) -> None:
        try:
            import torch
            from transformers import AutoImageProcessor, AutoModel
        except ImportError as exc:
            raise RuntimeError(
                "DINOv2 requires optional ML dependencies. Install with: uv sync --extra ml"
            ) from exc

        self._torch = torch
        self.name = model_name
        self.batch_size = batch_size
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device

        logger.info("Loading DINOv2 embedder %s on %s ...", model_name, self.device)
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(
            model_name, low_cpu_mem_usage=False
        ).to(self.device)
        self.model.eval()

    def _embed_pils(self, images: list[Image.Image]) -> np.ndarray:
        if not images:
            return np.zeros((0, 384), dtype=np.float32)
        chunks: list[np.ndarray] = []
        for i in range(0, len(images), self.batch_size):
            batch = images[i : i + self.batch_size]
            inputs = self.processor(images=batch, return_tensors="pt").to(self.device)
            with self._torch.no_grad():
                outputs = self.model(**inputs)
                cls = outputs.last_hidden_state[:, 0, :].float().cpu().numpy()
            chunks.append(_l2_normalize(cls))
        return np.concatenate(chunks, axis=0).astype(np.float32)

    def embed_images(self, paths: list[str | Path]) -> np.ndarray:
        pils = [Image.open(p).convert("RGB") for p in paths]
        return self._embed_pils(pils)

    def embed_bgr_arrays(self, images_bgr: list[np.ndarray]) -> np.ndarray:
        pils = [Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)) for arr in images_bgr]
        return self._embed_pils(pils)


def create_embedder(mode: str = "auto", dinov2_model: str = "facebook/dinov2-small") -> BaseEmbedder:
    """Create the best available embedder based on config mode."""
    if mode == "color_hog":
        return ColorHogEmbedder()
    if mode == "dinov2":
        return DINOv2Embedder(model_name=dinov2_model)
    # mode == "auto"
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401

        return DINOv2Embedder(model_name=dinov2_model)
    except ImportError:
        logger.info("torch/transformers not installed; using lightweight ColorHogEmbedder fallback.")
        return ColorHogEmbedder()


def extract_tracklet_feature(
    tracklet: Tracklet,
    embedder: BaseEmbedder,
    use_hand_landmarks: bool = True,
    temporal_mode: str = "static",
) -> np.ndarray:
    """Aggregate keyframe embeddings (+ optional hand landmarks) into one L2-normalized vector."""
    paths = [kf.crop_path for kf in tracklet.keyframes if Path(kf.crop_path).exists()]
    if not paths:
        raise ValueError(f"Tracklet {tracklet.tracklet_id} has no keyframe crops.")

    embs = embedder.embed_images(paths)
    mean_emb = _l2_normalize(embs.mean(axis=0))
    parts = [mean_emb]

    if temporal_mode == "dynamic":
        if embs.shape[0] > 1:
            std_emb = _l2_normalize(embs.std(axis=0))
        else:
            std_emb = np.zeros_like(mean_emb)
        parts.append(std_emb * 0.5)

    if use_hand_landmarks:
        lm_list = [kf.landmarks for kf in tracklet.keyframes if kf.landmarks]
        if lm_list:
            lm_arr = np.asarray(lm_list, dtype=np.float32)
            lm_mean = _l2_normalize(lm_arr.mean(axis=0))
            parts.append(lm_mean)

    return _l2_normalize(np.concatenate(parts).astype(np.float32))


def max_exemplar_similarity(
    tracklet: Tracklet,
    exemplar_embeddings: np.ndarray,
    embedder: BaseEmbedder,
) -> float:
    """Return max cosine similarity between any keyframe of tracklet and any positive exemplar."""
    if exemplar_embeddings.size == 0:
        return 0.0
    paths = [kf.crop_path for kf in tracklet.keyframes if Path(kf.crop_path).exists()]
    if not paths:
        return 0.0
    embs = embedder.embed_images(paths)
    sims = embs @ exemplar_embeddings.T
    return float(np.max(sims))
