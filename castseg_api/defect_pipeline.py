# -*- coding: utf-8 -*-
"""Defect-detection inference pipeline: image preprocessing -> model prediction -> post-processing.

Exposes the `DefectPipeline` wrapper for the FastAPI service, command-line
scripts or other programs. This module does not depend on tkinter, so it also
runs in headless (server) environments.

Basic usage:
    from defect_pipeline import DefectPipeline
    from PIL import Image

    pipeline = DefectPipeline()
    result = pipeline.analyze(Image.open("sample.png"), include_overlay=True)
    print(result["image_defect_ratio"], result["boxes"])

Environment variables (all optional):
    DEFECT_MODEL_PATH    model weights path, default torch_teacher_unet.pth next to this file
    DEFECT_DEVICE       auto / cpu / cuda, default auto
    DEFECT_INPUT_SIZE   model input side length, default 256
    DEFECT_THRESHOLD    default segmentation threshold, default 0.5
"""

import base64
import io
import math
import os
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from defect_postprocess import MIN_BOX_SIDE_RATIO, postprocess_defect_mask
from torch_unet_vgg_microaspp_cbam import build_torch_teacher

BASE_DIR = Path(__file__).resolve().parent

DEFAULT_MODEL_PATH = Path(
    os.environ.get("DEFECT_MODEL_PATH", str(BASE_DIR / "torch_teacher_unet.pth"))
)
DEFAULT_INPUT_SIZE = int(os.environ.get("DEFECT_INPUT_SIZE", "256"))
DEFAULT_THRESHOLD = float(os.environ.get("DEFECT_THRESHOLD", "0.5"))

MASK_ALPHA = 0.45
MASK_COLOR = (255, 45, 45)
BOX_COLOR = (0, 255, 0)


class InvalidImageError(ValueError):
    """The uploaded content cannot be decoded as an image."""


def select_device(preferred="auto"):
    """Pick the inference device, falling back to CPU when unavailable."""
    preferred = (preferred or "auto").lower()

    if preferred not in ("auto", "cpu", "cuda"):
        raise ValueError(f"unsupported device type: {preferred}")

    if preferred == "cpu":
        return "cpu"
    if preferred == "cuda":
        return "cuda" if _cuda_available() else "cpu"
    return "cuda" if _cuda_available() else "cpu"


def _cuda_available():
    try:
        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        return False


def load_font(size):
    for font_path in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/arial.ttf"):
        try:
            return ImageFont.truetype(font_path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def render_overlay(image, mask, boxes, alpha=MASK_ALPHA):
    """Blend the segmentation over the source image and draw numbered boxes (returns PIL.Image)."""
    base = np.asarray(image.convert("RGB"), dtype=np.float32).copy()
    color = np.array(MASK_COLOR, dtype=np.float32)

    overlay = base.copy()
    selected = np.asarray(mask, dtype=bool)
    overlay[selected] = overlay[selected] * (1.0 - alpha) + color * alpha

    canvas = Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(canvas)

    line_width = max(2, round(min(canvas.size) / 320))
    font = load_font(max(13, round(min(canvas.size) / 40)))

    for index, box in enumerate(boxes, start=1):
        x0, y0 = box["x"], box["y"]
        x1, y1 = x0 + box["w"] - 1, y0 + box["h"] - 1
        draw.rectangle((x0, y0, x1, y1), outline=BOX_COLOR, width=line_width)

        text = f"{index}: {box['defect_ratio']:.1f}%"
        text_width, text_height = draw.textbbox((0, 0), text, font=font)[2:]
        text_x = min(max(x0 + 2, 0), max(canvas.width - text_width - 3, 0))
        text_y = y0 - text_height - 6
        if text_y < 0:
            text_y = min(y0 + 2, max(canvas.height - text_height - 3, 0))

        draw.rectangle(
            (text_x - 2, text_y - 2, text_x + text_width + 2, text_y + text_height + 2),
            fill=(0, 0, 0),
        )
        draw.text((text_x, text_y), text, fill=BOX_COLOR, font=font)

    return canvas


def encode_png_base64(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


class DefectPipeline:
    """Inference pipeline wrapping preprocessing, model inference and post-processing."""

    def __init__(
        self,
        weights_path=None,
        device="auto",
        input_size=DEFAULT_INPUT_SIZE,
        threshold=DEFAULT_THRESHOLD,
    ):
        self.weights_path = Path(weights_path or DEFAULT_MODEL_PATH)
        if not self.weights_path.is_file():
            raise FileNotFoundError(f"model weights not found: {self.weights_path}")

        self.input_size = int(input_size)
        if self.input_size < 32:
            raise ValueError("input_size is too small; 128 or more is recommended")

        self.threshold = float(threshold)
        self.device = select_device(device)

        self.model = build_torch_teacher(
            torch_weights_path=str(self.weights_path), map_location="cpu"
        )
        self.model.eval()
        self.model.to(self.device)

        # A single model instance is inferred serially so concurrent requests do not interfere
        self._lock = threading.Lock()

    # ---------- basic information ----------
    def info(self):
        return {
            "model_path": str(self.weights_path),
            "device": self.device,
            "input_size": self.input_size,
            "default_threshold": self.threshold,
        }

    def warmup(self):
        """Run one dummy inference at startup so the first real request skips initialization cost."""
        canvas = np.full((self.input_size, self.input_size, 3), 60, dtype=np.uint8)
        self.analyze(Image.fromarray(canvas, mode="RGB"))
        return self.info()

    # ---------- preprocessing + inference ----------
    def predict_probability(self, image):
        """Return the foreground probability map at the source resolution (np.ndarray, float32)."""
        image = self._ensure_image(image)
        target_width, target_height = image.size

        resized = image.resize((self.input_size, self.input_size), Image.BILINEAR)
        array = np.asarray(resized, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(array)[None].to(self.device)

        with self._lock, torch.no_grad():
            output = self.model(tensor)

        if output.ndim != 4:
            raise RuntimeError(f"unexpected model output rank: {tuple(output.shape)}")

        channels = output.shape[-1]
        if channels > 1:
            channel_sum = output.sum(dim=-1).mean()
            normalized = bool(torch.allclose(channel_sum, torch.ones_like(channel_sum), atol=1e-3))
            probs = output if normalized else torch.softmax(output.permute(0, 3, 1, 2), dim=1)
            if not normalized:
                probs = probs.permute(0, 2, 3, 1)
            probability = probs[0, :, :, 1]
        else:
            probability = output[0, :, :, 0]

        probability = F.interpolate(
            probability[None, None],
            size=(target_height, target_width),
            mode="bilinear",
            align_corners=False,
        )[0, 0]

        return probability.detach().cpu().numpy().astype(np.float32)

    def predict_mask(self, image, threshold=None):
        """Return (binary mask at source resolution, foreground probability map)."""
        image = self._ensure_image(image)
        threshold = self.threshold if threshold is None else float(threshold)
        probability = self.predict_probability(image)
        return probability >= threshold, probability

    # ---------- post-processing + result assembly ----------
    def analyze(self, image, threshold=None, include_overlay=False):
        """Full chain: preprocessing -> inference -> post-processing -> result dict (JSON serializable)."""
        image = self._ensure_image(image)
        threshold = self.threshold if threshold is None else float(threshold)
        if not 0.0 < threshold < 1.0:
            raise ValueError("threshold must lie in the open interval (0, 1)")

        start = time.perf_counter()
        mask, probability = self.predict_mask(image, threshold=threshold)
        result = postprocess_defect_mask(mask)
        elapsed = time.perf_counter() - start

        width, height = image.size
        min_box_side = max(1, int(math.ceil(min(width, height) * MIN_BOX_SIDE_RATIO)))

        boxes = []
        for index, box in enumerate(result["boxes"], start=1):
            boxes.append(
                {
                    "index": index,
                    "x": int(box["x"]),
                    "y": int(box["y"]),
                    "w": int(box["w"]),
                    "h": int(box["h"]),
                    "box_area": int(box["box_area"]),
                    "defect_pixels": int(box["defect_pixels"]),
                    "defect_ratio": float(box["defect_ratio"]),
                    "component_count": int(box["component_count"]),
                    "component_ids": [int(label) for label in box["component_ids"]],
                }
            )

        payload = {
            "image_size": {
                "width": int(result["image_size"]["width"]),
                "height": int(result["image_size"]["height"]),
            },
            "image_pixels": int(result["image_pixels"]),
            "total_defect_pixels": int(result["total_defect_pixels"]),
            "image_defect_ratio": float(result["image_defect_ratio"]),
            "component_count": int(result["component_count"]),
            "box_count": int(result["box_count"]),
            "min_box_side": min_box_side,
            "threshold": round(threshold, 6),
            "model_input_size": self.input_size,
            "device": self.device,
            "probability_max": round(float(probability.max()), 6),
            "elapsed_seconds": round(elapsed, 4),
            "boxes": boxes,
        }

        if include_overlay:
            overlay = render_overlay(image, mask, boxes)
            payload["overlay_png_base64"] = encode_png_base64(overlay)

        return payload

    def analyze_bytes(self, data, threshold=None, include_overlay=False):
        """Run the full chain from raw image bytes, convenient for the API layer."""
        image = decode_image(data)
        return self.analyze(image, threshold=threshold, include_overlay=include_overlay)

    # ---------- internal helpers ----------
    @staticmethod
    def _ensure_image(image):
        if isinstance(image, Image.Image):
            return image.convert("RGB")
        raise TypeError("image must be a PIL.Image.Image")


def decode_image(data):
    """Decode raw bytes into an RGB image, raising InvalidImageError on failure."""
    if not data:
        raise InvalidImageError("image content is empty")
    try:
        with Image.open(io.BytesIO(data)) as source:
            return source.convert("RGB").copy()
    except Exception as error:  # noqa: BLE001
        raise InvalidImageError(f"cannot parse image: {error}") from error
