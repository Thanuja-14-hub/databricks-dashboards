"""
visualization.py

Matplotlib display helpers and canonical image saving for the pipeline.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple, Dict
import os

import cv2
import numpy as np
import matplotlib.pyplot as plt

from utils import Utils


def _ensure_bgr(img: np.ndarray) -> np.ndarray:
    if img is None:
        raise ValueError("Image is None")
    if len(img.shape) == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img.copy()


def show_grid(images: List[Tuple[str, np.ndarray]], figsize: Tuple[int, int] = (12, 8)) -> None:
    n = len(images)
    cols = min(3, n)
    rows = (n + cols - 1) // cols
    plt.figure(figsize=figsize)
    for i, (title, img) in enumerate(images, 1):
        plt.subplot(rows, cols, i)
        if len(img.shape) == 2:
            plt.imshow(img, cmap="gray")
        else:
            plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        plt.title(title)
        plt.axis("off")
    plt.tight_layout()
    plt.show()


def save_canonical_images(output_dir: Path, image_id: str,
                          original: np.ndarray, gray: np.ndarray, blurred: np.ndarray,
                          threshold: np.ndarray, segmented: np.ndarray, annotated: np.ndarray) -> Dict[str, str]:
    output_dir = Path(output_dir)
    Utils.ensure_dir(output_dir)
    saved = {}
    saved["grayscale"] = str(Utils.save_image(output_dir / f"{image_id}_grayscale.png", _ensure_bgr(gray)))
    saved["blurred"] = str(Utils.save_image(output_dir / f"{image_id}_blurred.png", _ensure_bgr(blurred)))
    saved["threshold"] = str(Utils.save_image(output_dir / f"{image_id}_threshold.png", _ensure_bgr(threshold)))
    saved["segmented"] = str(Utils.save_image(output_dir / f"{image_id}_segmented.png", _ensure_bgr(segmented)))
    saved["detected_cells"] = str(Utils.save_image(output_dir / f"{image_id}_detected_cells.png", _ensure_bgr(annotated)))
    return saved


def annotate_count(image: np.ndarray, count: int, position: Tuple[int, int] = (10, 25)) -> np.ndarray:
    out = _ensure_bgr(image)
    Utils.draw_text(out, f"Cells: {count}", position=position, color=(0, 255, 0), font_scale=0.8, thickness=2)
    return out
