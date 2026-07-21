"""
preprocessing.py

Robust preprocessing pipeline with aspect-ratio resize, grayscale conversion,
denoising, histogram equalization, CLAHE, sharpening, normalization, and safe saving.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple, Optional
import os

import cv2
import numpy as np

from utils import Utils


def _ensure_odd(k: int) -> int:
    return k if (k % 2 == 1 and k > 0) else (k + 1 if k >= 1 else 3)


def _to_uint8(img: np.ndarray) -> np.ndarray:
    if img.dtype == np.uint8:
        return img
    if np.issubdtype(img.dtype, np.floating):
        arr = np.clip(img, 0.0, 1.0)
        return (arr * 255.0).astype(np.uint8)
    return np.clip(img, 0, 255).astype(np.uint8)


class ImagePreprocessor:
    def __init__(self, output_dir: Optional[str] = None, verbose: bool = True):
        root = Utils.project_root()
        self.output_dir = Path(output_dir) if output_dir else root / "outputs"
        Utils.ensure_dir(self.output_dir)
        self.verbose = verbose

    def read_image(self, image_path: str) -> np.ndarray:
        return Utils.read_image(Path(image_path))

    def save_image(self, filename: str, image: np.ndarray) -> Path:
        return Utils.save_image(self.output_dir / filename, image)

    def resize_preserve_aspect(self, image: np.ndarray, max_side: int = 512) -> np.ndarray:
        h, w = image.shape[:2]
        if max(h, w) <= max_side:
            return image.copy()
        scale = max_side / float(max(h, w))
        new_w = int(round(w * scale))
        new_h = int(round(h * scale))
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        if self.verbose:
            Utils.log(f"Resized {w}x{h} -> {new_w}x{new_h}")
        return resized

    def to_grayscale(self, image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 2:
            return _to_uint8(image)
        if image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return _to_uint8(gray)

    def gaussian_blur(self, gray: np.ndarray, ksize: Tuple[int, int] = (5, 5), sigma: int = 0) -> np.ndarray:
        kx, ky = ksize
        kx = _ensure_odd(kx); ky = _ensure_odd(ky)
        blurred = cv2.GaussianBlur(gray, (kx, ky), sigma)
        return blurred

    def median_blur(self, gray: np.ndarray, k: int = 5) -> np.ndarray:
        k = _ensure_odd(k)
        return cv2.medianBlur(gray, k)

    def bilateral_filter(self, gray: np.ndarray, d: int = 9, sigma_color: int = 75, sigma_space: int = 75) -> np.ndarray:
        return cv2.bilateralFilter(gray, d=d, sigmaColor=sigma_color, sigmaSpace=sigma_space)

    def histogram_equalization(self, gray: np.ndarray) -> np.ndarray:
        return cv2.equalizeHist(gray)

    def clahe(self, gray: np.ndarray, clip_limit: float = 2.0, tile_grid_size: Tuple[int, int] = (8, 8)) -> np.ndarray:
        clahe_obj = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        return clahe_obj.apply(gray)

    def sharpen(self, gray: np.ndarray) -> np.ndarray:
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
        return cv2.filter2D(gray, -1, kernel)

    def normalize(self, gray: np.ndarray) -> np.ndarray:
        out = np.empty_like(gray)
        cv2.normalize(gray, out, 0, 255, cv2.NORM_MINMAX)
        return _to_uint8(out)

    def preprocess(self,
                   image_path: str,
                   max_side: int = 512,
                   use_median: bool = False,
                   use_bilateral: bool = False,
                   clahe_clip: float = 2.0,
                   clahe_grid: Tuple[int, int] = (8, 8)) -> Dict[str, object]:
        image = self.read_image(image_path)
        image_name = Path(image_path).stem

        resized = self.resize_preserve_aspect(image, max_side=max_side)
        gray = self.to_grayscale(resized)

        blurred = self.gaussian_blur(gray, ksize=(5, 5), sigma=0)
        if use_median:
            blurred = self.median_blur(blurred, k=5)
        if use_bilateral:
            blurred = self.bilateral_filter(blurred)

        equalized = self.histogram_equalization(blurred)
        clahe_img = self.clahe(equalized, clip_limit=clahe_clip, tile_grid_size=clahe_grid)
        normalized = self.normalize(clahe_img)
        sharpened = self.sharpen(normalized)

        saved = {}
        saved["resized"] = str(self.save_image(f"{image_name}_resized.png", resized))
        saved["grayscale"] = str(self.save_image(f"{image_name}_grayscale.png", gray))
        saved["blurred"] = str(self.save_image(f"{image_name}_blurred.png", blurred))
        saved["equalized"] = str(self.save_image(f"{image_name}_equalized.png", equalized))
        saved["clahe"] = str(self.save_image(f"{image_name}_clahe.png", clahe_img))
        saved["normalized"] = str(self.save_image(f"{image_name}_normalized.png", normalized))
        saved["preprocessed"] = str(self.save_image(f"{image_name}_preprocessed.png", sharpened))

        if self.verbose:
            Utils.log(f"Preprocessing complete: {image_name}")

        return {
            "original": image,
            "resized": resized,
            "gray": gray,
            "blurred": blurred,
            "equalized": equalized,
            "clahe": clahe_img,
            "normalized": normalized,
            "preprocessed": sharpened,
            "saved_paths": saved
        }


# Standalone runner (process all images in dataset/raw/)
if __name__ == "__main__":
    root = Utils.project_root()
    raw = root / "dataset" / "raw"
    out = root / "outputs"
    Utils.ensure_dir(out)

    pre = ImagePreprocessor(output_dir=str(out), verbose=True)

    images = []
    for ext in ("*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff", "*.bmp"):
        images.extend(sorted(raw.glob(ext)))

    if not images:
        raise FileNotFoundError(f"No images found in: {raw}")

    Utils.log(f"Found {len(images)} images. Starting preprocessing...")
    for i, p in enumerate(images, start=1):
        Utils.log(f"[{i}/{len(images)}] Processing {p.name}")
        try:
            res = pre.preprocess(str(p))
            Utils.log(f"Saved: {res['saved_paths']}")
        except Exception as e:
            Utils.log(f"Error processing {p.name}: {e}")
    Utils.log("Preprocessing batch completed.")
