"""
segmentation.py

Robust segmentation utilities: Otsu/adaptive thresholding, morphological ops,
contour detection, annotation, and a batch-friendly __main__ runner.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple, Dict, Optional
import os

import cv2
import numpy as np

from utils import Utils


class Segmenter:
    def __init__(self, output_dir: Optional[str] = None, verbose: bool = True):
        root = Utils.project_root()
        self.output_dir = Path(output_dir) if output_dir else root / "outputs"
        Utils.ensure_dir(self.output_dir)
        self.verbose = verbose

    def adaptive_threshold(self, gray: np.ndarray, method: int = cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                           block_size: int = 51, C: int = 2) -> np.ndarray:
        if block_size % 2 == 0:
            block_size += 1
        th = cv2.adaptiveThreshold(gray, 255, method, cv2.THRESH_BINARY_INV, block_size, C)
        if self.verbose:
            Utils.log(f"Adaptive threshold: block={block_size}, C={C}")
        return th

    def otsu_threshold(self, gray: np.ndarray, blur_ksize: Optional[Tuple[int, int]] = (5, 5)) -> Tuple[np.ndarray, int]:
        if blur_ksize:
            kx, ky = blur_ksize
            kx = kx if kx % 2 == 1 else kx + 1
            ky = ky if ky % 2 == 1 else ky + 1
            gray_blur = cv2.GaussianBlur(gray, (kx, ky), 0)
        else:
            gray_blur = gray
        val, th = cv2.threshold(gray_blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        if self.verbose:
            Utils.log(f"Otsu threshold value: {val}")
        return th, int(val)

    def morphological_open(self, binary: np.ndarray, kernel_size: int = 3, iterations: int = 1) -> np.ndarray:
        if kernel_size % 2 == 0:
            kernel_size += 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=iterations)
        return opened

    def morphological_close(self, binary: np.ndarray, kernel_size: int = 5, iterations: int = 1) -> np.ndarray:
        if kernel_size % 2 == 0:
            kernel_size += 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=iterations)
        return closed

    def find_contours(self, binary: np.ndarray, retrieval_mode: int = cv2.RETR_EXTERNAL,
                      approximation: int = cv2.CHAIN_APPROX_SIMPLE) -> List[np.ndarray]:
        contours_info = cv2.findContours(binary.copy(), retrieval_mode, approximation)
        contours = contours_info[0] if len(contours_info) == 2 else contours_info[1]
        if self.verbose:
            Utils.log(f"Found {len(contours)} contours")
        return contours

    def draw_contours_and_features(self, image: np.ndarray, contours: List[np.ndarray],
                                   min_area: int = 50) -> Tuple[np.ndarray, List[Dict]]:
        annotated = image.copy()
        features = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue
            perimeter = cv2.arcLength(cnt, True)
            x, y, w, h = cv2.boundingRect(cnt)
            M = cv2.moments(cnt)
            if M.get("m00", 0) != 0:
                cx = float(M["m10"] / M["m00"])
                cy = float(M["m01"] / M["m00"])
            else:
                cx = float(x + w / 2)
                cy = float(y + h / 2)
            # draw
            cv2.drawContours(annotated, [cnt], -1, (0, 255, 0), 1)
            Utils.draw_bbox(annotated, (x, y, w, h))
            Utils.draw_centroid(annotated, int(cx), int(cy))
            features.append({
                "area": float(area),
                "perimeter": float(perimeter),
                "bbox": (int(x), int(y), int(w), int(h)),
                "centroid": (float(cx), float(cy))
            })
        if self.verbose:
            Utils.log(f"Annotated {len(features)} objects (min_area={min_area})")
        return annotated, features

    def segment_pipeline(self,
                         image: Optional[np.ndarray] = None,
                         image_path: Optional[str] = None,
                         image_id: Optional[str] = None,
                         use_otsu: bool = True,
                         adaptive_params: Optional[Dict] = None,
                         otsu_blur: Optional[Tuple[int, int]] = (5, 5),
                         open_kernel: int = 3,
                         close_kernel: int = 5,
                         min_area: int = 50) -> Dict:
        if image is None and image_path is None:
            raise ValueError("Provide image array or image_path")

        if image is None:
            image = Utils.read_image(Path(image_path))

        # convert to gray if needed
        if len(image.shape) == 3 and image.shape[2] == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        elif len(image.shape) == 3 and image.shape[2] == 4:
            gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        else:
            gray = image.copy()

        if image_id is None:
            image_id = Path(image_path).stem if image_path else "image"

        saved = {}

        if use_otsu:
            th, otsu_val = self.otsu_threshold(gray, blur_ksize=otsu_blur)
            saved["otsu_value"] = otsu_val
            threshold_img = th
        else:
            ap = adaptive_params or {}
            threshold_img = self.adaptive_threshold(gray,
                                                    method=ap.get("method", cv2.ADAPTIVE_THRESH_GAUSSIAN_C),
                                                    block_size=ap.get("block_size", 51),
                                                    C=ap.get("C", 2))

        saved["threshold"] = str(Utils.save_image(self.output_dir / f"{image_id}_threshold.png", threshold_img))

        opened = self.morphological_open(threshold_img, kernel_size=open_kernel, iterations=1)
        saved["opened"] = str(Utils.save_image(self.output_dir / f"{image_id}_opened.png", opened))

        closed = self.morphological_close(opened, kernel_size=close_kernel, iterations=1)
        saved["closed"] = str(Utils.save_image(self.output_dir / f"{image_id}_closed.png", closed))

        contours = self.find_contours(closed, retrieval_mode=cv2.RETR_EXTERNAL)

        # prepare annotated color image
        if len(image.shape) == 2:
            annotated_base = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        else:
            annotated_base = image.copy()

        annotated, features = self.draw_contours_and_features(annotated_base, contours, min_area=min_area)
        saved["annotated"] = str(Utils.save_image(self.output_dir / f"{image_id}_annotated.png", annotated))

        return {
            "image_id": image_id,
            "gray": gray,
            "threshold": threshold_img,
            "opened": opened,
            "closed": closed,
            "contours": contours,
            "annotated": annotated,
            "features": features,
            "saved_paths": saved
        }


# Standalone runner (process all images in dataset/raw/)
if __name__ == "__main__":
    root = Utils.project_root()
    raw = root / "dataset" / "raw"
    out = root / "outputs"
    Utils.ensure_dir(out)

    seg = Segmenter(output_dir=str(out), verbose=True)

    images = []
    for ext in ("*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff", "*.bmp"):
        images.extend(sorted(raw.glob(ext)))

    if not images:
        raise FileNotFoundError(f"No images found in: {raw}")

    Utils.log(f"Found {len(images)} images. Starting segmentation...")
    for i, p in enumerate(images, start=1):
        Utils.log(f"[{i}/{len(images)}] Processing {p.name}")
        img = Utils.read_image(p)
        res = seg.segment_pipeline(image=img, image_id=p.stem, use_otsu=True, min_area=50)
        Utils.log(f"Detected features: {len(res['features'])}")
    Utils.log("Segmentation batch completed.")
