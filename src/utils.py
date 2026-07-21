"""
utils.py

Project utilities: robust path handling, image I/O, drawing helpers, CSV export, logging.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple, Dict, Any
import os
import csv
import cv2
import pandas as pd
from datetime import datetime


class Utils:
    @staticmethod
    def project_root() -> Path:
        return Path(__file__).resolve().parent.parent

    @staticmethod
    def ensure_dir(path: Path) -> Path:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        return path

    @staticmethod
    def read_image(path: Path) -> Any:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ValueError(f"Unable to read image (unsupported/corrupt): {path}")
        return img

    @staticmethod
    def save_image(path: Path, image) -> Path:
        path = Path(path)
        if path.parent:
            Utils.ensure_dir(path.parent)
        # Convert floats to uint8 if needed
        if hasattr(image, "dtype"):
            import numpy as np
            if np.issubdtype(image.dtype, np.floating):
                img = (image * 255.0).clip(0, 255).astype("uint8")
            else:
                img = image
        else:
            img = image
        ok = cv2.imwrite(str(path), img)
        if not ok:
            raise IOError(f"Failed to write image: {path}")
        return path

    @staticmethod
    def is_image_file(filename: str) -> bool:
        return filename.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"))

    @staticmethod
    def list_images(folder: Path) -> List[Path]:
        folder = Path(folder)
        if not folder.exists():
            raise FileNotFoundError(folder)
        files = [folder / f for f in sorted(os.listdir(folder)) if Utils.is_image_file(f)]
        return files

    @staticmethod
    def draw_text(img, text: str, position: Tuple[int, int] = (10, 25),
                  color: Tuple[int, int, int] = (0, 255, 0), font_scale: float = 0.7, thickness: int = 2):
        cv2.putText(img, text, position, cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness, cv2.LINE_AA)
        return img

    @staticmethod
    def draw_bbox(img, bbox: Tuple[int, int, int, int], color=(255, 0, 0), thickness: int = 2):
        x, y, w, h = bbox
        cv2.rectangle(img, (x, y), (x + w, y + h), color, thickness)
        return img

    @staticmethod
    def draw_centroid(img, cx: int, cy: int, radius: int = 3, color=(0, 0, 255)):
        cv2.circle(img, (int(cx), int(cy)), radius, color, -1)
        return img

    @staticmethod
    def export_csv(records: List[Dict[str, Any]], csv_path: Path) -> Path:
        csv_path = Path(csv_path)
        if csv_path.parent:
            Utils.ensure_dir(csv_path.parent)
        df = pd.DataFrame(records)
        df.to_csv(str(csv_path), index=False)
        return csv_path

    @staticmethod
    def timestamp() -> str:
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    @staticmethod
    def log(message: str) -> None:
        print(f"[{Utils.timestamp()}] {message}")
