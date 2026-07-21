"""
feature_extraction.py

Compute per-contour features and prepare CSV-ready records.
"""

from __future__ import annotations

from typing import List, Dict
import math

import numpy as np
import cv2


def compute_circularity(area: float, perimeter: float) -> float:
    if perimeter == 0:
        return 0.0
    return float((4.0 * math.pi * area) / (perimeter * perimeter))


def contour_to_record(contour: np.ndarray, image_id: str, idx: int) -> Dict:
    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True))
    x, y, w, h = cv2.boundingRect(contour)
    M = cv2.moments(contour)
    if M.get("m00", 0) != 0:
        cx = float(M["m10"] / M["m00"])
        cy = float(M["m01"] / M["m00"])
    else:
        cx = float(x + w / 2.0)
        cy = float(y + h / 2.0)
    circularity = compute_circularity(area, perimeter)
    return {
        "cell_id": f"{image_id}_cell{idx:03d}",
        "image_id": image_id,
        "area": area,
        "perimeter": perimeter,
        "circularity": circularity,
        "bbox_x": int(x),
        "bbox_y": int(y),
        "bbox_w": int(w),
        "bbox_h": int(h),
        "centroid_x": cx,
        "centroid_y": cy
    }


def extract_features(contours: List[np.ndarray], image_id: str, min_area: float = 0.0) -> List[Dict]:
    records = []
    idx = 0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        idx += 1
        records.append(contour_to_record(cnt, image_id, idx))
    return records
