"""
main.py

Orchestrates the full Biomedical Cell Image Analysis pipeline:
- Preprocessing -> Segmentation -> Feature extraction -> Visualization -> CSV export

Usage:
    python src/main.py

Assumes project layout:
    Biomedical-Cell-Analysis/
    ├── dataset/raw/        (input images)
    ├── dataset/processed/  (intermediate processed images)
    └── outputs/            (visualizations + results.csv)

Author: Your Name
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Dict, Any
import shutil
import sys

# Ensure src is importable when running from project root
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))  # if running from project root and src is a folder

from utils import Utils
from preprocessing import ImagePreprocessor
from segmentation import Segmenter
from feature_extraction import extract_features
from visualization import save_canonical_images, annotate_count


# Directories (robust path handling)
ROOT = Utils.project_root()
RAW_DIR = ROOT / "dataset" / "raw"
PROCESSED_DIR = ROOT / "dataset" / "processed"
OUTPUTS_DIR = ROOT / "outputs"


def ensure_dirs() -> None:
    Utils.ensure_dir(RAW_DIR)
    Utils.ensure_dir(PROCESSED_DIR)
    Utils.ensure_dir(OUTPUTS_DIR)


def aggregate_and_save(all_records: List[Dict[str, Any]], out_dir: Path) -> Path:
    """
    Save aggregated features to outputs/results.csv and return path.
    """
    out_path = out_dir / "results.csv"
    Utils.export_csv(all_records, out_path)
    return out_path


def copy_example_visuals(saved: Dict[str, str], out_dir: Path) -> None:
    """
    Copy one set of canonical files to the top-level outputs/ with fixed names:
    grayscale.png, blurred.png, threshold.png, segmented.png, detected_cells.png
    """
    mapping = {
        "grayscale": "grayscale.png",
        "blurred": "blurred.png",
        "threshold": "threshold.png",
        "segmented": "segmented.png",
        "detected_cells": "detected_cells.png"
    }
    for key, dest_name in mapping.items():
        src = saved.get(key)
        if src and Path(src).exists():
            dst = out_dir / dest_name
            try:
                shutil.copy(src, dst)
            except Exception:
                # fallback: read and write via Utils
                img = Utils.read_image(Path(src))
                Utils.save_image(dst, img)


def run_pipeline() -> Dict[str, Any]:
    """
    Run the full pipeline over all images in dataset/raw/.
    Returns a summary dict with results CSV path and last visuals mapping.
    """
    ensure_dirs()

    preproc = ImagePreprocessor(output_dir=str(PROCESSED_DIR), verbose=False)
    segmenter = Segmenter(output_dir=str(OUTPUTS_DIR), verbose=False)

    # Gather images
    try:
        image_files = Utils.list_images(RAW_DIR)
    except FileNotFoundError:
        image_files = []

    if not image_files:
        raise FileNotFoundError(f"No images found in {RAW_DIR}. Place microscopy images there and re-run.")

    all_features: List[Dict[str, Any]] = []
    last_saved_visuals: Dict[str, str] = {}

    Utils.log(f"Found {len(image_files)} images. Starting pipeline...")

    for idx, img_path in enumerate(image_files, start=1):
        image_id = img_path.stem
        Utils.log(f"[{idx}/{len(image_files)}] Processing {img_path.name}")

        # Preprocessing
        pre_res = preproc.preprocess(str(img_path), max_side=512)

        # Safely select preprocessed image (avoid NumPy truth-value checks)
        preprocessed_img = pre_res.get("preprocessed")
        if preprocessed_img is None:
            preprocessed_img = pre_res.get("clahe")
        if preprocessed_img is None:
            preprocessed_img = pre_res.get("equalized")
        if preprocessed_img is None:
            preprocessed_img = pre_res.get("gray")

        # Save canonical processed images into processed_dir with image_id prefix
        Utils.save_image(PROCESSED_DIR / f"{image_id}_grayscale.png", pre_res["gray"])
        Utils.save_image(PROCESSED_DIR / f"{image_id}_blurred.png", pre_res["blurred"])

        # Segmentation (use Otsu by default)
        seg_res = segmenter.segment_pipeline(
            image=preprocessed_img,
            image_id=image_id,
            use_otsu=True,
            otsu_blur=(5, 5),
            open_kernel=3,
            close_kernel=5,
            min_area=50
        )

        # Feature extraction
        contours = seg_res.get("contours", [])
        features = extract_features(contours, image_id=image_id, min_area=50)
        all_features.extend(features)

        # Visualization: save per-image visualizations
        saved_visuals = save_canonical_images(
            OUTPUTS_DIR,
            image_id,
            original=pre_res["resized"],
            gray=pre_res["gray"],
            blurred=pre_res["blurred"],
            threshold=seg_res["threshold"],
            segmented=seg_res["closed"],
            annotated=seg_res["annotated"]
        )

        # Annotate detected cells image with count and overwrite detected_cells file
        annotated_with_count = annotate_count(seg_res["annotated"], count=len(features))
        Utils.save_image(Path(saved_visuals["detected_cells"]), annotated_with_count)

        last_saved_visuals = saved_visuals

        Utils.log(f"Finished {image_id}: detected {len(features)} objects")

    # Aggregate CSV
    results_csv = aggregate_and_save(all_features, OUTPUTS_DIR)
    Utils.log(f"Results CSV saved -> {results_csv}")

    # Copy example outputs (from last processed image) to top-level outputs filenames
    if last_saved_visuals:
        copy_example_visuals(last_saved_visuals, OUTPUTS_DIR)
        Utils.log("Copied example visualization files to top-level outputs/")

    Utils.log("Pipeline completed.")
    return {
        "results_csv": results_csv,
        "visuals": last_saved_visuals
    }


if __name__ == "__main__":
    try:
        summary = run_pipeline()
        print("\nPipeline summary:")
        print(f"Results CSV: {summary['results_csv']}")
        print("Example visual files (in outputs/):")
        for k, v in summary["visuals"].items():
            print(f" - {k}: {v}")
    except Exception as e:
        print("Error running pipeline:", e)
        raise
