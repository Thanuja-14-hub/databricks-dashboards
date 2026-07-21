# Biomedical Cell Analysis using Python & OpenCV

## Project Overview

This project performs automated biomedical cell image analysis using classical computer vision techniques. It processes microscopy images, enhances image quality, segments cells, extracts useful features, and exports the analysis results into a CSV file.

The project is built using Python, OpenCV, NumPy, and Pandas.

---

## Project Workflow

Microscopy Images
        │
        ▼
Image Preprocessing
        │
        ▼
Cell Segmentation
        │
        ▼
Contour Detection
        │
        ▼
Feature Extraction
        │
        ▼
Visualization
        │
        ▼
Results CSV

---

## Project Structure

```
Biomedical_Cell_Analysis/
│
├── dataset/
│   ├── raw/
│   └── processed/
│
├── outputs/
│
├── src/
│   ├── main.py
│   ├── preprocessing.py
│   ├── segmentation.py
│   ├── feature_extraction.py
│   ├── visualization.py
│   └── utils.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Features

- Image loading
- Image preprocessing
- Grayscale conversion
- Gaussian Blur
- Histogram Equalization
- CLAHE Enhancement
- Image Normalization
- Image Sharpening
- Otsu Thresholding
- Adaptive Thresholding
- Morphological Operations
- Cell Segmentation
- Contour Detection
- Bounding Box Detection
- Centroid Detection
- Feature Extraction
- CSV Report Generation
- Visualization of detected cells
- Batch Processing of multiple microscopy images

---

## Technologies Used

- Python
- OpenCV
- NumPy
- Pandas
- Matplotlib

---

## Installation

Clone the repository

```bash
git clone https://github.com/yourusername/Biomedical_Cell_Analysis.git
```

Go to project folder

```bash
cd Biomedical_Cell_Analysis
```

Create virtual environment

```bash
python -m venv venv
```

Activate virtual environment

Windows

```bash
venv\Scripts\activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

## Running the Project

Run the complete pipeline

```bash
python src/main.py
```

---

## Output

The project generates

### Processed Images

- Grayscale Image
- Blurred Image
- Threshold Image
- Segmented Image
- Detected Cells Image

### CSV Report

```
outputs/results.csv
```

The CSV contains

- Cell ID
- Image ID
- Area
- Perimeter
- Circularity
- Bounding Box Coordinates
- Centroid Coordinates

---

## Image Processing Pipeline

### 1. Preprocessing

- Resize
- Grayscale Conversion
- Gaussian Blur
- Histogram Equalization
- CLAHE
- Normalization
- Sharpening

### 2. Segmentation

- Otsu Thresholding
- Adaptive Thresholding
- Morphological Opening
- Morphological Closing

### 3. Feature Extraction

- Cell Area
- Perimeter
- Circularity
- Bounding Box
- Centroid

### 4. Visualization

- Cell Contours
- Bounding Boxes
- Cell Count
- Annotated Images

---

## Results

Successfully processed multiple microscopy images and automatically detected individual cells.

The pipeline extracts quantitative information for every detected cell and exports the results to a CSV file for further analysis.

---

## Future Improvements

- Deep Learning Cell Segmentation (U-Net)
- Cell Classification
- Cell Counting Dashboard
- Streamlit Web Application
- Model Evaluation Metrics
- Support for Large TIFF Images

---

## Skills Demonstrated

- Python Programming
- Computer Vision
- Image Processing
- OpenCV
- NumPy
- Pandas
- Data Analysis
- Feature Engineering
- Modular Programming
- CSV Report Generation

---

## Author

**Ravi Varma**

GitHub: https://github.com/yourusername

LinkedIn: https://linkedin.com/in/yourprofile