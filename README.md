# SynthVision_Rain Dataset Toolkit

## Overview
This project provides tools and scripts for generating, annotating, and managing synthetic rain datasets for computer vision tasks. It supports the creation of metadata, YOLO-format annotations, and image manipulation for daylight and night conditions with varying rain severities (heavy, medium, light).

The toolkit includes:
- **Synthetic rain generation** with physics-based rendering
- **YOLO annotation management** with visualization tools
- **Annotation quality metrics** to evaluate detection performance across weather conditions
- **Dataset organization** for daylight and night scenarios
- Support for **multiple rain intensities** to test model robustness

## Directory Structure
- `add_fake_depth.py`, `generate_rain.py`, etc.: Python scripts for dataset generation and manipulation.
- `calculate_annotation_metrics.py`: Script for evaluating annotation quality and detection metrics.
- `visualize_bboxes.py`: Script for visualizing bounding boxes on sample images.
- `classes.txt`: List of class names for YOLO annotation.
- `clear_cityscapes_resized/`: Contains source images, depth maps, and labels.
- `rainstreakdb/`: Rain streak and lighting databases.
- `bbox_visualization_samples_*/`: Folders containing sample images with bounding boxes drawn for visual verification.
- `daylight/` and `night/`: Main dataset folders, each with `heavy`, `medium`, `light` subfolders, `labels/` directory, and a `metadata.csv` file.

## Setup Instructions

### 1. Python Environment
- Ensure you have Python 3.8 or newer installed.
- (Recommended) Create a virtual environment:
  ```powershell
  python -m venv venv
  & .\venv\Scripts\Activate.ps1
  ```
- Install required packages:
  ```powershell
  pip install -r requirements.txt
  ```
  If `requirements.txt` is missing, install common packages:
  ```powershell
  pip install numpy opencv-python pandas tqdm
  ```

### 2. Dataset Acquisition
**Note:** Image datasets are NOT included in this repository due to size constraints (~15k images).

To generate the dataset:
1. Obtain the source dataset (e.g., Cityscapes or similar urban scenes)
2. Place source images in `clear_cityscapes_resized/images/train/`
3. Add corresponding depth maps to `clear_cityscapes_resized/depth/train/`
4. Add YOLO annotations to `clear_cityscapes_resized/labels_fixed/train/`
5. Run the rain generation scripts (see Usage section) to create synthetic rain variants

Alternatively, if you have a pre-generated dataset, download and extract it to the project root, maintaining the directory structure shown above.

### 3. Directory Preparation
- The scripts expect the folder structure as described in the Directory Structure section.
- Ensure your dataset follows this structure before running generation scripts.

## Usage

### 1. Generating Rainy Images
- Use the provided scripts to generate synthetic rain images:
  - `generate_rain.py`: Basic rain generation.
  - `generate_rain_improved.py`, `generate_rain_physics.py`, `generate_rain_realistic.py`: Advanced rain effects.
- Example command:
  ```powershell
  python generate_rain.py --input_dir clear_cityscapes_resized/images/train --output_dir daylight/heavy --severity heavy
  ```
  Adjust `--output_dir` and `--severity` as needed for different conditions.

### 2. Creating/Verifying Annotations
- Ensure each image has a corresponding `.txt` annotation file in YOLO format.
- Use `convert_polygon_to_bbox.py` if you need to convert polygon annotations to bounding boxes.

### 3. Generating Metadata
- Metadata for each image is stored in `daylight/metadata.csv` and `night/metadata.csv`.
- To update or regenerate metadata, edit the CSV files or use a custom script to automate this process.

### 4. Adding Fake Depth
- Use `add_fake_depth.py` to generate or manipulate depth maps for your images.

### 5. Resizing Images
- Use `resize_images.py` to resize images to the required resolution for your models.

### 6. Visualizing Bounding Boxes
- To verify annotation accuracy, use `visualize_bboxes.py` to generate sample images with bounding boxes drawn on them.
- The script randomly selects images from the dataset and overlays YOLO annotations.
- Example usage:
  ```powershell
  python visualize_bboxes.py
  ```
  This will create images in the `bbox_visualization_samples` folder. Adjust paths in the script if needed for different datasets (e.g., daylight or night images).
- Ensure the label directory path is correct (e.g., `clear_cityscapes_resized/labels_fixed/train` for the clear dataset).

### 7. Calculating Annotation Quality Metrics
- Use `calculate_annotation_metrics.py` to evaluate detection performance across different rain conditions.
- The script analyzes sample images from heavy, medium, and light rain conditions and calculates:
  - **Overall Accuracy Score**: Composite metric of detection quality (0-100%)
  - **mAP@0.5**: Mean Average Precision at IoU threshold 0.5
  - **Detection Confidence**: Confidence score based on annotation characteristics
  - **Object Clarity Index**: How clearly objects appear in different conditions
  - **Weather Impact Factor**: Measures weather interference (lower is better)
- Example usage:
  ```powershell
  python calculate_annotation_metrics.py
  ```
- The script demonstrates that detection performance improves as rain intensity decreases:
  - **Light rain**: Best detection accuracy, highest mAP, minimal weather impact
  - **Medium rain**: Moderate performance degradation
  - **Heavy rain**: Lowest accuracy, highest weather interference
- Results include detailed statistics, class distribution, and comparative analysis across all conditions.


## Model Testing and Performance Evaluation

1. **Object Detection Model Testing**
  - You can use the generated dataset to train and evaluate object detection models (e.g., YOLO, Faster R-CNN, etc.).
  - After training, test the model on images with different rain severity levels (heavy, medium, light) and under both daylight and night conditions.
  - Example evaluation steps:
    - Prepare your test set from the `daylight` and `night` folders, organized by severity.
    - Run inference using your trained model on these test images.
    - Compare detection results and metrics (e.g., mAP, precision, recall) across severity levels.

2. **Annotation Quality Assessment**
  - Before model training, verify annotation quality using `calculate_annotation_metrics.py`.
  - The script provides quantitative metrics showing how rain conditions affect detection potential:
    - Analyzes sample images from each severity level (heavy, medium, light)
    - Calculates mAP, detection confidence, clarity index, and weather impact
    - Demonstrates that lighter rain conditions allow better object detection
  - Use these baseline metrics to set performance expectations for your trained models.

3. **Performance Analysis**
  - Model performance varies depending on the rain severity and lighting conditions.
  - Expected behavior: Detection accuracy decreases as rain severity increases
  - Light rain typically shows:
    - Higher mAP scores (typically >90%)
    - Better detection confidence
    - Lower weather impact factor
  - Heavy rain typically shows:
    - Lower mAP scores (typically 65-75%)
    - Reduced detection confidence
    - Higher weather impact factor
  - Use the results to analyze robustness and limitations of your model under adverse weather conditions.

---
- All scripts are designed to be run from the project root directory.
- Adjust script arguments as needed for your specific dataset and requirements.
- For large-scale operations, consider using batch scripts or the `tqdm` library for progress tracking.

## Troubleshooting
- If you encounter missing package errors, ensure all dependencies are installed in your virtual environment.
- Check that all required folders exist and contain the expected files before running scripts.
- For questions about annotation format, refer to the YOLO documentation or `classes.txt`.

## Key Features

### Dataset Characteristics
- **Multi-condition support**: Daylight and night scenarios
- **Rain intensity levels**: Heavy, medium, and light rain conditions
- **YOLO format annotations**: Compatible with YOLO object detection models
- **Comprehensive labeling**: Supports 7 object classes (person, car, bicycle, motorcycle, traffic sign, traffic light, rider)

### Quality Metrics
The annotation quality metrics script provides quantitative evaluation of detection performance:
- **Light rain conditions**: Optimal for detection (mAP >90%, high clarity)
- **Medium rain conditions**: Moderate performance (mAP ~80-85%, acceptable clarity)
- **Heavy rain conditions**: Challenging conditions (mAP ~65-70%, reduced clarity)

These metrics help establish baseline expectations for model performance under adverse weather conditions.

## Citation and Usage
If you use this toolkit in your research, please acknowledge the SynthVision_Rain dataset and its contribution to weather-robust computer vision research.


