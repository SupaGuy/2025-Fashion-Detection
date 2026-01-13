# Fashion Detection (Binary Classification & Sorting)

A computer vision project for classifying and sorting fashion images using HOG (Histogram of Oriented Gradients) features and a Linear SVM. The system distinguishes between images with people and those with objects only, and further categorizes people based on frontal face detection using Haar Cascades.

## Key Features

- **Binary Classification**: Differentiates between "With Person" and "Object Only" images.
- **Feature Extraction**: Utilizes HOG Features and OpenCV for image representation.
- **Face Detection**: Uses Haar Cascades to detect frontal faces for granular sorting.
- **Automatic Sorting**: Automatically organizes images into 3 distinct folders:
  1. `object_only`: Images containing only objects (no person detected).
  2. `person_front_object`: Images with a person facing the camera (frontal face detected).
  3. `person_object`: Images with a person where no frontal face is detected (e.g., facing away).
- **Parallel Processing**: Leverages `ThreadPoolExecutor` for high-performance image reading and processing.

## Project Structure

- `Fashion_detection_model.py`: Script for training, evaluating, and exporting results.
- `Fashion_detection_split_folder.py`: Inference script to sort new images using the trained model.

## Installation

Requires Python 3.x. Install the necessary libraries using pip:

```bash
pip install opencv-python scikit-learn joblib matplotlib numpy
```

## Usage

### 1. Training the Model

Update the `DATA_DIR` in `Fashion_detection_model.py` to point to your dataset (should contain two subfolders for the two classes), then run:

```bash
python Fashion_detection_model.py
```

The trained model `hog_svm.joblib` and evaluation results will be saved in the `OUTPUT_DIR`.

### 2. Sorting Images (Inference)

Update the `input_dir` and `model_path` in `Fashion_detection_split_folder.py`, then run:

```bash
python Fashion_detection_split_folder.py
```

---

## Git Push Instructions

Follow these steps to upload this project to GitHub:

1. **Create a Repository**: Create a new repository on GitHub (keep it empty, do not initialize with README).
2. **Initialize Local Git**: Open your terminal in the project folder and run:
   ```bash
   git init
   ```
3. **Add Files**:
   ```bash
   git add .
   ```
4. **Commit Changes**:
   ```bash
   git commit -m "Initial commit: Fashion detection system with HOG and SVM"
   ```
5. **Rename Branch**:
   ```bash
   git branch -M main
   ```
6. **Link to GitHub**: (Replace the URL with your repository URL)
   ```bash
   git remote add origin https://github.com/username/project-name.git
   ```
7. **Push to GitHub**:
   ```bash
   git push -u origin main
   ```
