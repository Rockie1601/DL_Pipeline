# Deep Learning Pipeline with DICOM

A robust, production-minded deep learning pipeline designed to handle medical imaging data (DICOM) for classification tasks. This project supports both **CT** vs **MR** modalities and handles diverse input formats (Folder of Slices or Multi-frame files).

## 🚀 Features

### 1. Robust DICOM Ingestion
- **Formats Supported**:
  - **Folder of Slices**: Standard series where each file is a slice. sorted by `ImagePositionPatient`.
  - **Multi-frame DICOM**: Enhanced MR/CT objects where one file contains the specific volume.
- **Validation**:
  - Checks for consistent PixelSpacing and SliceThickness.
  - Skips incompatible modalities (e.g., MR Spectroscopy).
- **Pixel Conversion**:
  - **CT**: Converts RescaleSlope/Intercept to Hounsfield Units (HU).
  - **MR**: Loads raw pixel data.

### 2. Intelligent Preprocessing
- **Resizing**: Unified target shape (default: `128x128x64` volume).
- **Normalization**:
  - **CT**: Clips HU to [-1000, 400] and scales to [0, 1].
  - **MR**: Uses Robust Percentile Scaling (1st-99th percentile) to handle intensity variations.
- **Augmentation**: Random flips and 90-degree rotations during training.

### 3. Deep Learning Model
- **Architecture**: `Simple3DCNN`
  - A lightweight 3D Convolutional Neural Network.
  - Layers: 3 Conv blocks with BatchNorm, ReLU, and MaxPool3D.
  - Output: Binary Classification (Normal vs Abnormal).

### 4. Safety & Compliance
- **PHI Checking**: Automatically scans metadata for Patient Health Information (Name, ID, etc.) and warns if detected in logs.
- **Safe Logging**: Only logs technical metadata (UIDs, Shapes, Spacing).

---

## 📂 Project Structure

```
├── src/
│   ├── data/
│   │   ├── ingestion.py       # DICOM loading & grouping logic
│   │   ├── preprocessing.py   # Resize, Normalize, Augment
│   │   └── dataset.py         # PyTorch Dataset & Mock Generator
│   ├── models/
│   │   └── model_3d.py        # 3D CNN Architecture
│   ├── training/
│   │   └── train.py           # Training Loop
│   ├── inference/
│   │   └── infer.py           # Inference & Reporting Script
│   └── utils/
│       └── phi.py             # Safety Checks
├── tests/                     # Unit Tests
├── configs/                   # Configuration files
├── output/                    # Artifacts (Models, Logs, Reports)
└── requirements.txt
```

---

## 🛠️ Setup & Usage

### 1. Installation
```bash
pip install -r requirements.txt
```

### 2. Training
The training pipeline reads from `configs/train_config.yaml`.
- **Configure**: Update `data_dir` to point to your dataset folder.
- **Run**:
  ```bash
  python -m src.training.train
  ```
- **Output**: Saves the best model to `output/checkpoints/best_model.pth`.

### 3. Inference
Run the model on a single study (Folder or File).
```bash
python -m src.inference.infer \
  --study_path "/path/to/dicom/study" \
  --model_path "output/checkpoints/best_model.pth" \
  --output "report.json"
```
**Output Example (JSON)**:
```json
{
  "study_id": "Anonymous_Study_001",
  "prediction": "Normal",
  "confidence": 0.82,
  "warnings": ["PHI Warning: Metadata contains 'PatientName'"]
}
```

### 4. Running Tests
Verify the pipeline logic with `pytest`.
```bash
python -m pytest tests/test_pipeline.py
```

---

## 📊 Data Logic vs Model

- **Dataset Class** (`src/data/dataset.py`):
  - Automatically discovers valid studies in the `data_dir`.
  - If no labels are provided, it assigns random labels (for engineering testing).
  - Skips "bad" files (like Spectroscopy) gracefully.

- **Mock Data**:
  - If your data directory is empty, the training script can generate 20 synthetic "Mock Studies" with simulated tumors to verify the pipeline flow end-to-end.
