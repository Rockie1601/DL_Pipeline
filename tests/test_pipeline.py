import pytest
import numpy as np
import torch
import shutil
import os
from src.data.ingestion import load_dicom_series
from src.data.preprocessing import preprocess
from src.data.dataset import generate_mock_dataset
from src.utils.phi import check_phi

@pytest.fixture
def mock_dicom_dir(tmp_path):
    """Generates a temporary mock DICOM dataset for testing"""
    d = tmp_path / "mock_data"
    generate_mock_dataset(str(d), num_studies=2, num_slices=5)
    return str(d)

def test_load_dicom_series(mock_dicom_dir):
    study_path = os.path.join(mock_dicom_dir, os.listdir(mock_dicom_dir)[0])
    volume, metadata = load_dicom_series(study_path)
    
    assert volume.shape[0] == 5 # 5 slices
    assert metadata["Modality"] == "CT"
    assert metadata["SortingMethod"] in ["ImagePositionPatient", "InstanceNumber"]

def test_preprocessing():
    # Create random volume (D, H, W)
    vol = np.random.rand(20, 256, 256).astype(np.float32)
    
    target_shape = (10, 64, 64)
    tensor = preprocess(vol, target_shape=target_shape, augment=False)
    
    assert tensor.shape == (1, 10, 64, 64) # C, D, H, W
    assert tensor.min() >= 0.0
    assert tensor.max() <= 1.0

def test_phi_safety():
    metadata = {
        "SeriesInstanceUID": "1.2.3",
        "PatientName": "John Doe",
        "PatientID": "12345"
    }
    warnings = check_phi(metadata)
    assert len(warnings) == 2
    assert "PatientName" in warnings[0] or "PatientName" in warnings[1]

def test_dataset_handling(mock_dicom_dir):
    from src.data.dataset import DICOMDataset
    
    ds = DICOMDataset(mock_dicom_dir, mode='train', val_split=0.0) # force all to train
    assert len(ds) == 2
    
    data, label = ds[0]
    assert data.shape == (1, 64, 128, 128) # Default target shape
    assert isinstance(label, torch.Tensor)
