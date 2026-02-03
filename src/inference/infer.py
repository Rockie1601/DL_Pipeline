import os
import argparse
import json
import torch
import logging
from src.data.ingestion import load_dicom_volume
from src.data.preprocessing import preprocess_with_metadata
from src.models.model_3d import Simple3DCNN
from src.utils.phi import check_phi, safe_log_message

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def run_inference(study_path: str, model_path: str, output_path: str = None):
    # 1. Load Data
    try:
        volume, metadata = load_dicom_volume(study_path)
    except Exception as e:
        logger.error(f"Failed to load series: {e}")
        return

    # Check PHI
    phi_warnings = check_phi(metadata)
    for w in phi_warnings:
        logger.warning(w)
    
    logger.info(f"Loaded study. Metadata: {safe_log_message(metadata)}")

    # 2. Preprocess
    # Assuming config for input shape, hardcoding for now as in training
    input_shape = (64, 128, 128)
    tensor = preprocess_with_metadata(volume, metadata, target_shape=input_shape, augment=False)
    
    # 3. Model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Simple3DCNN()
    
    if not os.path.exists(model_path):
        logger.error(f"Model checkpoint not found at {model_path}")
        return

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    # 4. Inference
    with torch.no_grad():
        inputs = tensor.unsqueeze(0).to(device) # Add Batch Dim: (1, C, D, H, W)
        output = model(inputs)
        prob = torch.sigmoid(output).item()
        
    prediction = "Abnormal" if prob > 0.5 else "Normal"
    
    # 5. Report
    report = {
        "study_id": os.path.basename(study_path), # minimal ID
        "prediction": prediction,
        "confidence": round(prob, 4),
        "model_version": "v1.0",
        "warnings": phi_warnings
    }
    
    print(json.dumps(report, indent=2))
    
    if output_path:
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2)
        logger.info(f"Report saved to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--study_path", type=str, required=True, help="Path to DICOM study folder")
    parser.add_argument("--model_path", type=str, required=True, help="Path to .pth checkpoint")
    parser.add_argument("--output", type=str, help="Path to save JSON report")
    
    args = parser.parse_args()
    run_inference(args.study_path, args.model_path, args.output)
