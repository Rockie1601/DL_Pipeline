from typing import Dict, Any, List

def check_phi(metadata: Dict[str, Any]) -> List[str]:
    """
    Checks if metadata contains keys that might contain PHI.
    Returns a list of warnings.
    """
    phi_keys = [
        "PatientName", "PatientID", "PatientBirthDate", 
        "PatientSex", "AccessionNumber", "StudyID"
    ]
    
    warnings = []
    # Note: Our ingestion pipeline extracts minimal metadata, but if we passed full pydicom Dataset...
    # Here we check the dictionary we constructed.
    # We should NOT output these values in logs.
    
    for key in metadata:
        if key in phi_keys:
            warnings.append(f"PHI Warning: Metadata contains '{key}'. Do not log this value.")
            
    return warnings

def safe_log_message(metadata: Dict[str, Any]) -> str:
    """Returns a safe string summary of metadata."""
    safe_keys = ["SeriesInstanceUID", "Modality", "Shape", "PixelSpacing", "SliceThickness", "SortingMethod"]
    safe_data = {k: metadata.get(k, "N/A") for k in safe_keys}
    return str(safe_data)
