import pydicom
import os
import sys

def inspect_files(folder):
    files = [f for f in os.listdir(folder) if f.endswith('.dcm')]
    print(f"Found {len(files)} DCM files.")
    
    for f in files:
        path = os.path.join(folder, f)
        try:
            ds = pydicom.dcmread(path)
            print(f"\n--- {f} ---")
            print(f"Modality: {ds.get('Modality', 'Unknown')}")
            print(f"SOPClassUID: {ds.SOPClassUID} ({ds.SOPClassUID.name})")
            print(f"SeriesUID: {ds.get('SeriesInstanceUID', 'N/A')}")
            
            if 'PixelData' in ds:
                shape = ds.pixel_array.shape
                print(f"Pixel Shape: {shape}")
                print(f"Min/Max: {ds.pixel_array.min()}/{ds.pixel_array.max()}")
            else:
                print("No Pixel Data found.")
                
            if 'NumberOfFrames' in ds:
                print(f"Num Frames: {ds.NumberOfFrames}")
                
        except Exception as e:
            print(f"Error reading {f}: {e}")

if __name__ == "__main__":
    folder = "/Users/vijayrakeshreddybandela/Downloads/SiemensSpectro"
    inspect_files(folder)
