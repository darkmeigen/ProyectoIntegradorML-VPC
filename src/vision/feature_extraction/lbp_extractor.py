import json
import numpy as np
from pathlib import Path
from skimage.feature import local_binary_pattern

config_path = Path(__file__).parent / "extractor_config.json"
with open(config_path, "r") as f:
    config = json.load(f)
lbp_cfg = config["lbp"]

def extract_spatial_lbp(preprocessed_image):
    """
    Extracts LBP features applying a 4x4 spatial histogram.
    Returns a 1D numpy array of 160 features.
    """
    grid_h, grid_w = lbp_cfg["grid_size"]
    R = lbp_cfg["radius"]
    P = lbp_cfg["neighbors"]
    method = lbp_cfg["method"]
    
    lbp_full = local_binary_pattern(preprocessed_image, P, R, method=method)
    
    img_h, img_w = preprocessed_image.shape
    cell_h = img_h // grid_h
    cell_w = img_w // grid_w
    
    spatial_histograms = []
    
    for i in range(grid_h):
        for j in range(grid_w):
            cell = lbp_full[i*cell_h:(i+1)*cell_h, j*cell_w:(j+1)*cell_w]
            hist, _ = np.histogram(cell.ravel(), bins=10, range=(0, 10))
            hist = hist.astype(np.float32)
            hist /= (hist.sum() + 1e-7)
            spatial_histograms.extend(hist.tolist())
            
    return np.array(spatial_histograms)
