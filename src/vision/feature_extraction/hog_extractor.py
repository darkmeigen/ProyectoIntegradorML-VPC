import json
from pathlib import Path
from skimage.feature import hog

config_path = Path(__file__).parent / "extractor_config.json"
with open(config_path, "r") as f:
    config = json.load(f)
hog_cfg = config["hog"]

def extract_hog(preprocessed_image):
    """
    Extracts HOG features from a preprocessed image using the recovered parameters.
    Returns a 1D numpy array of 8100 features.
    """
    features = hog(
        preprocessed_image,
        orientations=hog_cfg["orientations"],
        pixels_per_cell=tuple(hog_cfg["pixels_per_cell"]),
        cells_per_block=tuple(hog_cfg["cells_per_block"]),
        visualize=False
    )
    return features
