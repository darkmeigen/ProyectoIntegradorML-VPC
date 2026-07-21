import cv2
import json
from pathlib import Path

# Load config
config_path = Path(__file__).parent / "extractor_config.json"
with open(config_path, "r") as f:
    config = json.load(f)
prep_cfg = config["preprocessing"]

def resize_with_padding(image, target_size, border_type=cv2.BORDER_REFLECT_101):
    h, w = image.shape[:2]
    scale = target_size / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    pad_top = (target_size - new_h) // 2
    pad_bottom = target_size - new_h - pad_top
    pad_left = (target_size - new_w) // 2
    pad_right = target_size - new_w - pad_left
    return cv2.copyMakeBorder(resized, pad_top, pad_bottom, pad_left, pad_right, border_type)

def apply_preprocessing_pipeline(image):
    """
    Applies the full recovered preprocessing pipeline to a raw image array (color or grayscale).
    If it's already grayscale, it avoids cvtColor.
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
        
    target = prep_cfg["target_size"]
    resized = resize_with_padding(gray, target, cv2.BORDER_REFLECT_101)
    
    clahe = cv2.createCLAHE(
        clipLimit=prep_cfg["clahe"]["clip_limit"],
        tileGridSize=tuple(prep_cfg["clahe"]["tile_grid_size"])
    )
    img_clahe = clahe.apply(resized)
    
    d = prep_cfg["bilateral"]["d"]
    sc = prep_cfg["bilateral"]["sigma_color"]
    ss = prep_cfg["bilateral"]["sigma_space"]
    img_denoised = cv2.bilateralFilter(img_clahe, d=d, sigmaColor=sc, sigmaSpace=ss)
    
    # Emulate disk save/load serialization from original pipeline
    _, encoded = cv2.imencode('.png', img_denoised)
    reloaded = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
    return reloaded
