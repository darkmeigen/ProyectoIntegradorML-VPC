import cv2
import numpy as np
import base64
from skimage.feature import hog, local_binary_pattern

CONF_HOG = {"orientations": 9, "pixels_per_cell": (8, 8), "cells_per_block": (2, 2)}
CONF_LBP = {"radius": 1, "neighbors": 8, "grid_size": (4, 4)}

def img_to_base64(img):
    _, buffer = cv2.imencode('.png', img)
    return "data:image/png;base64," + base64.b64encode(buffer).decode('utf-8')

def extract_features(img_bytes):
    nparr = np.frombuffer(img_bytes, np.uint8)
    original = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if original is None:
        raise ValueError("Invalid image")
        
    # Standard resize
    resized = cv2.resize(original, (128, 128))
    
    # Grayscale
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    
    # Binary (for Hu)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # CLAHE (for HOG and LBP)
    clahe_obj = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    clahe = clahe_obj.apply(gray)
    
    # Bilateral (Optional but was in the original pipeline)
    clahe = cv2.bilateralFilter(clahe, 9, 75, 75)

    # 1. Hu Moments
    momentos = cv2.moments(binary)
    momentos_hu = cv2.HuMoments(momentos).flatten()
    hu_log = [
        -1.0 * np.sign(val) * np.log10(np.abs(val)) if val != 0 else 0.0
        for val in momentos_hu
    ]
    vector_hu = np.array(hu_log, dtype=np.float32).tolist()

    # 2. HOG
    vector_hog = hog(
        clahe,
        orientations=CONF_HOG["orientations"],
        pixels_per_cell=CONF_HOG["pixels_per_cell"],
        cells_per_block=CONF_HOG["cells_per_block"],
        visualize=False
    ).astype(np.float32).tolist()

    # 3. Spatial LBP
    cuadricula_alto, cuadricula_ancho = CONF_LBP["grid_size"]
    radio = CONF_LBP["radius"]
    vecinos = CONF_LBP["neighbors"]
    
    lbp_completo = local_binary_pattern(clahe, vecinos, radio, method="uniform")
    imagen_alto, imagen_ancho = clahe.shape
    celda_alto, celda_ancho = imagen_alto // cuadricula_alto, imagen_ancho // cuadricula_ancho
    
    histogramas_espaciales = []
    for r in range(cuadricula_alto):
        for c in range(cuadricula_ancho):
            celda = lbp_completo[r*celda_alto : (r+1)*celda_alto, c*celda_ancho : (c+1)*celda_ancho]
            histograma, _ = np.histogram(celda, bins=np.arange(0, vecinos + 3), range=(0, vecinos + 2))
            histograma = histograma.astype("float32")
            histograma /= (histograma.sum() + 1e-6)
            histogramas_espaciales.append(histograma)
            
    vector_lbp = np.concatenate(histogramas_espaciales).tolist()
    
    return {
        "features": {
            "hu": vector_hu,
            "hog": vector_hog,
            "lbp": vector_lbp
        },
        "stages": {
            "original": img_to_base64(original),
            "grayscale": img_to_base64(gray),
            "binary": img_to_base64(binary),
            "clahe": img_to_base64(clahe)
        }
    }
