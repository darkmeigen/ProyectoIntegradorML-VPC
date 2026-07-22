from fastapi import APIRouter, File, UploadFile, HTTPException
from services.vision_service import extract_features

router = APIRouter(prefix="/vision", tags=["vision"])

@router.post("/extract-live")
async def extract_live(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
        raise HTTPException(status_code=400, detail="Invalid file format")
        
    try:
        content = await file.read()
        results = extract_features(content)
        return results
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/pipeline")
async def get_vision_pipeline():
    return {
        "classical": [
            {"step": "Escala de grises", "description": "Conversión de RGB a un canal de luminancia.", "params": {}},
            {"step": "Resize", "description": "Redimensionamiento estandarizado", "params": {"width": 128, "height": 128}},
            {"step": "CLAHE", "description": "Ecualización adaptativa de histograma para mejorar contraste", "params": {"clipLimit": 2.0, "tileGridSize": [8, 8]}},
            {"step": "Filtro Bilateral", "description": "Reducción de ruido preservando bordes", "params": {"d": 9, "sigmaColor": 75, "sigmaSpace": 75}},
            {"step": "Hu Moments", "description": "Extracción de invariantes de forma", "params": {"features": 7}},
            {"step": "HOG", "description": "Histograma de gradientes orientados", "params": {"orientations": 9, "pixels_per_cell": [8, 8], "cells_per_block": [2, 2], "features": 8100}},
            {"step": "Spatial LBP", "description": "Local Binary Patterns espaciales", "params": {"radius": 1, "P": 8, "method": "uniform", "grid": "4x4", "bins": 10, "features": 160}}
        ],
        "cnn": [
            {"step": "Lectura RGB", "description": "Carga de imagen en sus 3 canales originales.", "params": {}},
            {"step": "Resize", "description": "Redimensionamiento requerido por VGG16", "params": {"width": 224, "height": 224}},
            {"step": "Preprocesamiento VGG16", "description": "Preprocesamiento interno de pesos ImageNet", "params": {"type": "caffe", "center": True, "scale": False}},
            {"step": "Inferencia S.A.M.", "description": "Predicción probabilística con el cabezal denso.", "params": {"classes": 4}}
        ],
        "dataset_info": {
            "total_images": 365,
            "train": 301,
            "validation": 64,
            "test": 65
        }
    }
