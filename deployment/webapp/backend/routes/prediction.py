from fastapi import APIRouter, HTTPException, File, UploadFile, Form
from services.prediction_service import prediction_service
from config import MAX_UPLOAD_SIZE, ALLOWED_MIME_TYPES

router = APIRouter(prefix="/predict", tags=["prediction"])

@router.post("/")
async def predict_image(
    model_id: str = Form(...),
    image: UploadFile = File(...)
):
    if image.content_type not in ALLOWED_MIME_TYPES:
        raise HTTPException(status_code=400, detail="Invalid file type. Only JPEG, PNG and WEBP are allowed.")
        
    image_bytes = await image.read()
    if len(image_bytes) > MAX_UPLOAD_SIZE:
        raise HTTPException(status_code=400, detail="File too large. Maximum size is 5MB.")
        
    if len(image_bytes) == 0:
        raise HTTPException(status_code=400, detail="File is empty.")
        
    try:
        result = prediction_service.predict(model_id, image_bytes)
        return result
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")

@router.post("/sam_v2_face_crop/detect-face")
async def detect_face_sam_v2(
    image: UploadFile = File(...)
):
    from services.model_registry import registry_service
    info = registry_service.get_model_info("sam_v2_face_crop")
    if not info or not info.get("inference_available", False):
        raise HTTPException(status_code=403, detail="Inference is not available for this model")

    if image.content_type not in ALLOWED_MIME_TYPES:
        raise HTTPException(status_code=400, detail="Invalid file type. Only JPEG, PNG and WEBP are allowed.")
        
    image_bytes = await image.read()
    if len(image_bytes) > MAX_UPLOAD_SIZE:
        raise HTTPException(status_code=400, detail="File too large. Maximum size is 5MB.")
        
    if len(image_bytes) == 0:
        raise HTTPException(status_code=400, detail="File is empty.")
        
    try:
        from services.prediction_orchestrator import prediction_orchestrator
        adapter = prediction_orchestrator.adapters["sam_v2_face_crop"]
        result = adapter.detect_face(image_bytes)
        return result
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Detection error: {str(e)}")

from pydantic import BaseModel
class PredictRequest(BaseModel):
    crop_token: str

@router.post("/sam_v2_face_crop/predict")
async def predict_sam_v2(
    request: PredictRequest
):
    from services.model_registry import registry_service
    info = registry_service.get_model_info("sam_v2_face_crop")
    if not info or not info.get("inference_available", False):
        raise HTTPException(status_code=403, detail="Inference is not available for this model")

    if not request.crop_token:
        raise HTTPException(status_code=400, detail="Missing crop_token")
        
    try:
        from services.prediction_orchestrator import prediction_orchestrator
        adapter = prediction_orchestrator.adapters["sam_v2_face_crop"]
        result = adapter.predict_from_token(info, request.crop_token)
        return result
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")

@router.post("/{model_id}")
async def predict_image_by_id(
    model_id: str,
    image: UploadFile = File(...)
):
    from services.prediction_orchestrator import prediction_orchestrator
    if image.content_type not in ALLOWED_MIME_TYPES:
        raise HTTPException(status_code=400, detail="Invalid file type. Only JPEG, PNG and WEBP are allowed.")
        
    image_bytes = await image.read()
    if len(image_bytes) > MAX_UPLOAD_SIZE:
        raise HTTPException(status_code=400, detail="File too large. Maximum size is 5MB.")
        
    if len(image_bytes) == 0:
        raise HTTPException(status_code=400, detail="File is empty.")
        
    try:
        result = prediction_orchestrator.predict(model_id, image_bytes)
        if not result.get("success"):
            raise HTTPException(status_code=400, detail=result.get("error", "Unknown error"))
        return result
    except HTTPException:
        raise
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")
