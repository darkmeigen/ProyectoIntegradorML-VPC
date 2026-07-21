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
