import io
import time
import json
import logging
import numpy as np
from PIL import Image
from services.model_registry import registry_service
from config import DATA_METADATA_DIR

logger = logging.getLogger(__name__)

class PredictionService:
    def __init__(self):
        self.class_order = ["Afro-ecuadorians", "European descendants", "Indigenous", "Mestizos"]
        
    def predict(self, model_id, image_bytes):
        model_info = registry_service.get_model_info(model_id)
        if not model_info:
            raise ValueError("Model not found")
        if not model_info.get("inference_available", False):
            raise ValueError("Inference is not available for this model")
            
        start_time = time.time()
        
        # Load image
        try:
            image = Image.open(io.BytesIO(image_bytes))
        except Exception as e:
            raise ValueError("Invalid image file")
            
        input_width, input_height = image.size
            
        if image.mode != "RGB":
            image = image.convert("RGB")
            
        # Ensure model is loaded
        model = registry_service.load_sam_model()
        was_cached = registry_service.sam_loaded
        
        # Process image for VGG16 (SAM)
        import tensorflow as tf
        x = tf.image.decode_image(image_bytes, channels=3, expand_animations=False)
        x = tf.image.resize(x, [224, 224])
        x = tf.expand_dims(x, 0)
        x = tf.keras.applications.vgg16.preprocess_input(x)
        
        # Predict
        preds = model.predict(x, verbose=0)[0]
        
        # Convert to native python floats
        probs = {self.class_order[i]: float(preds[i]) for i in range(len(self.class_order))}
        
        max_class = max(probs, key=probs.get)
        max_prob = probs[max_class]
        
        conclusive = max_prob >= 0.45
        
        inference_time_ms = (time.time() - start_time) * 1000
        
        return {
            "success": True,
            "model_id": model_id,
            "predicted_class": max_class,
            "confidence": max_prob,
            "conclusive": conclusive,
            "probabilities": probs,
            "inference_time_ms": inference_time_ms,
            "input_width": input_width,
            "input_height": input_height,
            "preprocessing_used": "vgg16",
            "class_order": self.class_order,
            "threshold_used": 0.45,
            "model_loaded_from_cache": was_cached
        }

prediction_service = PredictionService()
