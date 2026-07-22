import io
import time
import numpy as np
from PIL import Image
from services.model_adapters.base_adapter import BaseModelAdapter
from services.model_registry import registry_service
import logging

logger = logging.getLogger(__name__)

class MobileNetFriendAdapter(BaseModelAdapter):
    def __init__(self):
        super().__init__()
        self.model = None

    def _load_model(self, artifact_path: str):
        if self.model is None:
            import tensorflow as tf
            from config import MODELS_DIR
            full_path = (MODELS_DIR / artifact_path.replace("models/", "")).resolve()
            logger.info(f"Loading MobileNetV2 Friend model from {full_path}...")
            self.model = tf.keras.models.load_model(str(full_path))
        return self.model

    def predict(self, model_info: dict, image_bytes: bytes) -> dict:
        start_time = time.time()
        
        if not model_info.get("inference_available", False):
            raise ValueError("Inference is currently disabled for this model pending safety audit.")
            
        try:
            image = Image.open(io.BytesIO(image_bytes))
        except Exception as e:
            raise ValueError("Invalid image file")
            
        input_width, input_height = image.size
        
        if image.mode != "RGB":
            image = image.convert("RGB")
            
        import tensorflow as tf
        
        x_tensor = tf.image.resize(np.array(image), [128, 128], method="bilinear", antialias=False).numpy()
        x_tensor = np.expand_dims(x_tensor, axis=0)
        x_tensor = tf.keras.applications.mobilenet_v2.preprocess_input(x_tensor)
        
        artifact_path = model_info.get("artifact_path")
        model = self._load_model(artifact_path)
        
        preds = model.predict(x_tensor, verbose=0)[0]
        
        class_order = model_info.get("class_order", [])
        probs = {class_order[i]: float(preds[i]) for i in range(len(class_order))}
        max_class = max(probs, key=probs.get)
        
        inference_time_ms = (time.time() - start_time) * 1000
        
        return {
            "success": True,
            "model_id": model_info["model_id"],
            "predicted_class": max_class,
            "confidence": probs[max_class],
            "conclusive": probs[max_class] >= 0.45,
            "probabilities": probs,
            "inference_time_ms": inference_time_ms,
            "input_width": input_width,
            "input_height": input_height,
            "preprocessing_used": "mobilenet_v2"
        }
