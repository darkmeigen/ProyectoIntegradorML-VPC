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

    def get_crop(self, img_array, box, margin=0.20):
        import cv2
        h, w, _ = img_array.shape
        x, y, bw, bh = box
        
        mx = int(bw * margin)
        my = int(bh * margin)
        
        x1 = x - mx
        y1 = y - my
        x2 = x + bw + mx
        y2 = y + bh + my
        
        pad_left = max(0, -x1)
        pad_top = max(0, -y1)
        pad_right = max(0, x2 - w)
        pad_bottom = max(0, y2 - h)
        
        x1_safe = max(0, x1)
        y1_safe = max(0, y1)
        x2_safe = min(w, x2)
        y2_safe = min(h, y2)
        
        crop = img_array[y1_safe:y2_safe, x1_safe:x2_safe]
        
        if pad_left > 0 or pad_top > 0 or pad_right > 0 or pad_bottom > 0:
            crop = cv2.copyMakeBorder(crop, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_REFLECT)
            
        return crop

    def detect_face_sam_v2(self, image_bytes):
        from services.temp_assets_service import temp_assets
        import cv2
        
        try:
            image = Image.open(io.BytesIO(image_bytes))
        except Exception as e:
            raise ValueError("Invalid image file")
            
        if image.mode != "RGB":
            image = image.convert("RGB")
            
        img_array = np.array(image)
        detector = registry_service.load_mtcnn()
        
        faces = detector.detect_faces(img_array)
        if not faces:
            raise ValueError("No se detectó un rostro válido. Utiliza una fotografía frontal, iluminada y con el rostro visible.")
        if len(faces) > 1:
            raise ValueError("Se detectaron varios rostros. Utiliza una fotografía con una sola persona.")
            
        face = faces[0]
        box = face['box']
        confidence = face['confidence']
        
        img_area = img_array.shape[0] * img_array.shape[1]
        face_area = box[2] * box[3]
        if face_area / img_area < 0.01:
            raise ValueError("El rostro ocupa una proporción insuficiente de la imagen para realizar una clasificación experimental.")
            
        try:
            crop_array = self.get_crop(img_array, box, margin=0.20)
            
            # Serialize to PNG to store in memory and return via url without compression artifacts
            crop_img = Image.fromarray(crop_array)
            buf = io.BytesIO()
            crop_img.save(buf, format="PNG")
            buf.seek(0)
            
            token = temp_assets.add_asset(buf.read(), content_type="image/png")
        except Exception as e:
            raise ValueError("No fue posible preparar la imagen con el mismo pipeline utilizado durante el entrenamiento.")
            
        return {
            "success": True,
            "crop_token": token,
            "crop_preview_url": f"/api/temp-assets/{token}",
            "expires_in_seconds": 180,
            "face_detection": {
                "faces_detected": 1,
                "confidence": confidence,
                "bounding_box": {
                    "x": box[0],
                    "y": box[1],
                    "width": box[2],
                    "height": box[3]
                },
                "margin": 0.20,
                "padding_mode": "REFLECT"
            }
        }

    def predict_sam_v2_from_token(self, crop_token):
        model_id = "sam_v2_face_crop"
        model_info = registry_service.get_model_info(model_id)
        if not model_info:
            raise ValueError("Model not found")
            
        from services.temp_assets_service import temp_assets
        data, content_type = temp_assets.get_asset(crop_token)
        if not data:
            raise ValueError("El recorte temporal expiró. Vuelve a seleccionar la imagen.")
            
        start_time = time.time()
        model = registry_service.load_sam_v2_model()
        
        # Reproduce exact pipeline
        import tensorflow as tf
        
        # Load from bytes using pillow -> array -> tf.image.resize
        # The bytes are from JPEG buf
        crop_img = Image.open(io.BytesIO(data))
        if crop_img.mode != "RGB":
            crop_img = crop_img.convert("RGB")
            
        crop_array = np.array(crop_img)
        x = tf.image.resize(crop_array, [224, 224], method="bilinear", antialias=False).numpy()
        x = np.expand_dims(x, axis=0)
        x = tf.keras.applications.vgg16.preprocess_input(x)
        
        preds = model.predict(x, verbose=0)[0]
        
        probs = {self.class_order[i]: float(preds[i]) for i in range(len(self.class_order))}
        max_class = max(probs, key=probs.get)
        
        inference_time_ms = (time.time() - start_time) * 1000
        
        # Optionally delete token immediately.
        # temp_assets.remove_asset(crop_token) 
        # I will keep it until TTL expires so user can still see preview.
        
        return {
            "success": True,
            "model_id": model_id,
            "model_status": model_info.get("status"),
            "predicted_class": max_class,
            "predicted_index": self.class_order.index(max_class),
            "probabilities": probs,
            "inference_time_ms": inference_time_ms,
            "preprocessing": "vgg16",
            "input_size": [224, 224],
            "probabilities_calibrated": False
        }

prediction_service = PredictionService()
