import io
import time
import numpy as np
from PIL import Image
import cv2
from services.model_adapters.base_adapter import BaseModelAdapter
from services.model_registry import registry_service
from services.temp_assets_service import temp_assets

class SamV2Adapter(BaseModelAdapter):
    def get_square_bbox_with_padding(self, img_shape, box, margin_ratio=0.20):
        img_h, img_w = img_shape[:2]
        x, y, w, h = box
        
        cx = x + w / 2
        cy = y + h / 2
        
        max_side = max(w, h)
        side_length = int(max_side * (1 + margin_ratio * 2))
        half_side = side_length // 2
        
        x1 = int(cx - half_side)
        y1 = int(cy - half_side)
        x2 = int(cx + half_side)
        y2 = int(cy + half_side)
        
        pad_top = max(0, -y1)
        pad_bottom = max(0, y2 - img_h)
        pad_left = max(0, -x1)
        pad_right = max(0, x2 - img_w)
        
        x1_clamped = max(0, x1)
        y1_clamped = max(0, y1)
        x2_clamped = min(img_w, x2)
        y2_clamped = min(img_h, y2)
        
        return {
            "box_coords": (x1_clamped, y1_clamped, x2_clamped, y2_clamped),
            "padding": (pad_top, pad_bottom, pad_left, pad_right),
            "target_size": side_length
        }

    def detect_face(self, image_bytes: bytes) -> dict:
        start_time = time.time()
        try:
            img_bgr = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
            if img_bgr is None:
                raise ValueError("Invalid image file")
            img_array = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        except Exception as e:
            raise ValueError("Invalid image file")
        detector = registry_service.load_mtcnn()
        
        faces = detector.detect_faces(img_array)
        if not faces:
            raise ValueError("No se detectó un rostro válido.")
        if len(faces) > 1:
            raise ValueError("Múltiples rostros detectados. La imagen debe contener solo uno.")
            
        face = faces[0]
        box = face['box']
        conf = face['confidence']
        
        if box[2] <= 0 or box[3] <= 0:
            raise ValueError("Bounding box inválido")
            
        img_area = img_array.shape[0] * img_array.shape[1]
        face_area = box[2] * box[3]
        if face_area / img_area < 0.01:
            raise ValueError("El rostro ocupa una proporción insuficiente de la imagen.")
            
        crop_info = self.get_square_bbox_with_padding(img_array.shape, box, margin_ratio=0.20)
        x1, y1, x2, y2 = crop_info["box_coords"]
        pt, pb, pl, pr = crop_info["padding"]
        
        cropped = img_array[y1:y2, x1:x2]
        
        padding_mode_used = "REFLECT"
        if pt > 0 or pb > 0 or pl > 0 or pr > 0:
            try:
                cropped = cv2.copyMakeBorder(cropped, pt, pb, pl, pr, cv2.BORDER_REFLECT)
            except Exception:
                cropped = cv2.copyMakeBorder(cropped, pt, pb, pl, pr, cv2.BORDER_REPLICATE)
                padding_mode_used = "REPLICATE_FALLBACK"
                
        # Guardar en memoria de forma no destructiva (Numpy array temporal sería lo ideal, pero necesitamos mostrarlo)
        # We will save the crop array to a PNG in the temp_assets to avoid loss
        crop_img = Image.fromarray(cropped)
        buf = io.BytesIO()
        crop_img.save(buf, format="PNG")
        buf.seek(0)
        
        token = temp_assets.add_asset(buf.read(), content_type="image/png")
        
        return {
            "success": True,
            "crop_token": token,
            "crop_preview_url": f"/api/temp-assets/{token}",
            "expires_in_seconds": 180,
            "inference_time_ms": (time.time() - start_time) * 1000,
            "face_detection": {
                "faces_detected": 1,
                "confidence": float(conf),
                "bounding_box": {
                    "x": int(box[0]),
                    "y": int(box[1]),
                    "width": int(box[2]),
                    "height": int(box[3])
                },
                "margin": 0.20,
                "padding_mode": padding_mode_used,
                "dimensions": {
                    "width": cropped.shape[1],
                    "height": cropped.shape[0]
                }
            }
        }

    def predict_from_token(self, model_info: dict, crop_token: str) -> dict:
        data, content_type = temp_assets.get_asset(crop_token)
        if not data:
            raise ValueError("El recorte temporal expiró o es inválido.")
            
        start_time = time.time()
        
        crop_img = Image.open(io.BytesIO(data))
        if crop_img.mode != "RGB":
            crop_img = crop_img.convert("RGB")
        crop_array = np.array(crop_img)
        
        model = registry_service.load_sam_v2_model()
        import tensorflow as tf
        
        # Reproducir exactamente el flujo offline para lograr 1e-4 de diferencia:
        # Offline preproc usó cv2.resize y guardó como PNG. Pipeline A carga el PNG con keras load_img.
        import cv2
        import tensorflow as tf
        
        # 1. cv2.resize bilinear
        final_224 = cv2.resize(crop_array, (224, 224), interpolation=cv2.INTER_LINEAR)
        # 2. convertir a BGR como cv2.imwrite habría hecho
        final_bgr = cv2.cvtColor(final_224, cv2.COLOR_RGB2BGR)
        # 3. codificar a PNG
        _, png_bytes = cv2.imencode('.png', final_bgr)
        
        # 4. cargar con tf.keras.utils.load_img(target_size=(224,224))
        # wait, keras load_img reads as RGB, so we need to pass the png bytes
        img = tf.keras.utils.load_img(io.BytesIO(png_bytes.tobytes()), target_size=(224, 224))
        x_tensor = tf.keras.utils.img_to_array(img)
        x_tensor = np.expand_dims(x_tensor, axis=0)
        x_tensor = tf.keras.applications.vgg16.preprocess_input(x_tensor)
        
        preds = model.predict(x_tensor, verbose=0)[0]
        
        class_order = model_info.get("class_order", [])
        probs = {class_order[i]: float(preds[i]) for i in range(len(class_order))}
        max_class = max(probs, key=probs.get)
        
        inference_time_ms = (time.time() - start_time) * 1000
        
        return {
            "success": True,
            "model_id": model_info["model_id"],
            "predicted_class": max_class,
            "predicted_index": class_order.index(max_class) if max_class in class_order else -1,
            "confidence": probs[max_class],
            "conclusive": probs[max_class] >= 0.45,
            "probabilities": probs,
            "class_order": class_order,
            "inference_time_ms": inference_time_ms,
            "preprocessing": "tf_bilinear_vgg16",
            "input_size": [224, 224]
        }

    def predict(self, model_info: dict, image_bytes: bytes) -> dict:
        # End to end prediction for regressions or generic endpoint without preview
        det_res = self.detect_face(image_bytes)
        token = det_res["crop_token"]
        res = self.predict_from_token(model_info, token)
        # cleanup token directly since we don't need it
        temp_assets.remove_asset(token)
        return res
