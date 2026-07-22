import sys
import time
from pathlib import Path

import joblib
import numpy as np

from config import BASE_DIR
from services.model_adapters.base_adapter import BaseModelAdapter
from services.vision_service import extract_features


class ClassicalAdapter(BaseModelAdapter):
    def __init__(self):
        self.models = {}
        self.class_order = ["Afro-ecuadorians", "European descendants", "Indigenous", "Mestizos"]

    def _ensure_historical_modules(self):
        root = Path(BASE_DIR)
        for rel in ("src/machine/classical_optimization", "src/machine/classical"):
            module_path = str(root / rel)
            if module_path not in sys.path:
                sys.path.insert(0, module_path)

    def _load_model(self, model_info):
        model_id = model_info["model_id"]
        if model_id in self.models:
            return self.models[model_id]

        self._ensure_historical_modules()
        artifact = model_info.get("artifact_path") or model_info.get("artifact")
        if not artifact:
            raise ValueError("El modelo no tiene artefacto configurado.")

        model_path = Path(BASE_DIR) / artifact
        if not model_path.exists():
            raise ValueError(f"No se encontró el artefacto del modelo: {artifact}")

        model = joblib.load(model_path)
        self.models[model_id] = model
        return model

    def _feature_vector(self, model_info, image_bytes):
        descriptor = (model_info.get("descriptor") or "").lower()
        features = extract_features(image_bytes)["features"]

        if descriptor == "hog":
            vector = features["hog"]
        elif descriptor == "lbp":
            vector = features["lbp"]
        elif descriptor == "hu":
            vector = features["hu"]
        else:
            raise ValueError(f"Descriptor clásico no soportado: {descriptor}")

        return np.asarray(vector, dtype=np.float32).reshape(1, -1)

    def _probabilities(self, model, x, predicted_class):
        if hasattr(model, "predict_proba"):
            values = model.predict_proba(x)[0]
            return {self.class_order[i]: float(values[i]) for i in range(min(len(values), len(self.class_order)))}

        if hasattr(model, "decision_function"):
            values = np.asarray(model.decision_function(x)).reshape(-1)
            if values.size == len(self.class_order):
                shifted = values - np.max(values)
                exp = np.exp(shifted)
                probs = exp / (np.sum(exp) + 1e-12)
                return {self.class_order[i]: float(probs[i]) for i in range(len(self.class_order))}

        return {name: 1.0 if name == predicted_class else 0.0 for name in self.class_order}

    def predict(self, model_info, image_bytes):
        start_time = time.time()
        model = self._load_model(model_info)
        x = self._feature_vector(model_info, image_bytes)

        expected = getattr(model, "n_features_in_", None)
        if expected is not None and int(expected) != x.shape[1]:
            raise ValueError(
                f"El descriptor extraído tiene {x.shape[1]} valores, pero el modelo espera {expected}."
            )

        raw_pred = model.predict(x)[0]
        if isinstance(raw_pred, (int, np.integer)):
            predicted_class = self.class_order[int(raw_pred)]
        else:
            predicted_class = str(raw_pred)

        return {
            "success": True,
            "model_id": model_info["model_id"],
            "predicted_class": predicted_class,
            "probabilities": self._probabilities(model, x, predicted_class),
            "class_order": self.class_order,
            "inference_time_ms": (time.time() - start_time) * 1000,
            "preprocessing_used": model_info.get("preprocessing_id") or model_info.get("descriptor"),
            "model_loaded_from_cache": model_info["model_id"] in self.models,
        }
