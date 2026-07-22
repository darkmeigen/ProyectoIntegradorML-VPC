class BaseModelAdapter:
    def predict(self, model_info, image_bytes):
        """
        Takes model info from registry and raw image bytes.
        Returns a dict:
        {
            "success": True/False,
            "predicted_class": str,
            "probabilities": { class_name: prob, ... },
            "inference_time_ms": float,
            "preprocessing_used": str,
            "error": str (if failed)
        }
        """
        raise NotImplementedError("Subclasses must implement predict()")
