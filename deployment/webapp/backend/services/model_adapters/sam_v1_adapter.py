from services.model_adapters.base_adapter import BaseModelAdapter
from services.prediction_service import prediction_service

class SamV1Adapter(BaseModelAdapter):
    def predict(self, model_info, image_bytes):
        # S.A.M. v1 adapter just uses the old service directly
        try:
            # We pass 'sam_v1' instead of the model_id because the old prediction_service 
            # uses model_id to look up the registry. If the old registry still has 'sam_seed_52', 
            # we need to be careful. But we just updated the registry, so 'sam_v1' is the correct key.
            res = prediction_service.predict(model_info["model_id"], image_bytes)
            return {
                "success": True,
                "predicted_class": res["predicted_class"],
                "probabilities": res["probabilities"],
                "class_order": res.get("class_order", model_info.get("class_order", [])),
                "inference_time_ms": res["inference_time_ms"],
                "preprocessing_used": res["preprocessing_used"],
                "model_loaded_from_cache": res.get("model_loaded_from_cache", False)
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }
