from services.model_adapters.sam_v1_adapter import SamV1Adapter
from services.model_adapters.sam_v2_adapter import SamV2Adapter
from services.model_adapters.mobilenet_friend_adapter import MobileNetFriendAdapter
from services.model_registry import registry_service

class PredictionOrchestrator:
    def __init__(self):
        self.adapters = {
            "sam_seed_52": SamV1Adapter(),
            "sam_v2_face_crop": SamV2Adapter(),
            "mobilenetv2_friend_corrected": MobileNetFriendAdapter(),
            # "rf_hog_optimized": HogRfAdapter(),
            # "svm_lbp_optimized": LbpSvmAdapter()
        }

    def predict(self, model_id, image_bytes):
        model_info = registry_service.get_model_info(model_id)
        if not model_info:
            return {"success": False, "error": f"Model {model_id} not found in registry."}

        if not model_info.get("inference_available", False):
            return {"success": False, "error": f"Inference not available for {model_id}."}

        adapter = self.adapters.get(model_id)
        if not adapter:
            return {"success": False, "error": f"Adapter for {model_id} not implemented."}

        return adapter.predict(model_info, image_bytes)

prediction_orchestrator = PredictionOrchestrator()
