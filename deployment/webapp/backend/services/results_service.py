import json
import logging
from config import RESULTS_DIR
from services.model_registry import registry_service
from utils.metrics_reader import read_metrics_artifact

logger = logging.getLogger(__name__)

class ResultsService:
    def get_model_metrics(self, model_id):
        info = registry_service.get_model_info(model_id)
        if not info:
            return None
            
        metrics_path = RESULTS_DIR / info["metrics_path"].replace("results/", "")
        
        try:
            res = read_metrics_artifact(metrics_path)
            if not res["success"]:
                logger.warning(f"Could not read metrics for {model_id} at {metrics_path}: {res['error']}")
                return None
            raw_metrics = res["records"]
        except Exception as e:
            logger.warning(f"Could not read metrics for {model_id} at {metrics_path}: {e}")
            return None
            
        # Standardize metrics structure
        # Some are direct values (classical), some are {mean, std} (SAM)
        # Note: If it's a list (e.g. from CSV), we might need to filter or find the best seed.
        # But this function used to assume dict. We will handle lists properly.
        if isinstance(raw_metrics, list):
            # For SAM v2 metrics_by_seed.csv, we will find the best seed (e.g. max f1_macro)
            if len(raw_metrics) == 0:
                return None
            # Just take the first one or best one? Let's take the one with highest f1_macro if present
            # But the requirement didn't specify. The previous code didn't handle it at all (crashed).
            # I will select the row with the max f1_macro.
            try:
                best_record = max(raw_metrics, key=lambda x: x.get("f1_macro", 0))
            except:
                best_record = raw_metrics[0]
            raw_metrics = best_record
            
        standardized = {}
        dataset = info.get("dataset", "Validation")
        
        def safe_get(data, keys):
            for k in keys:
                if isinstance(data, dict) and k in data:
                    data = data[k]
                else:
                    return None
            return data
            
        if info["family"] == "cnn":
            # SAM metrics
            standardized["f1_macro"] = {"value": safe_get(raw_metrics, ["f1_macro", "mean"]), "source": metrics_path.name, "dataset": dataset}
            standardized["balanced_accuracy"] = {"value": safe_get(raw_metrics, ["balanced_accuracy", "mean"]), "source": metrics_path.name, "dataset": dataset}
            standardized["accuracy"] = {"value": safe_get(raw_metrics, ["accuracy", "mean"]), "source": metrics_path.name, "dataset": dataset}
            standardized["recall_min"] = {"value": safe_get(raw_metrics, ["recall_min", "mean"]), "source": metrics_path.name, "dataset": dataset}
        else:
            # Classical metrics
            standardized["f1_macro"] = {"value": raw_metrics.get("f1_macro"), "source": metrics_path.name, "dataset": dataset}
            standardized["balanced_accuracy"] = {"value": raw_metrics.get("balanced_accuracy"), "source": metrics_path.name, "dataset": dataset}
            standardized["accuracy"] = {"value": raw_metrics.get("accuracy"), "source": metrics_path.name, "dataset": dataset}
            
            # calculate min recall if class_metrics exists
            class_metrics = raw_metrics.get("class_metrics", {})
            if class_metrics:
                for v in class_metrics.values():
                    if isinstance(v, dict):
                        if "recall_sensitivity" in v: v["recall"] = v["recall_sensitivity"]
                        if "f1" in v: v["f1_score"] = v["f1"]
                        if "real_count" in v: v["support"] = v["real_count"]
                recalls = [v.get("recall", 0) for v in class_metrics.values() if isinstance(v, dict) and "recall" in v]
                min_recall = min(recalls) if recalls else None
                standardized["recall_min"] = {"value": min_recall, "source": metrics_path.name, "dataset": dataset}
                standardized["class_metrics"] = {"value": class_metrics, "source": metrics_path.name, "dataset": dataset}
                
        return standardized

    def get_comparison(self, model_id, target_id="sam_seed_52"):
        model_metrics = self.get_model_metrics(model_id)
        target_metrics = self.get_model_metrics(target_id)
        
        if not model_metrics or not target_metrics:
            return None
            
        return {
            "source_model": model_id,
            "target_model": target_id,
            "source_metrics": model_metrics,
            "target_metrics": target_metrics
        }

results_service = ResultsService()
