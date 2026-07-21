import json
import logging
from config import REGISTRY_PATH, MODELS_DIR

logger = logging.getLogger(__name__)

class ModelRegistryService:
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(ModelRegistryService, cls).__new__(cls)
            cls._instance.registry = {}
            cls._instance.sam_model = None
            cls._instance.sam_loaded = False
            cls._instance.sam_error = None
            cls._instance.load_registry()
        return cls._instance
        
    def load_registry(self):
        try:
            with open(REGISTRY_PATH, 'r', encoding='utf-8') as f:
                self.registry = json.load(f)
            logger.info("Models registry loaded.")
        except Exception as e:
            logger.error(f"Error loading registry: {e}")
            self.registry = {}
            
    def get_all_models(self):
        return self.registry
        
    def get_model_info(self, model_id):
        return self.registry.get(model_id)
        
    def load_sam_model(self):
        if self.sam_loaded:
            return self.sam_model
            
        try:
            # We delay importing tensorflow until necessary
            import tensorflow as tf
            sam_info = self.registry.get('sam_seed_52')
            if not sam_info:
                raise ValueError("SAM model info not found in registry.")
                
            # Replace prefix with the absolute mount point path logic
            artifact_path = sam_info['artifact']
            # e.g., artifact_path = "models/cnn/..." -> MODELS_DIR / "cnn/..."
            full_path = MODELS_DIR / artifact_path.replace("models/", "")
            
            logger.info(f"Loading SAM model from {full_path}...")
            self.sam_model = tf.keras.models.load_model(str(full_path))
            self.sam_loaded = True
            logger.info("SAM model loaded successfully.")
            return self.sam_model
        except Exception as e:
            self.sam_error = str(e)
            logger.error(f"Failed to load SAM model: {e}")
            raise e
            
registry_service = ModelRegistryService()
