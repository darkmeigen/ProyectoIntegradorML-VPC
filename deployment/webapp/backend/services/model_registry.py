import json
import logging
from pathlib import Path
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
            full_path = (MODELS_DIR / artifact_path.replace("models/", "")).resolve()
            
            logger.info(f"Loading SAM model from {full_path}...")
            self.sam_model = tf.keras.models.load_model(str(full_path))
            self.sam_loaded = True
            logger.info("SAM model loaded successfully.")
            return self.sam_model
        except Exception as e:
            self.sam_error = str(e)
            logger.error(f"Failed to load SAM model: {e}")
            raise e
            
    def load_sam_v2_model(self):
        if getattr(self, 'sam_v2_loaded', False):
            return self.sam_v2_model
            
        try:
            import tensorflow as tf
            sam_info = self.registry.get('sam_v2_face_crop')
            if not sam_info:
                raise ValueError("SAM v2 model info not found in registry.")
                
            from config import BASE_DIR
            artifact_path = sam_info['artifact']
            full_path = (Path(BASE_DIR) / artifact_path).resolve()
            
            logger.info(f"Loading SAM v2 model from {full_path}...")
            self.sam_v2_model = tf.keras.models.load_model(str(full_path))
            self.sam_v2_loaded = True
            logger.info("SAM v2 model loaded successfully.")
            return self.sam_v2_model
        except Exception as e:
            self.sam_v2_error = str(e)
            logger.error(f"Failed to load SAM v2 model: {e}")
            raise e
            
    def load_mtcnn(self):
        if getattr(self, 'mtcnn_loaded', False):
            return self.mtcnn_detector
            
        try:
            from mtcnn import MTCNN
            import tensorflow as tf
            logger.info("Loading MTCNN...")
            # Silence tensorflow output
            tf.get_logger().setLevel('ERROR')
            self.mtcnn_detector = MTCNN()
            self.mtcnn_loaded = True
            logger.info("MTCNN loaded successfully.")
            return self.mtcnn_detector
        except Exception as e:
            self.mtcnn_error = str(e)
            logger.error(f"Failed to load MTCNN: {e}")
            raise e

registry_service = ModelRegistryService()
