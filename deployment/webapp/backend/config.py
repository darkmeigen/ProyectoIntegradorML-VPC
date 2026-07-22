import os
from pathlib import Path

LOCAL_REPO_ROOT = Path(__file__).resolve().parents[3]
BASE_DIR = Path(os.getenv("BASE_DIR", LOCAL_REPO_ROOT))
MODELS_DIR = Path(os.getenv("MODELS_DIR", BASE_DIR / "models"))
RESULTS_DIR = Path(os.getenv("RESULTS_DIR", BASE_DIR / "results"))
DATA_METADATA_DIR = Path(os.getenv("DATA_METADATA_DIR", BASE_DIR / "data" / "metadata"))
CONFIG_DIR = Path(os.getenv("CONFIG_DIR", BASE_DIR / "deployment" / "webapp" / "config"))

REGISTRY_PATH = CONFIG_DIR / "models_registry.json"
MAX_UPLOAD_SIZE = 5 * 1024 * 1024  # 5 MB
ALLOWED_MIME_TYPES = ["image/jpeg", "image/png", "image/webp"]
