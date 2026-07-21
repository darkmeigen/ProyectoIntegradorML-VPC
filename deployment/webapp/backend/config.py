import os
from pathlib import Path

# Paths are relative to the working directory (/app in docker)
BASE_DIR = Path(os.getenv("BASE_DIR", "/app"))
MODELS_DIR = Path(os.getenv("MODELS_DIR", "/app/models"))
RESULTS_DIR = Path(os.getenv("RESULTS_DIR", "/app/results"))
DATA_METADATA_DIR = Path(os.getenv("DATA_METADATA_DIR", "/app/data/metadata"))
CONFIG_DIR = Path(os.getenv("CONFIG_DIR", "/app/config"))

REGISTRY_PATH = CONFIG_DIR / "models_registry.json"
MAX_UPLOAD_SIZE = 5 * 1024 * 1024  # 5 MB
ALLOWED_MIME_TYPES = ["image/jpeg", "image/png", "image/webp"]
