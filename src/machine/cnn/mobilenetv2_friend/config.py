from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent.parent
METADATA_DIR = PROJECT_ROOT / "data" / "metadata"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "clahe"
RESULTS_DIR = PROJECT_ROOT / "results" / "cnn" / "experiments" / "mobilenetv2_friend"
MODELS_DIR = PROJECT_ROOT / "models" / "cnn" / "experiments" / "mobilenetv2_friend"

DATA_INTEGRITY_AUDIT_PATH = RESULTS_DIR / "data_integrity_audit.json"

# Experiment settings
EXPERIMENT_ID = "mobilenetv2_friend"
SEED = 42
INPUT_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 1e-4
NUM_CLASSES = 4

import json

class_map_path = METADATA_DIR / "class_mapping.json"
if class_map_path.exists():
    with open(class_map_path, 'r') as f:
        cmap = json.load(f)
    CLASS_NAMES = [k for k, v in sorted(cmap.items(), key=lambda item: item[1])]
else:
    CLASS_NAMES = ['A', 'B', 'C', 'D']
