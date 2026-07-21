import os
from pathlib import Path

# Directorios Oficiales Protegidos
ROOT_DIR = Path(".").resolve()
DATA_DIR = ROOT_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed" / "clahe"
METADATA_DIR = DATA_DIR / "metadata"

# Directorios de Resultados para Faithful
EXPERIMENTS_DIR = ROOT_DIR / "results" / "cnn" / "experiments"
MODELS_DIR = ROOT_DIR / "models" / "cnn" / "experiments"

RESULTS_FAITHFUL_DIR = EXPERIMENTS_DIR / "mobilenetv2_friend"
MODELS_FAITHFUL_DIR = MODELS_DIR / "mobilenetv2_friend"

# Hiperparámetros (Faithful)
INPUT_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 1e-4
SEED = 42

CLASS_NAMES = ["Afro-ecuadorians", "European descendants", "Indigenous", "Mestizos"]
