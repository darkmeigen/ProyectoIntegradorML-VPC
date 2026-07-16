import yaml
from pathlib import Path
from src.shared.paths import get_project_root

class ConfigLoader:
    _instance = None
    _config = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(ConfigLoader, cls).__new__(cls)
            cls._instance._load_config()
        return cls._instance

    def _load_config(self):
        config_path = get_project_root() / "config" / "config.yaml"
        if not config_path.exists():
            raise FileNotFoundError(f"El archivo de configuración no existe: {config_path}")
        
        with open(config_path, "r", encoding="utf-8") as f:
            self._config = yaml.safe_load(f)

    @property
    def config(self):
        return self._config

def get_config():
    """Retorna el diccionario de configuración."""
    return ConfigLoader().config
