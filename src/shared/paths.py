import os
from pathlib import Path

# Raíz del proyecto: sube dos niveles desde este script (src/shared/paths.py -> src -> ProyectoIntegradorML-VCP)
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

def get_project_root() -> Path:
    return PROJECT_ROOT

def get_path(relative_path: str) -> Path:
    """
    Retorna una ruta absoluta basada en una ruta relativa a la raíz del proyecto.
    Crea el directorio padre si no existe.
    """
    path = PROJECT_ROOT / relative_path
    
    # Si la ruta parece un archivo (tiene extensión), asegurar que exista su directorio padre
    if path.suffix:
        path.parent.mkdir(parents=True, exist_ok=True)
    else:
        path.mkdir(parents=True, exist_ok=True)
        
    return path
