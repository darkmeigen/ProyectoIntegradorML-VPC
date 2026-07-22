import json
from pathlib import Path
from config import BASE_DIR

class ClusteringService:
    def __init__(self):
        self.data_dir = Path(BASE_DIR) / "data" / "clustering"
        
    def get_summary(self):
        manifest_path = self.data_dir / "notebook_manifest.json"
        if not manifest_path.exists():
            return {"error": "Clustering data not found"}
        with open(manifest_path, "r", encoding="utf-8") as f:
            return json.load(f)
            
    def get_cells(self):
        cells_path = self.data_dir / "cells.json"
        if not cells_path.exists():
            return {"error": "Cells data not found"}
        with open(cells_path, "r", encoding="utf-8") as f:
            return json.load(f)

clustering_service = ClusteringService()
