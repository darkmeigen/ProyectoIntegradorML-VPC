import json
from pathlib import Path
from config import BASE_DIR

class ClusteringService:
    def __init__(self):
        self.webapp_dir = Path(BASE_DIR) / "deployment" / "webapp"
        self.data_dir = self.webapp_dir / "data" / "clustering"
        self.audit_dir = self.webapp_dir / "audits" / "clustering"
        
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

    def get_notebook_info(self):
        audit_path = self.audit_dir / "notebook_original_audit.json"
        if not audit_path.exists():
            return {"error": "Audit info not found"}
        with open(audit_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def list_figures(self):
        figures_dir = self.data_dir / "figures"
        if not figures_dir.exists():
            return []
        return [
            {
                "filename": path.name,
                "url": f"/api/clustering/figures/{path.name}",
                "size_bytes": path.stat().st_size
            }
            for path in sorted(figures_dir.glob("*"))
            if path.is_file()
        ]

    def list_tables(self):
        tables_dir = self.data_dir / "tables"
        if not tables_dir.exists():
            return []
        return [
            {
                "filename": path.name,
                "url": f"/api/clustering/tables/{path.name}",
                "size_bytes": path.stat().st_size
            }
            for path in sorted(tables_dir.glob("*"))
            if path.is_file()
        ]

    def get_figure_path(self, filename: str):
        return self.data_dir / "figures" / Path(filename).name

    def get_table_path(self, filename: str):
        return self.data_dir / "tables" / Path(filename).name

clustering_service = ClusteringService()
