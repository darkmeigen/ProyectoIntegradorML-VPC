import time
from datetime import datetime
import json
from pathlib import Path

def print_start_experiment(idx, total, desc, clf, n_train, n_val, n_features, n_iter, cv_folds, total_fits, n_jobs):
    print("="*60, flush=True)
    print(f"EXPERIMENTO {idx}/{total}", flush=True)
    print(f"Descriptor: {desc.upper()}", flush=True)
    print(f"Clasificador: {clf.upper()}", flush=True)
    print(f"Train: {n_train} imágenes", flush=True)
    print(f"Validation: {n_val} imágenes", flush=True)
    print(f"Características: {n_features}", flush=True)
    print(f"RandomizedSearchCV: {n_iter} candidatos", flush=True)
    print(f"Cross-validation: {cv_folds} folds", flush=True)
    print(f"Total esperado: {total_fits} ajustes", flush=True)
    print(f"Dispositivo: CPU", flush=True)
    print(f"n_jobs: {n_jobs}", flush=True)
    print(f"Hora de inicio: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    print("="*60, flush=True)

def print_end_experiment(desc, clf, best_cv, std_cv, f1_val, bacc_val, search_time, total_time, model_path, model_size, idx, total):
    print("="*60, flush=True)
    print(f"FINALIZADO: {desc.upper()} + {clf.upper()}", flush=True)
    print(f"Mejor F1 macro CV: {best_cv:.4f}", flush=True)
    print(f"Desviación CV: {std_cv:.4f}", flush=True)
    print(f"F1 macro validation: {f1_val:.4f}", flush=True)
    print(f"Balanced accuracy validation: {bacc_val:.4f}", flush=True)
    print(f"Tiempo de búsqueda: {search_time:.2f}s", flush=True)
    print(f"Tiempo total: {total_time:.2f}s", flush=True)
    print(f"Modelo guardado: {model_path}", flush=True)
    print(f"Tamaño del modelo: {model_size/1024/1024:.2f} MB", flush=True)
    print(f"Progreso global: {idx}/{total}", flush=True)
    print("="*60, flush=True)

class RunState:
    def __init__(self, path):
        self.path = Path(path)
        self.state = {}
        self.load()

    def load(self):
        if self.path.exists():
            with open(self.path, "r") as f:
                self.state = json.load(f)
        else:
            self.state = {"runs": {}}

    def save(self):
        with open(self.path, "w") as f:
            json.dump(self.state, f, indent=4)

    def get_run(self, desc, clf):
        key = f"{desc}_{clf}"
        return self.state["runs"].get(key)

    def update_run(self, desc, clf, status, **kwargs):
        key = f"{desc}_{clf}"
        if key not in self.state["runs"]:
            self.state["runs"][key] = {}
        
        self.state["runs"][key]["status"] = status
        for k, v in kwargs.items():
            self.state["runs"][key][k] = v
        self.save()
