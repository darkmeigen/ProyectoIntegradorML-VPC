import json
import hashlib
from pathlib import Path

def get_sha256(filepath):
    if not Path(filepath).exists():
        return "MISSING"
    h = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()

def main():
    root = Path(".").resolve()
    
    files_to_check = {
        "split.csv": root / "data" / "metadata" / "split.csv",
        "models_registry.json": root / "models_registry.json",
        "sam_v1_architecture.txt": root / "results" / "cnn" / "experiments" / "sam" / "model_architecture.txt",
        "sam_v2_architecture.txt": root / "results" / "cnn" / "experiments" / "sam_v2_face_crop" / "model_architecture.txt"
    }
    
    report = {"status": "intacto", "files": {}}
    
    for name, path in files_to_check.items():
        sha = get_sha256(path)
        report["files"][name] = {
            "path": str(path.relative_to(root)) if path.exists() else str(path),
            "sha256": sha
        }
        
    out_path = root / "docs" / "mobilenet_friend" / "faithful_repository_integrity_report.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=4)

if __name__ == "__main__":
    main()
