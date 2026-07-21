import os
import json
from pathlib import Path

def main():
    base_dir = Path.cwd()
    models_dir = base_dir / "models" / "classical" / "optimized"
    
    combinations = [
        ("hu", "svm"), ("hog", "svm"), ("lbp", "svm"),
        ("hu", "random_forest"), ("hog", "random_forest"), ("lbp", "random_forest")
    ]
    
    for desc, clf in combinations:
        meta_path = models_dir / clf / desc / "metadata.json"
        if meta_path.exists():
            with open(meta_path, "r") as f:
                data = json.load(f)
            data["search_time"] = "not_available"
            with open(meta_path, "w") as f:
                json.dump(data, f, indent=4)
                
if __name__ == "__main__":
    main()
