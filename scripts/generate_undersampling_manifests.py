import pandas as pd
from pathlib import Path

def create_undersampling_manifests():
    base_dir = Path.cwd()
    split_path = base_dir / "data" / "metadata" / "split.csv"
    out_dir = base_dir / "data" / "experiments" / "balancing" / "undersampling"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    df = pd.read_csv(split_path)
    train_df = df[df["split"] == "train"].copy()
    
    # Minorities: keep all
    minorities = train_df[train_df["class_name"].isin(["Afro-ecuadorians", "European descendants", "Indigenous"])]
    
    # Majority: sample
    majority = train_df[train_df["class_name"] == "Mestizos"]
    
    seeds = [42, 52, 62]
    
    for seed in seeds:
        sampled_majority = majority.sample(n=35, random_state=seed)
        balanced_df = pd.concat([minorities, sampled_majority])
        balanced_df["split_original"] = "train"
        balanced_df["balancing_scenario"] = "undersampling"
        balanced_df["seed"] = seed
        
        # Sort or shuffle if needed, we can just sort by image_id for consistency
        balanced_df = balanced_df.sort_values(by="image_id")
        
        out_csv = out_dir / f"undersampling_seed_{seed}.csv"
        balanced_df[["image_id", "class_id", "class_name", "split_original", "balancing_scenario", "seed"]].to_csv(out_csv, index=False)
        print(f"Created {out_csv} with {len(balanced_df)} samples.")

if __name__ == "__main__":
    create_undersampling_manifests()
