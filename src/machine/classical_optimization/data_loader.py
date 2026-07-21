import pandas as pd
from pathlib import Path

def load_data(descriptor: str):
    """
    Carga el dataset de caracteristicas especificado y lo une con el split oficial.
    Utiliza class_id de split.csv como variable objetivo oficial.
    """
    base_dir = Path.cwd()
    features_dir = base_dir / "data" / "features"
    metadata_dir = base_dir / "data" / "metadata"
    
    split_df = pd.read_csv(metadata_dir / "split.csv")
    features_path = features_dir / f"features_{descriptor}.csv"
    features_df = pd.read_csv(features_path)
    
    merged_df = pd.merge(
        features_df,
        split_df[["image_id", "split", "class_id"]],
        on="image_id",
        how="inner"
    )
    
    train_df = merged_df[merged_df["split"] == "train"].copy()
    val_df = merged_df[merged_df["split"] == "validation"].copy()
    test_df = merged_df[merged_df["split"] == "test"].copy()
    
    return train_df, val_df, test_df

def get_X_y(df):
    """
    Separa features y variable objetivo oficial (class_id).
    Elimina metadatos estrictamente.
    """
    meta_cols = ["image_id", "clase", "label", "time_ms", "split", "class_id", "filename", "relative_path", "original_path", "class_name", "sha256"]
    y = df["class_id"].values
    X_cols = [c for c in df.columns if c not in meta_cols]
    X = df[X_cols].values
    return X, y
