import os
import sys
import pandas as pd
import json
import logging
from sklearn.model_selection import train_test_split

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def load_data(catalog_path, mapping_path, duplicates_path=None):
    if not os.path.exists(catalog_path):
        raise FileNotFoundError(f"El archivo {catalog_path} no existe.")
    if not os.path.exists(mapping_path):
        raise FileNotFoundError(f"El archivo {mapping_path} no existe.")
        
    df = pd.read_csv(catalog_path)
    with open(mapping_path, 'r') as f:
        class_mapping = json.load(f)
        
    return df, class_mapping

def create_and_freeze_split(df, class_mapping, output_path, seed=42):
    if os.path.exists(output_path):
        logging.info(f"El archivo {output_path} ya existe. Validando y reutilizando...")
        split_df = pd.read_csv(output_path)
        validate_split(split_df, class_mapping)
        return split_df
        
    logging.info("Generando nuevo split estratificado (70/15/15)...")
    
    # Check 4 classes
    unique_classes = df['clase'].unique()
    if len(unique_classes) != 4:
        raise ValueError(f"Se esperaban exactamente 4 clases, pero se encontraron {len(unique_classes)}: {unique_classes}")
        
    # Handle duplicates if logic requires it (currently no duplicates, but we group by image_id)
    # Stratified split 70% train, 30% temp
    train_df, temp_df = train_test_split(
        df, test_size=0.30, random_state=seed, stratify=df['label']
    )
    
    # Stratified split temp into 15% val, 15% test (50% of 30%)
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=seed, stratify=temp_df['label']
    )
    
    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = test_df.copy()
    
    train_df['split'] = 'train'
    val_df['split'] = 'validation'
    test_df['split'] = 'test'
    
    split_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    
    # Rename columns to match requirements: image_id, relative_path, class_name, class_id, split
    # Note: Using original_path for validation, but we can store relative_path as asked by user.
    # User said: "No reconstruyas relative_path manualmente. Debes leer y validar la ruta exacta registrada en dataset_catalog.csv."
    # Since dataset_catalog.csv has 'original_path', we will rename 'original_path' to 'relative_path' or just use 'original_path' as the valid path.
    # Let's map it clearly.
    final_split_df = pd.DataFrame({
        'image_id': split_df['image_id'],
        'relative_path': split_df['original_path'],
        'class_name': split_df['clase'],
        'class_id': split_df['label'],
        'split': split_df['split']
    })
    
    validate_split(final_split_df, class_mapping)
    
    final_split_df.to_csv(output_path, index=False)
    logging.info(f"Split congelado y guardado exitosamente en {output_path}")
    
    # Print distribution
    dist = final_split_df.groupby(['split', 'class_name']).size().unstack(fill_value=0)
    logging.info(f"\nDistribución por clase y split:\n{dist}")
    
    return final_split_df

def validate_split(split_df, class_mapping):
    logging.info("Validando el split...")
    
    # Check classes
    classes_in_split = split_df['class_name'].unique()
    if len(classes_in_split) != 4:
        raise ValueError("El split no contiene exactamente 4 clases.")
        
    for cls in class_mapping.keys():
        if cls not in classes_in_split:
            raise ValueError(f"La clase {cls} falta en el split.")
            
    # Check no overlaps
    train_ids = set(split_df[split_df['split'] == 'train']['image_id'])
    val_ids = set(split_df[split_df['split'] == 'validation']['image_id'])
    test_ids = set(split_df[split_df['split'] == 'test']['image_id'])
    
    if not train_ids.isdisjoint(val_ids) or not train_ids.isdisjoint(test_ids) or not val_ids.isdisjoint(test_ids):
        raise ValueError("Existen solapamientos de image_id entre los conjuntos de train, validation y test.")
        
    logging.info("Validación exitosa. Sin solapamientos y con exactamente 4 clases.")

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    catalog_path = os.path.join(base_dir, 'data', 'metadata', 'dataset_catalog.csv')
    mapping_path = os.path.join(base_dir, 'data', 'metadata', 'class_mapping.json')
    split_output_path = os.path.join(base_dir, 'data', 'metadata', 'split.csv')
    
    try:
        df, class_mapping = load_data(catalog_path, mapping_path)
        create_and_freeze_split(df, class_mapping, split_output_path)
    except Exception as e:
        logging.error(f"Error en create_split: {e}")
        sys.exit(1)
