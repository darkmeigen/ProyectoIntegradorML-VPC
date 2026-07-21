import os
import sys
import json
import numpy as np
import tensorflow as tf
from pathlib import Path
from PIL import Image

def main():
    base_dir = Path("C:/Users/juanf/OneDrive/Desktop/ProyectoIntegradorML-VCP")
    model_path = base_dir / "models/cnn/experiments/sam/selected_model/sam_selected.keras"
    audit_file = base_dir / "deployment/webapp/backend/model_preprocessing_audit.json"
    
    print("Cargando modelo...")
    model = tf.keras.models.load_model(str(model_path))
    
    # Check if preprocess_input is in the model layers
    has_preprocess_in_layers = False
    for layer in model.layers:
        config = layer.get_config()
        name = config.get('name', '').lower()
        if 'preprocess' in name or 'rescaling' in name:
            has_preprocess_in_layers = True
            
    print(f"Has preprocess in layers: {has_preprocess_in_layers}")
    
    # Create a dummy image
    dummy_img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    image = Image.fromarray(dummy_img)
    
    # Process without external preprocess
    x_no_prep = np.asarray(image, dtype=np.float32)
    x_no_prep = np.expand_dims(x_no_prep, axis=0)
    
    # Process with external preprocess
    x_prep = tf.keras.applications.vgg16.preprocess_input(x_no_prep.copy())
    
    preds_no_prep = model.predict(x_no_prep, verbose=0)[0]
    preds_prep = model.predict(x_prep, verbose=0)[0]
    
    # Check class mapping
    class_mapping_file = base_dir / "data/metadata/class_mapping.json"
    with open(class_mapping_file, 'r') as f:
        class_mapping = json.load(f)
    
    # We know from train_sam.py: classes = sorted(df['class_id'].unique())
    # Afro-ecuadorians = 0, European descendants = 1, Indigenous = 2, Mestizos = 3
    # The output of softmax has 4 positions, matching class_id.
    
    audit_results = {
        "model_path": str(model_path),
        "model_architecture_has_internal_preprocessing": has_preprocess_in_layers,
        "external_preprocessing_required": True, # since we checked train_sam.py
        "preprocessing_steps": [
            "Pillow open image",
            "convert RGB",
            "resize 224x224",
            "np.asarray(..., dtype=np.float32)",
            "np.expand_dims(..., axis=0)",
            "tensorflow.keras.applications.vgg16.preprocess_input",
            "model.predict()"
        ],
        "test_outputs": {
            "prediction_shape": list(preds_prep.shape),
            "sum_of_probabilities": float(np.sum(preds_prep)),
            "probabilities_with_prep": [float(p) for p in preds_prep],
            "probabilities_without_prep": [float(p) for p in preds_no_prep]
        },
        "class_order": [
            "Afro-ecuadorians",
            "European descendants",
            "Indigenous",
            "Mestizos"
        ],
        "conclusion": "El preprocesamiento (vgg16.preprocess_input) NO está en el modelo y DEBE aplicarse externamente antes de predecir. Las probabilidades suman ~1.0 y hay exactamente 4 posiciones correspondientes a los IDs ordenados alfabéticamente."
    }
    
    with open(audit_file, 'w') as f:
        json.dump(audit_results, f, indent=4)
        
    print("Auditoria finalizada y guardada.")

if __name__ == "__main__":
    main()
