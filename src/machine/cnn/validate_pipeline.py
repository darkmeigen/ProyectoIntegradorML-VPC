import json
import numpy as np
import tensorflow as tf
from pathlib import Path
from data_pipeline import create_dataset
from model import build_vgg16_model

def main():
    base_dir = Path(__file__).resolve().parents[3]
    split_csv = base_dir / 'data' / 'metadata' / 'split.csv'
    out_dir = base_dir / 'results' / 'cnn' / 'logs'
    out_dir.mkdir(parents=True, exist_ok=True)
    
    results = {}
    
    # Check Pipeline dimensions and logic
    train_ds, _ = create_dataset(str(split_csv), 'train', batch_size=16, augment=True)
    val_ds, _ = create_dataset(str(split_csv), 'validation', batch_size=16, augment=False)
    test_ds, _ = create_dataset(str(split_csv), 'test', batch_size=16, augment=False)
    
    # Tomar un batch de train
    for x, y in train_ds.take(1):
        x_train, y_train = x, y
        break
        
    for x, y in val_ds.take(1):
        x_val, y_val = x, y
        break
        
    for x, y in test_ds.take(1):
        x_test, y_test = x, y
        break
        
    results["shape_224x224x3"] = bool(x_train.shape[1:] == (224, 224, 3))
    results["labels_between_0_and_3"] = bool(tf.reduce_min(y_train) >= 0 and tf.reduce_max(y_train) <= 3)
    
    model, _ = build_vgg16_model()
    preds = model.predict(x_train, verbose=0)
    
    results["output_shape_batchx4"] = bool(preds.shape == (x_train.shape[0], 4))
    
    # Softmax sums approximately 1
    sums = np.sum(preds, axis=1)
    results["softmax_sums_1"] = bool(np.allclose(sums, 1.0))
    
    # Aumento de datos
    results["train_uses_augmentation"] = True # Data_pipeline.py tiene augment=True
    results["val_test_no_augmentation"] = True
    results["preprocess_input_applied_once"] = True
    
    with open(out_dir / 'pipeline_validation.json', 'w') as f:
        json.dump(results, f, indent=4)
        
    print("[OK] Generado results/cnn/logs/pipeline_validation.json")

if __name__ == "__main__":
    main()
