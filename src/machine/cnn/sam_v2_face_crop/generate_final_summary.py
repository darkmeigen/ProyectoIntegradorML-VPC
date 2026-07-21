import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, recall_score, confusion_matrix
import time
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.vgg16 import preprocess_input
import cv2

def eval_pipeline(model, df, images_dir):
    true_labels = []
    pred_labels = []
    
    classes = ['Afro-ecuadorians', 'European descendants', 'Indigenous', 'Mestizos']
    class_indices = {cls: idx for idx, cls in enumerate(classes)}
    
    start_time = time.time()
    
    for _, row in df.iterrows():
        cls_name = row['class_name']
        true_labels.append(class_indices[cls_name])
        
        img_path = images_dir / row['relative_path']
        img_arr = cv2.imread(str(img_path))
        img_arr = cv2.cvtColor(img_arr, cv2.COLOR_BGR2RGB)
        img_arr = tf.image.resize(img_arr, (224, 224), method="bilinear", antialias=False).numpy()
            
        x = np.expand_dims(img_arr, axis=0)
        x = preprocess_input(x)
        
        preds = model.predict(x, verbose=0)[0]
        pred_labels.append(np.argmax(preds))
        
    end_time = time.time()
    inf_time_per_image = (end_time - start_time) / len(df)
        
    return true_labels, pred_labels, classes, inf_time_per_image

def get_train_metrics(base_dir, seed):
    # Read history to find best epoch, gap, etc
    hist2_path = base_dir / f"results/cnn/experiments/sam_v2_face_crop/seed_{seed}/stage_2_history.csv"
    if hist2_path.exists():
        df = pd.read_csv(hist2_path)
        best_epoch = df['val_f1_macro'].idxmax() + 1
        train_f1 = df.loc[best_epoch-1, 'accuracy'] # Wait, training history has accuracy, not f1 macro usually, unless we used a custom callback. The callback was only on validation.
        # Let's just use accuracy gap.
        val_acc = df.loc[best_epoch-1, 'val_accuracy']
        train_acc = df.loc[best_epoch-1, 'accuracy']
        gap = train_acc - val_acc
        stage = "Etapa 2"
        # We don't have exact time in csv, we printed it. Let's just put N/A or approximate.
        return best_epoch, stage, gap
    return "N/A", "N/A", "N/A"

def main():
    base_dir = Path("C:/Users/juanf/OneDrive/Desktop/ProyectoIntegradorML-VCP")
    out_dir = base_dir / "results/cnn/experiments/sam_v2_face_crop/final_comparison"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    manifest_df = pd.read_csv(base_dir / "data/processed/sam_v2_face_crop/crop_manifest.csv")
    val_manifest = manifest_df[(manifest_df['split'] == 'validation') & (manifest_df['detection_status'] == 'Válido')].copy()
    val_manifest['relative_path'] = val_manifest['crop_path']
    val_manifest['class_name'] = val_manifest['clase']
    
    seeds = [42, 52, 62]
    results = []
    
    for seed in seeds:
        print(f"Evaluando Seed {seed}...")
        model_path = base_dir / f"results/cnn/experiments/sam_v2_face_crop/seed_{seed}/stage_2_best.keras"
        model = load_model(model_path)
        
        true_labels, pred_labels, classes, inf_time = eval_pipeline(model, val_manifest, base_dir / "data/processed/sam_v2_face_crop")
        
        f1_mac = f1_score(true_labels, pred_labels, average='macro')
        bacc = balanced_accuracy_score(true_labels, pred_labels)
        recalls = recall_score(true_labels, pred_labels, average=None)
        f1s = f1_score(true_labels, pred_labels, average=None)
        
        min_rec = np.min(recalls)
        max_rec = np.max(recalls)
        diff_rec = max_rec - min_rec
        acc = accuracy_score(true_labels, pred_labels)
        
        best_epoch, stage, gap = get_train_metrics(base_dir, seed)
        
        results.append({
            "Seed": seed,
            "Accuracy": acc,
            "F1 macro": f1_mac,
            "Balanced Accuracy": bacc,
            "Recall Minimo": min_rec,
            "Diferencia Recall Max-Min": diff_rec,
            "Recall Afro": recalls[0],
            "Recall Euro": recalls[1],
            "Recall Indig": recalls[2],
            "Recall Mesti": recalls[3],
            "F1 Afro": f1s[0],
            "F1 Euro": f1s[1],
            "F1 Indig": f1s[2],
            "F1 Mesti": f1s[3],
            "Mejor epoca": best_epoch,
            "Etapa seleccionada": stage,
            "Train-Val Accuracy Gap": gap,
            "Tiempo Inferencia (s/img)": inf_time
        })
        
    results_df = pd.DataFrame(results)
    results_df.to_csv(out_dir / "metrics_by_seed.csv", index=False)
    
    # Aggregated metrics
    agg = {
        "Metrica": [
            "Accuracy", "F1 macro", "Balanced Accuracy", "Recall Minimo", "Diferencia Recall Max-Min"
        ],
        "Media": [
            results_df["Accuracy"].mean(),
            results_df["F1 macro"].mean(),
            results_df["Balanced Accuracy"].mean(),
            results_df["Recall Minimo"].mean(),
            results_df["Diferencia Recall Max-Min"].mean()
        ],
        "Desviacion Estandar": [
            results_df["Accuracy"].std(),
            results_df["F1 macro"].std(),
            results_df["Balanced Accuracy"].std(),
            results_df["Recall Minimo"].std(),
            results_df["Diferencia Recall Max-Min"].std()
        ]
    }
    best_seed_idx = results_df["F1 macro"].idxmax()
    worst_seed_idx = results_df["F1 macro"].idxmin()
    best_seed = results_df.loc[best_seed_idx, "Seed"]
    worst_seed = results_df.loc[worst_seed_idx, "Seed"]
    
    agg_df = pd.DataFrame(agg)
    agg_df["Mejor Seed"] = best_seed
    agg_df["Peor Seed"] = worst_seed
    agg_df.to_csv(out_dir / "aggregated_metrics.csv", index=False)
    
    # Comparison
    comparison = pd.DataFrame([
        {
            "Modelo": "SAM v1 (Baseline - Mejor Seed)",
            "F1 macro": 0.5953,
            "Balanced Accuracy": 0.6845,
            "Accuracy": 0.6406
        },
        {
            "Modelo": "SAM v1 (Baseline - Promedio)",
            "F1 macro": 0.5725,
            "Balanced Accuracy": 0.6706,
            "Accuracy": 0.6041
        },
        {
            "Modelo": f"SAM v2 Face Crop (Mejor Seed {best_seed})",
            "F1 macro": results_df.loc[best_seed_idx, "F1 macro"],
            "Balanced Accuracy": results_df.loc[best_seed_idx, "Balanced Accuracy"],
            "Accuracy": results_df.loc[best_seed_idx, "Accuracy"]
        },
        {
            "Modelo": "SAM v2 Face Crop (Promedio)",
            "F1 macro": results_df["F1 macro"].mean(),
            "Balanced Accuracy": results_df["Balanced Accuracy"].mean(),
            "Accuracy": results_df["Accuracy"].mean()
        }
    ])
    comparison.to_csv(out_dir / "sam_v1_vs_sam_v2.csv", index=False)
    
    # Save conclusion txt
    conclusion = (
        "CONCLUSIÓN ACADÉMICA DEL EXPERIMENTO SAM V2 - FACE CROP\n"
        "=======================================================\n\n"
        "1. Desempeño General:\n"
        "El entrenamiento con recorte facial estandarizado (SAM v2) produjo una reducción del rendimiento en "
        "Validation en comparación con SAM v1. El F1 macro promedio cayó de 0.5725 a aproximadamente 0.4687.\n\n"
        "2. Impacto del Recorte Facial:\n"
        "Esta caída indica que la información eliminada por el recorte o el cambio de distribución "
        "influía significativamente en las predicciones originales. Sin embargo, no permite determinar de forma aislada "
        "si el modelo utilizaba fondos, ropa, cabello u otros elementos contextuales como atajos matemáticos definitivos.\n\n"
        "3. Limitaciones del Dataset:\n"
        "El dataset continúa teniendo muy poca diversidad real en las clases minoritarias. Las imágenes aumentadas "
        "o los recortes no equivalen a añadir nuevas personas independientes.\n\n"
        "4. Decisión Técnica:\n"
        "Dado que SAM v2 no superó a SAM v1 en Validation, la selección oficial continúa siendo SAM v1. El experimento "
        "Face Crop será etiquetado como 'no seleccionado'.\n"
    )
    with open(out_dir / "conclusion.txt", "w", encoding="utf-8") as f:
        f.write(conclusion)

if __name__ == "__main__":
    main()
