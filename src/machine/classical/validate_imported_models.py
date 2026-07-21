import argparse
import sys
import os
import joblib
import json
from pathlib import Path
from data_loader import load_data, get_X_y
from metrics import evaluate_model

def main():
    parser = argparse.ArgumentParser(description="Validar un modelo traído desde Google Colab en el entorno local.")
    parser.add_argument("--descriptor", required=True, choices=["hu", "hog", "lbp"], help="Descriptor")
    parser.add_argument("--classifier", required=True, choices=["random_forest", "svm", "decision_tree", "mlp"], help="Clasificador")
    args = parser.parse_args()
    
    base_dir = Path.cwd()
    model_path = base_dir / "models" / "classical" / args.descriptor / args.classifier / "best_pipeline.joblib"
    colab_metrics_path = base_dir / "results" / "classical" / "validation" / f"{args.descriptor}_{args.classifier}" / "validation_metrics.json"
    
    if not model_path.exists():
        print(f"[ERROR] Modelo no encontrado en {model_path}")
        sys.exit(1)
        
    print(f"--- VALIDANDO {args.descriptor.upper()} + {args.classifier.upper()} ---")
    
    # Cargar el modelo
    try:
        model = joblib.load(model_path)
        print("[OK] Modelo .joblib cargado correctamente.")
    except Exception as e:
        print(f"[ERROR CRÍTICO] Fallo al cargar el modelo: {e}")
        sys.exit(1)
        
    # Cargar validación (sin test)
    _, val_df, _ = load_data(args.descriptor)
    X_val, y_val = get_X_y(val_df)
    
    # Predecir
    metrics_local, cm, y_pred = evaluate_model(model, X_val, y_val)
    
    # Verificar límites
    if not set(y_pred).issubset({0, 1, 2, 3}):
        print(f"[ERROR] Las predicciones contienen valores fuera del rango 0-3: {set(y_pred)}")
        sys.exit(1)
    else:
        print("[OK] Predicciones restringidas al rango [0, 3].")
        
    # Comparar con Colab
    if colab_metrics_path.exists():
        with open(colab_metrics_path, "r") as f:
            colab_metrics = json.load(f)
            
        f1_colab = colab_metrics["f1_macro"]
        f1_local = metrics_local["f1_macro"]
        
        diff = abs(f1_colab - f1_local)
        print(f"F1 Colab: {f1_colab:.5f} | F1 Local: {f1_local:.5f} | Diferencia: {diff:.5f}")
        
        if diff > 1e-4:
            print("[ADVERTENCIA] Diferencia detectada entre la ejecución en Colab y local.")
        else:
            print("[OK] Las métricas de inferencia coinciden exactamente (tolerancia 1e-4).")
    else:
        print("[ADVERTENCIA] No se encontró el archivo validation_metrics.json de Colab para comparar.")
        
    print("--- VALIDACIÓN COMPLETADA ---")

if __name__ == "__main__":
    main()
