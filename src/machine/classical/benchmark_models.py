import time
import psutil
import json
import joblib
import pandas as pd
from pathlib import Path
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
import os
import sys

# Append parent dir for imports when run via train_12_models
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data_loader import load_data, get_X_y
from model_factory import get_pipeline
from parameter_spaces import get_parameter_space
from metrics import evaluate_model, plot_confusion_matrix

def run_quick_test(n_jobs=1):
    print("="*60, flush=True)
    print("INICIANDO QUICK-TEST OBLIGATORIO", flush=True)
    
    desc, clf_name = "hu", "decision_tree"
    train_df, val_df, _ = load_data(desc)
    X_train, y_train = get_X_y(train_df)
    X_val, y_val = get_X_y(val_df)
    
    pipeline = get_pipeline(clf_name, n_jobs=n_jobs)
    param_space = get_parameter_space(clf_name)
    
    cv = StratifiedKFold(n_splits=2, shuffle=True, random_state=42)
    
    pre_dispatch = "1" if n_jobs == 1 else "2"
    
    search = RandomizedSearchCV(
        pipeline, param_distributions=param_space,
        n_iter=2, cv=cv, scoring="f1_macro",
        refit=True, verbose=3, random_state=42,
        return_train_score=True, error_score="raise",
        n_jobs=n_jobs, pre_dispatch=pre_dispatch
    )
    
    start_time = time.time()
    search.fit(X_train, y_train)
    total_time = time.time() - start_time
    
    base_dir = Path.cwd()
    model_dir = base_dir / "models" / "classical" / "debug" / "quick_test"
    results_dir = base_dir / "results" / "classical" / "debug" / "quick_test"
    
    model_path = model_dir / "quick_model.joblib"
    joblib.dump(search.best_estimator_, model_path)
    model_size = os.path.getsize(model_path)
    
    # Cargar y predecir
    loaded_model = joblib.load(model_path)
    metrics_dict, cm, _ = evaluate_model(loaded_model, X_val, y_val)
    
    print("--- RESULTADOS QUICK-TEST ---", flush=True)
    print(f"F1 macro: {metrics_dict['f1_macro']:.4f}", flush=True)
    print(f"Balanced Acc: {metrics_dict['balanced_accuracy']:.4f}", flush=True)
    print(f"Forma matriz confusión: {cm.shape}", flush=True)
    print(f"Predicciones únicas (limitadas a 0-3): {set(y_val) | set(loaded_model.predict(X_val))}", flush=True)
    print(f"Tiempo: {total_time:.2f}s", flush=True)
    print(f"Tamaño .joblib: {model_size/1024:.2f} KB", flush=True)
    print("Test NO consultado.", flush=True)
    print("="*60, flush=True)
    
    with open(results_dir / "quick_metrics.json", "w") as f:
        json.dump(metrics_dict, f, indent=4)
    plot_confusion_matrix(cm, ["Afro", "Euro", "Ind", "Mest"], results_dir / "quick_cm.png")

def run_benchmark(n_jobs=1):
    print("="*60, flush=True)
    print("INICIANDO BENCHMARK (12 COMBINACIONES)", flush=True)
    
    descriptors = ["hu", "hog", "lbp"]
    classifiers = ["random_forest", "svm", "decision_tree", "mlp"]
    
    base_dir = Path.cwd()
    results_dir = base_dir / "results" / "classical" / "debug" / "benchmark"
    
    times = []
    
    idx = 1
    for desc in descriptors:
        train_df, _, _ = load_data(desc)
        X_train, y_train = get_X_y(train_df)
        
        for clf_name in classifiers:
            print("="*60, flush=True)
            print(f"BENCHMARK {idx}/12", flush=True)
            print(f"Descriptor: {desc.upper()}", flush=True)
            print(f"Clasificador: {clf_name.upper()}", flush=True)
            print(f"Características: {X_train.shape[1]}", flush=True)
            print(f"Candidatos: 2", flush=True)
            print(f"Folds: 2", flush=True)
            print(f"Ajustes: 4", flush=True)
            print("="*60, flush=True)
            
            pipeline = get_pipeline(clf_name, n_jobs=n_jobs)
            param_space = get_parameter_space(clf_name)
            
            cv = StratifiedKFold(n_splits=2, shuffle=True, random_state=42)
            pre_dispatch = "1" if n_jobs == 1 else "2"
            
            search = RandomizedSearchCV(
                pipeline, param_distributions=param_space,
                n_iter=2, cv=cv, scoring="f1_macro",
                refit=True, verbose=3, random_state=42,
                return_train_score=False, error_score="raise",
                n_jobs=n_jobs, pre_dispatch=pre_dispatch
            )
            
            mem_before = psutil.Process().memory_info().rss
            t0 = time.time()
            search.fit(X_train, y_train)
            t1 = time.time()
            mem_after = psutil.Process().memory_info().rss
            
            duration = t1 - t0
            ram_mb = max(0, mem_after - mem_before) / (1024*1024)
            
            # Estimación a 20 candidatos x 5 folds = 100 fits
            # Si 4 ajustes tomaron 'duration', entonces 100 tomarán aprox duration * (100 / 4) = duration * 25
            estimated_optimistic = duration * 15
            estimated_central = duration * 25
            estimated_conservative = duration * 40
            
            if clf_name in ["mlp", "svm"]:
                print(f"[NOTA] {clf_name.upper()} puede variar considerablemente según hiperparámetros.", flush=True)
            
            times.append({
                "descriptor": desc,
                "classifier": clf_name,
                "benchmark_time": duration,
                "ram_mb_approx": ram_mb,
                "est_optimistic": estimated_optimistic,
                "est_central": estimated_central,
                "est_conservative": estimated_conservative
            })
            idx += 1
            
    print("="*60, flush=True)
    print("ESTIMACIÓN DEL ENTRENAMIENTO COMPLETO", flush=True)
    print("="*60, flush=True)
    
    total_opt, total_cen, total_con = 0, 0, 0
    max_cen, min_cen = -1, float('inf')
    slowest, fastest = "", ""
    max_ram = 0
    
    for t in times:
        n = f"{t['descriptor'].upper()} + {t['classifier'].upper()}"
        print(f"{n}: Centro ~{t['est_central']:.1f}s | Rango [{t['est_optimistic']:.1f}s - {t['est_conservative']:.1f}s]", flush=True)
        total_opt += t['est_optimistic']
        total_cen += t['est_central']
        total_con += t['est_conservative']
        max_ram = max(max_ram, t['ram_mb_approx'])
        
        if t['est_central'] > max_cen:
            max_cen = t['est_central']
            slowest = n
        if t['est_central'] < min_cen:
            min_cen = t['est_central']
            fastest = n
            
    print("="*60, flush=True)
    print(f"Tiempo total estimado: Centro ~{total_cen/60:.1f} min | Rango [{total_opt/60:.1f} - {total_con/60:.1f} min]", flush=True)
    print(f"Modelo probablemente más lento: {slowest}", flush=True)
    print(f"Modelo probablemente más rápido: {fastest}", flush=True)
    print(f"RAM máxima adicional aproximada: {max_ram:.1f} MB", flush=True)
    print("="*60, flush=True)
    print("La duración reportada es una estimación; MLP y SVM en HOG variarán drásticamente.", flush=True)
    
    df = pd.DataFrame(times)
    df.to_csv(results_dir / "benchmark_results.csv", index=False)
