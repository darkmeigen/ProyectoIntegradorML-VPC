import os
import sys
import argparse
import time
import json
import traceback
import joblib
from pathlib import Path
import pandas as pd
import numpy as np

sys.path.append(os.path.abspath("src/machine/classical_optimization"))
from data_loader import load_data, get_X_y
from svm_factory import get_svm_pipeline, get_svm_param_space
from random_forest_factory import get_rf_pipeline, get_rf_param_space
from metrics import evaluate_model, plot_confusion_matrix, save_predictions
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, RepeatedStratifiedKFold
from sklearn.model_selection import cross_validate

def print_banner(desc, clf, is_quick, n_train, n_val, n_features, n_iter, cv_folds, class_counts):
    print("\n============================================================", flush=True)
    if is_quick:
        print(f"QUICK TEST: {desc.upper()} + {clf.upper()}", flush=True)
    else:
        print(f"OPTIMIZACION: {desc.upper()} + {clf.upper()}", flush=True)
    print(f"Train: {n_train} | Validation: {n_val}", flush=True)
    print("Distribucion Train:")
    for k, v in class_counts.items():
        print(f"- Clase {k}: {v}", flush=True)
    print(f"Caracteristicas originales: {n_features}", flush=True)
    print(f"Candidatos: {n_iter}", flush=True)
    print(f"Folds: {cv_folds}", flush=True)
    print(f"Ajustes esperados: {n_iter * cv_folds}", flush=True)
    print(f"Hora de inicio: {time.strftime('%H:%M:%S')}", flush=True)
    print("============================================================", flush=True)

def update_run_state(run_state_file, data):
    state = {}
    if run_state_file.exists():
        with open(run_state_file, "r") as f:
            state = json.load(f)
            
    key = f"{data['descriptor']}_{data['classifier']}"
    if key not in state: state[key] = {}
    state[key].update(data)
    
    with open(run_state_file, "w") as f:
        json.dump(state, f, indent=4)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--descriptor", required=True, choices=["hu", "hog", "lbp"])
    parser.add_argument("--classifier", required=True, choices=["svm", "random_forest"])
    parser.add_argument("--n-iter", type=int, default=20)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--quick-test", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    
    base_dir = Path.cwd()
    run_state_file = base_dir / "results" / "classical" / "optimized" / "run_state.json"
    
    # Resume logic
    if args.resume and not args.force and not args.quick_test:
        if run_state_file.exists():
            with open(run_state_file, "r") as f: state = json.load(f)
            key = f"{args.descriptor}_{args.classifier}"
            if key in state and state[key].get("status") == "completed":
                print(f"[RESUME] Omitiendo {args.descriptor} + {args.classifier} porque ya esta completado.", flush=True)
                return
                
    if args.quick_test:
        model_dir = base_dir / "models" / "classical" / "optimized" / "debug"
        res_dir = base_dir / "results" / "classical" / "optimized" / "debug"
    else:
        model_dir = base_dir / "models" / "classical" / "optimized" / args.classifier / args.descriptor
        res_dir = base_dir / "results" / "classical" / "optimized"
        
    model_dir.mkdir(parents=True, exist_ok=True)
    for d in ["cross_validation", "validation", "predictions", "confusion_matrices", "stability"]:
        (res_dir / d).mkdir(parents=True, exist_ok=True)
    
    train_df, val_df, _ = load_data(args.descriptor)
    X_train, y_train = get_X_y(train_df)
    X_val, y_val = get_X_y(val_df)
    
    if set(y_train) != {0,1,2,3}:
        raise RuntimeError("Falta una clase en Train")
        
    class_counts = dict(zip(*np.unique(y_train, return_counts=True)))
    print_banner(args.descriptor, args.classifier, args.quick_test, len(X_train), len(X_val), X_train.shape[1], args.n_iter, args.cv_folds, class_counts)
    
    if args.classifier == "svm":
        pipeline = get_svm_pipeline(args.descriptor)
        param_space = get_svm_param_space(args.descriptor, args.quick_test)
    else:
        pipeline = get_rf_pipeline(args.descriptor)
        param_space = get_rf_param_space(args.descriptor)
        
    cv = StratifiedKFold(n_splits=args.cv_folds, shuffle=True, random_state=42)
    
    search = RandomizedSearchCV(
        pipeline,
        param_distributions=param_space,
        n_iter=args.n_iter,
        cv=cv,
        scoring=["f1_macro", "balanced_accuracy", "accuracy"],
        refit="f1_macro",
        return_train_score=True,
        verbose=3,
        error_score="raise",
        n_jobs=-1,
        random_state=42
    )
    
    start_time = time.time()
    
    state_data = {
        "descriptor": args.descriptor,
        "classifier": args.classifier,
        "status": "running",
        "start_time": time.strftime("%Y-%m-%d %H:%M:%S")
    }
    if not args.quick_test: update_run_state(run_state_file, state_data)
    
    try:
        search.fit(X_train, y_train)
        search_time = time.time() - start_time
        
        # Stability check on best pipeline
        rep_cv = RepeatedStratifiedKFold(n_splits=args.cv_folds, n_repeats=3, random_state=42)
        stability_res = cross_validate(search.best_estimator_, X_train, y_train, cv=rep_cv, scoring=["f1_macro", "balanced_accuracy", "accuracy"], n_jobs=-1)
        
        model_path = model_dir / "best_pipeline.joblib"
        joblib.dump(search.best_estimator_, model_path)
        model_size_mb = os.path.getsize(model_path) / (1024*1024)
        
        metrics_dict, cm, y_pred = evaluate_model(search.best_estimator_, X_val, y_val)
        
        if not args.quick_test:
            prefix = f"{args.descriptor}_{args.classifier}"
            
            # Save artifacts
            pd.DataFrame(search.cv_results_).to_csv(res_dir / "cross_validation" / f"{prefix}_cv_results.csv", index=False)
            with open(res_dir / "validation" / f"{prefix}_metrics.json", "w") as f:
                json.dump(metrics_dict, f, indent=4)
                
            save_predictions(y_pred, val_df, res_dir / "predictions" / f"{prefix}_validation_predictions.csv")
            plot_confusion_matrix(cm, [0,1,2,3], res_dir / "confusion_matrices" / f"{prefix}_validation.png")
            plot_confusion_matrix(cm, [0,1,2,3], res_dir / "confusion_matrices" / f"{prefix}_validation_normalized.png", normalize=True)
            
            # Save stability results
            stability_df = pd.DataFrame(stability_res)
            stability_df.to_csv(res_dir / "stability" / f"{prefix}_stability.csv", index=False)
            
            metadata = {
                "descriptor": args.descriptor,
                "classifier": args.classifier,
                "best_cv_score": search.best_score_,
                "best_params": search.best_params_,
                "search_time": search_time,
                "model_size_mb": model_size_mb,
                "stability": {
                    "f1_macro_mean": stability_df["test_f1_macro"].mean(),
                    "f1_macro_std": stability_df["test_f1_macro"].std(),
                    "f1_macro_min": stability_df["test_f1_macro"].min(),
                    "f1_macro_max": stability_df["test_f1_macro"].max(),
                    "balanced_accuracy_mean": stability_df["test_balanced_accuracy"].mean(),
                    "accuracy_mean": stability_df["test_accuracy"].mean()
                }
            }
            with open(model_dir / "metadata.json", "w") as f:
                json.dump(metadata, f, indent=4)
                
            state_data.update({
                "status": "completed",
                "end_time": time.strftime("%Y-%m-%d %H:%M:%S"),
                "duration": search_time,
                "model_path": str(model_path),
                "best_cv_score": search.best_score_,
                "validation_f1_macro": metrics_dict["f1_macro"]
            })
            update_run_state(run_state_file, state_data)
            
        print("\n============================================================", flush=True)
        print(f"FINALIZADO: {args.descriptor.upper()} + {args.classifier.upper()}", flush=True)
        print(f"Mejor F1 macro CV: {search.best_score_:.4f}", flush=True)
        print(f"F1 macro Validation: {metrics_dict['f1_macro']:.4f}", flush=True)
        print(f"Balanced Accuracy Validation: {metrics_dict['balanced_accuracy']:.4f}", flush=True)
        print(f"Tiempo total: {search_time:.2f}s", flush=True)
        print(f"Modelo guardado: {model_path}", flush=True)
        print("============================================================", flush=True)

    except Exception as e:
        print(f"\n[ERROR] Fallo en la optimizacion de {args.descriptor} + {args.classifier}", flush=True)
        traceback.print_exc()
        if not args.quick_test:
            state_data.update({
                "status": "failed",
                "end_time": time.strftime("%Y-%m-%d %H:%M:%S"),
                "error": str(e)
            })
            update_run_state(run_state_file, state_data)

if __name__ == "__main__":
    main()
