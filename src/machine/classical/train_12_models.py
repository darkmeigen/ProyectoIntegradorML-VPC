import argparse
import sys
import os

# Asegurar que se puede importar desde el directorio actual
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from benchmark_models import run_quick_test, run_benchmark

def parse_args():
    parser = argparse.ArgumentParser(description="Orquestador de Modelos Clásicos")
    parser.add_argument("--resume", action="store_true", help="Reanudar entrenamiento desde run_state.json")
    parser.add_argument("--quick-test", action="store_true", help="Ejecutar quick test")
    parser.add_argument("--benchmark", action="store_true", help="Ejecutar benchmark de tiempos")
    parser.add_argument("--descriptor", type=str, choices=["hu", "hog", "lbp"], help="Filtra por descriptor")
    parser.add_argument("--classifier", type=str, choices=["random_forest", "svm", "decision_tree", "mlp"], help="Filtra por clasificador")
    parser.add_argument("--n-iter", type=int, default=20, help="Iteraciones de búsqueda")
    parser.add_argument("--cv-folds", type=int, default=5, help="Folds CV")
    parser.add_argument("--n-jobs", type=int, default=1, help="Núcleos a usar (-1 para todos)")
    parser.add_argument("--force", action="store_true", help="Sobrescribir modelos terminados")
    return parser.parse_args()

def main():
    args = parse_args()

    if args.quick_test:
        run_quick_test(n_jobs=args.n_jobs)
        sys.exit(0)
        
    if args.benchmark:
        run_benchmark(n_jobs=args.n_jobs)
        sys.exit(0)
        
    # Entrenamiento real
    from progress_logger import RunState, print_start_experiment, print_end_experiment
    from data_loader import load_data, get_X_y
    from model_factory import get_pipeline
    from parameter_spaces import get_parameter_space
    from metrics import evaluate_model
    from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
    import joblib
    import time
    from pathlib import Path
    import json
    
    if not args.descriptor or not args.classifier:
        print("[ERROR] Debes proveer --descriptor y --classifier para entrenar.", flush=True)
        sys.exit(1)
        
    base_dir = Path.cwd()
    state_file = base_dir / "results" / "classical" / "run_state_local.json"
    state_file.parent.mkdir(parents=True, exist_ok=True)
    run_state = RunState(str(state_file))
    
    if args.resume:
        run_info = run_state.get_run(args.descriptor, args.classifier)
        if run_info and run_info.get("status") == "COMPLETED" and not args.force:
            print(f"[INFO] El modelo {args.descriptor} + {args.classifier} ya está completado. Saltando.", flush=True)
            sys.exit(0)
            
    train_df, val_df, _ = load_data(args.descriptor)
    X_train, y_train = get_X_y(train_df)
    X_val, y_val = get_X_y(val_df)
    
    # Pre-dispatch logic unificado:
    if args.n_jobs == 4:
        pre_dispatch = 2
    elif args.n_jobs == 1:
        pre_dispatch = 1
    else:
        pre_dispatch = 2
        
    pipeline = get_pipeline(args.classifier, n_jobs=args.n_jobs)
    param_space = get_parameter_space(args.classifier)
    cv = StratifiedKFold(n_splits=args.cv_folds, shuffle=True, random_state=42)
    
    total_fits = args.n_iter * args.cv_folds
    
    print_start_experiment(1, 1, args.descriptor, args.classifier, len(X_train), len(X_val), X_train.shape[1], args.n_iter, args.cv_folds, total_fits, args.n_jobs)
    
    search = RandomizedSearchCV(
        pipeline, param_distributions=param_space,
        n_iter=args.n_iter, cv=cv, scoring="f1_macro",
        refit=True, verbose=3, random_state=42,
        return_train_score=False, error_score="raise",
        n_jobs=args.n_jobs, pre_dispatch=pre_dispatch
    )
    
    start_time = time.time()
    search.fit(X_train, y_train)
    total_time = time.time() - start_time
    
    from metrics import evaluate_model, plot_confusion_matrix, save_predictions
    import pandas as pd
    
    metrics_dict, cm, y_pred = evaluate_model(search.best_estimator_, X_val, y_val)
    
    model_dir = base_dir / "models" / "classical" / args.descriptor / args.classifier
    model_dir.mkdir(parents=True, exist_ok=True)
    
    model_path = model_dir / "best_pipeline.joblib"
    joblib.dump(search.best_estimator_, model_path)
    model_size = os.path.getsize(model_path)
    
    res_dir = base_dir / "results" / "classical" / "validation" / f"{args.descriptor}_{args.classifier}"
    res_dir.mkdir(parents=True, exist_ok=True)
    
    with open(res_dir / "validation_metrics.json", "w") as f:
        json.dump(metrics_dict, f, indent=4)
        
    pd.DataFrame(search.cv_results_).to_csv(res_dir / "cv_results.csv", index=False)
    
    class_metrics_df = pd.DataFrame.from_dict(metrics_dict["class_metrics"], orient="index")
    class_metrics_df.to_csv(res_dir / "validation_class_metrics.csv", index=False)
    
    save_predictions(y_pred, val_df, res_dir / "validation_predictions.csv")
    
    pd.DataFrame(cm).to_csv(res_dir / "confusion_matrix.csv", index=False)
    plot_confusion_matrix(cm, ["Afro", "Euro", "Ind", "Mest"], res_dir / "confusion_matrix.png")
    
    best_params = {k: str(v) for k, v in search.best_params_.items()}
    with open(res_dir / "metadata.json", "w") as f:
        json.dump({"best_params": best_params, "search_time": total_time, "best_cv_score": search.best_score_}, f, indent=4)
        
    run_state.update_run(args.descriptor, args.classifier, "COMPLETED", f1_val=metrics_dict["f1_macro"])
    
    print_end_experiment(
        args.descriptor, args.classifier, search.best_score_, search.cv_results_['std_test_score'][search.best_index_],
        metrics_dict["f1_macro"], metrics_dict["balanced_accuracy"],
        total_time, total_time, model_path, model_size, 1, 1
    )

if __name__ == "__main__":
    main()
