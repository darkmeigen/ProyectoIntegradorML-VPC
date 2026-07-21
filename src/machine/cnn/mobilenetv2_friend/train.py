import os
import argparse
from src.machine.cnn.mobilenetv2_friend.config import MODELS_DIR, RESULTS_DIR, EPOCHS, SEED
from src.machine.cnn.mobilenetv2_friend.data_loader import get_data_loaders
from src.machine.cnn.mobilenetv2_friend.model_builder import build_mobilenetv2_friend
from src.machine.cnn.mobilenetv2_friend.callbacks import get_callbacks

def main(debug=False):
    # Determine paths
    if debug:
        print("--- MODO DEBUG: Ejecutando 1 época aislada en debug_seed_42 ---")
        run_models_dir = MODELS_DIR / "debug_seed_42"
        run_results_dir = RESULTS_DIR / "debug_seed_42"
        epochs = 1
    else:
        run_models_dir = MODELS_DIR / f"seed_{SEED}"
        run_results_dir = RESULTS_DIR / f"seed_{SEED}"
        epochs = EPOCHS
        
        # Check if already exists to avoid overwriting
        lock_file = run_results_dir / "RUN_LOCK.json"
        if lock_file.exists() or run_models_dir.exists():
            print(f"ERROR: La carpeta de ejecución {run_models_dir} o {run_results_dir} ya existe.")
            print("El experimento protege ejecuciones previas. Deteniendo.")
            return

    # Data Loaders
    train_gen, val_gen, class_weights = get_data_loaders()
    
    # Model
    model = build_mobilenetv2_friend()
    
    # Callbacks
    callbacks = get_callbacks(run_models_dir, run_results_dir)
    
    # Create lock file if official run
    if not debug:
        run_results_dir.mkdir(parents=True, exist_ok=True)
        with open(run_results_dir / "RUN_LOCK.json", "w") as f:
            f.write('{"status": "running"}')
    
    print(f"Iniciando entrenamiento por {epochs} épocas...")
    
    # Train
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs,
        class_weight=class_weights,
        callbacks=callbacks
    )
    
    # Save final model
    final_model_path = run_models_dir / "final_epoch_model.keras"
    model.save(str(final_model_path))
    
    print(f"Entrenamiento finalizado. Modelo final guardado en {final_model_path}")
    
    if not debug:
        with open(run_results_dir / "RUN_LOCK.json", "w") as f:
            f.write('{"status": "completed"}')

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--debug", action="store_true", help="Run in debug mode (1 epoch, separate dir)")
    args = parser.parse_args()
    main(debug=args.debug)
