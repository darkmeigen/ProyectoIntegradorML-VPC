import os
import argparse
import numpy as np
from sklearn.metrics import f1_score
from tensorflow.keras.callbacks import Callback, ModelCheckpoint, CSVLogger
from src.machine.cnn.mobilenetv2_friend.faithful.config import MODELS_FAITHFUL_DIR, RESULTS_FAITHFUL_DIR, EPOCHS, SEED
from src.machine.cnn.mobilenetv2_friend.faithful.data_loader import get_data_loaders
from src.machine.cnn.mobilenetv2_friend.faithful.model_builder import build_mobilenetv2_faithful

class F1MacroCallback(Callback):
    def __init__(self, val_gen, best_model_path):
        super().__init__()
        self.val_gen = val_gen
        self.best_model_path = best_model_path
        self.best_f1 = -1.0

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        y_pred_prob = self.model.predict(self.val_gen, verbose=0)
        y_pred = np.argmax(y_pred_prob, axis=1)
        y_true = self.val_gen.classes
        
        f1_mac = f1_score(y_true, y_pred, average='macro')
        logs['val_f1_macro'] = f1_mac
        
        print(f" - val_f1_macro: {f1_mac:.4f}")
        
        if f1_mac > self.best_f1:
            print(f"Epoch {epoch+1}: val_f1_macro improved from {self.best_f1:.4f} to {f1_mac:.4f}, saving model to {self.best_model_path}")
            self.best_f1 = f1_mac
            self.model.save(str(self.best_model_path))

def main(debug=False):
    if debug:
        print("--- MODO DEBUG: Ejecutando 1 época aislada en faithful_debug_seed_42 ---")
        run_models_dir = MODELS_FAITHFUL_DIR / "faithful_debug_seed_42"
        run_results_dir = RESULTS_FAITHFUL_DIR / "faithful_debug_seed_42"
        epochs = 1
    else:
        run_models_dir = MODELS_FAITHFUL_DIR / f"faithful_seed_{SEED}"
        run_results_dir = RESULTS_FAITHFUL_DIR / f"faithful_seed_{SEED}"
        epochs = EPOCHS
        
        lock_file = run_results_dir / "RUN_LOCK.json"
        if lock_file.exists() or run_models_dir.exists():
            print(f"ERROR: La carpeta de ejecución {run_models_dir} o {run_results_dir} ya existe.")
            print("El experimento protege ejecuciones previas. Deteniendo.")
            return

    run_models_dir.mkdir(parents=True, exist_ok=True)
    run_results_dir.mkdir(parents=True, exist_ok=True)

    train_gen, val_gen, class_weights = get_data_loaders()
    model = build_mobilenetv2_faithful()
    
    # Save architecture
    with open(run_results_dir / "model_architecture.txt", "w") as f:
        model.summary(print_fn=lambda x: f.write(x + '\n'))
        
    best_model_path = run_models_dir / "best_model.keras"
    history_path = run_results_dir / "history.csv"
    
    f1_callback = F1MacroCallback(val_gen, best_model_path)
    csv_logger = CSVLogger(str(history_path), append=False)
    
    if not debug:
        with open(run_results_dir / "RUN_LOCK.json", "w") as f:
            f.write('{"status": "running"}')
    
    print(f"Iniciando entrenamiento por {epochs} épocas...")
    
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs,
        class_weight=class_weights,
        callbacks=[f1_callback, csv_logger]
    )
    
    final_model_path = run_models_dir / "final_epoch_model.keras"
    model.save(str(final_model_path))
    
    print(f"Entrenamiento finalizado. Modelo final guardado en {final_model_path}")
    
    if not debug:
        with open(run_results_dir / "RUN_LOCK.json", "w") as f:
            f.write('{"status": "completed"}')

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    main(debug=args.debug)
