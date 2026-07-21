from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau, CSVLogger

def get_callbacks(models_dir, results_dir):
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    
    checkpoint_path = models_dir / "best_model.keras"
    history_path = results_dir / "history.csv"
    
    checkpoint = ModelCheckpoint(
        filepath=str(checkpoint_path),
        monitor="val_accuracy",
        save_best_only=True,
        mode="max",
        verbose=1
    )
    
    reduce_lr = ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.2,
        patience=5,
        min_lr=1e-6,
        verbose=1
    )
    
    csv_logger = CSVLogger(str(history_path), append=False)
    
    return [checkpoint, reduce_lr, csv_logger]
