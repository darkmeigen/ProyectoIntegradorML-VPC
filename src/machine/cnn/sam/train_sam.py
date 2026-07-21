import os
import sys
import time
import json
import argparse
import pandas as pd
import numpy as np
import tensorflow as tf
from pathlib import Path
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

base_dir = Path("C:/Users/juanf/OneDrive/Desktop/ProyectoIntegradorML-VCP")

def get_base_dir():
    return base_dir

def build_sam_model(l2_reg=1e-4):
    base_model = tf.keras.applications.VGG16(
        include_top=False, 
        weights='imagenet', 
        input_shape=(224, 224, 3)
    )
    
    x = base_model.output
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.BatchNormalization()(x)
    
    x = tf.keras.layers.Dense(256, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(l2_reg), name="dense_1_256")(x)
    x = tf.keras.layers.Dropout(0.50)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    
    x = tf.keras.layers.Dense(128, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(l2_reg), name="dense_2_128")(x)
    x = tf.keras.layers.Dropout(0.40)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    
    x = tf.keras.layers.Dense(64, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(l2_reg), name="dense_3_64")(x)
    x = tf.keras.layers.Dropout(0.30)(x)
    
    predictions = tf.keras.layers.Dense(4, activation='softmax', name="dense_4_out")(x)
    
    model = tf.keras.models.Model(inputs=base_model.input, outputs=predictions)
    return model, base_model

class F1MacroCallback(tf.keras.callbacks.Callback):
    def __init__(self, val_ds, val_steps):
        super().__init__()
        self.val_ds = val_ds
        self.val_steps = val_steps

    def on_epoch_end(self, epoch, logs=None):
        if logs is None:
            logs = {}
            
        y_true = []
        y_pred = []
        for x, y in self.val_ds.take(self.val_steps):
            y_true.extend(y.numpy())
            preds = self.model.predict(x, verbose=0)
            y_pred.extend(np.argmax(preds, axis=1))
            
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        
        f1_mac = f1_score(y_true, y_pred, average='macro', zero_division=0)
        bacc = balanced_accuracy_score(y_true, y_pred)
        recalls = recall_score(y_true, y_pred, average=None, zero_division=0)
        min_rec = np.min(recalls)
        
        logs['val_f1_macro'] = f1_mac
        logs['val_balanced_accuracy'] = bacc
        logs['val_minimum_recall'] = min_rec
        
        print(f" - val_f1_macro: {f1_mac:.4f} - val_minimum_recall: {min_rec:.4f} - val_balanced_accuracy: {bacc:.4f}")

def get_augmentation_layer():
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.028),
        tf.keras.layers.RandomZoom(height_factor=(-0.1, 0.1)),
        tf.keras.layers.RandomTranslation(height_factor=0.05, width_factor=0.05),
        tf.keras.layers.RandomContrast(0.1),
    ])

def create_exact_balanced_generator(df, batch_size, steps_per_epoch, augment, seed):
    rng = np.random.default_rng(seed)
    classes = sorted(df['class_id'].unique())
    imgs_per_class = batch_size // len(classes)
    
    class_paths = {}
    for c in classes:
        class_paths[c] = df[df['class_id'] == c]['relative_path'].values.tolist()
        
    aug_layer = get_augmentation_layer() if augment else None

    def generator():
        while True:
            for _ in range(steps_per_epoch):
                batch_x_paths = []
                batch_y = []
                for c in classes:
                    chosen = rng.choice(class_paths[c], size=imgs_per_class, replace=True)
                    for p in chosen:
                        batch_x_paths.append(str(base_dir / 'data' / 'raw' / p))
                        batch_y.append(c)
                
                # Convert to numpy and shuffle
                batch_x_paths = np.array(batch_x_paths)
                batch_y = np.array(batch_y)
                
                indices = np.arange(batch_size)
                rng.shuffle(indices)
                
                batch_x_paths = batch_x_paths[indices]
                batch_y = batch_y[indices]
                
                images = []
                for path in batch_x_paths:
                    img = tf.io.read_file(path)
                    img = tf.image.decode_jpeg(img, channels=3)
                    img = tf.image.resize(img, [224, 224])
                    
                    if augment:
                        img = aug_layer(tf.expand_dims(img, 0), training=True)[0]
                        
                    img = tf.keras.applications.vgg16.preprocess_input(img)
                    images.append(img)
                    
                yield tf.stack(images), tf.convert_to_tensor(batch_y, dtype=tf.int32)
            
    return generator

def create_val_dataset(df, batch_size):
    paths = [str(base_dir / 'data' / 'raw' / p) for p in df['relative_path'].values]
    labels = df['class_id'].values
    
    def parse_image(path, label):
        img = tf.io.read_file(path)
        img = tf.image.decode_jpeg(img, channels=3)
        img = tf.image.resize(img, [224, 224])
        img = tf.keras.applications.vgg16.preprocess_input(img)
        return img, label
        
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(parse_image, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds

def audit_data(train_df, val_df, out_path):
    train_ids = set(train_df['image_id'])
    val_ids = set(val_df['image_id'])
    
    intersection = train_ids.intersection(val_ids)
    
    audit = {
        "train_count": len(train_df),
        "val_count": len(val_df),
        "intersection_count": len(intersection),
        "train_classes": sorted(train_df['class_id'].unique().tolist()),
        "val_classes": sorted(val_df['class_id'].unique().tolist()),
        "train_distribution": train_df['class_id'].value_counts().to_dict(),
        "integrity_passed": len(intersection) == 0 and len(train_df) == 301 and len(val_df) == 64
    }
    with open(out_path, 'w') as f:
        json.dump(audit, f, indent=4)
    print(f"[AUDIT] Data integrity audit passed: {audit['integrity_passed']}")

def run_experiment(seed, is_test_mode):
    tf.keras.utils.set_random_seed(seed)
    print(f"==================================================")
    print(f"[INFO] STARTING EXPERIMENT WITH SEED {seed}")
    print(f"==================================================")
    
    exp_dir = base_dir / 'results' / 'cnn' / 'experiments' / 'sam' / f'seed_{seed}'
    model_dir = base_dir / 'models' / 'cnn' / 'experiments' / 'sam' / f'seed_{seed}'
    exp_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    
    split_csv = base_dir / 'data' / 'metadata' / 'split.csv'
    df = pd.read_csv(split_csv)
    train_df = df[df['split'] == 'train']
    val_df = df[df['split'] == 'validation']
    
    if seed == 42:
        audit_data(train_df, val_df, base_dir / 'results' / 'cnn' / 'experiments' / 'sam' / 'data_integrity_audit.json')
        
    batch_size = 16
    steps_per_epoch = 1 if is_test_mode else 49
    epochs_s1 = 1 if is_test_mode else 10
    epochs_s2 = 1 if is_test_mode else 10
    
    train_gen = create_exact_balanced_generator(train_df, batch_size, steps_per_epoch, augment=True, seed=seed)
    train_ds = tf.data.Dataset.from_generator(
        train_gen, 
        output_signature=(tf.TensorSpec(shape=(batch_size, 224, 224, 3), dtype=tf.float32),
                          tf.TensorSpec(shape=(batch_size,), dtype=tf.int32))
    ).prefetch(tf.data.AUTOTUNE)
    
    val_ds = create_val_dataset(val_df, batch_size)
    val_steps = len(val_df) // batch_size + (1 if len(val_df) % batch_size != 0 else 0)
    
    model, base_model = build_sam_model()
    
    if seed == 42:
        model.summary(print_fn=lambda x: open(base_dir / 'results' / 'cnn' / 'experiments' / 'sam' / 'model_architecture.txt', 'a').write(x + '\n'))
        
        conv_layers = sum(1 for l in base_model.layers if isinstance(l, tf.keras.layers.Conv2D))
        dense_hidden = sum(1 for l in model.layers if isinstance(l, tf.keras.layers.Dense) and l.name != "dense_4_out")
        
        with open(base_dir / 'results' / 'cnn' / 'experiments' / 'sam' / 'model_architecture.json', 'w') as f:
            json.dump({
                "total_params": model.count_params(),
                "conv_layers_vgg16": conv_layers,
                "dense_hidden_layers_head": dense_hidden,
                "total_hidden_layers_convention": conv_layers + dense_hidden,
                "note": "SAM posee 16 capas ocultas parametrizadas según la convención definida para el proyecto: 13 capas convolucionales de VGG16 y 3 capas densas ocultas del nuevo cabezal. La capa Softmax de salida no se incluye en este conteo."
            }, f, indent=4)
    
    # ------------------ STAGE 1 ------------------
    print("[INFO] ETAPA 1 - Cabezal")
    base_model.trainable = False
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
                  loss='sparse_categorical_crossentropy', metrics=['accuracy'])
                  
    trainable_s1 = sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])
    non_trainable_s1 = sum([tf.keras.backend.count_params(w) for w in model.non_trainable_weights])
    print(f"Parámetros Entrenables S1: {trainable_s1}")
    print(f"Parámetros Congelados S1: {non_trainable_s1}")
    
    stage1_ckpt = str(model_dir / 'best_stage1.keras')
    f1_callback = F1MacroCallback(val_ds, val_steps)
    ckpt_1 = tf.keras.callbacks.ModelCheckpoint(stage1_ckpt, monitor='val_f1_macro', mode='max', save_best_only=True, verbose=1)
    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=2, min_lr=1e-6, verbose=1)
    csv_1 = tf.keras.callbacks.CSVLogger(str(exp_dir / 'history_stage1.csv'))
    
    start_time = time.time()
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=epochs_s1, steps_per_epoch=steps_per_epoch,
                   callbacks=[f1_callback, ckpt_1, reduce_lr, csv_1])
    s1_time = time.time() - start_time
    
    # ------------------ STAGE 2 ------------------
    print("[INFO] ETAPA 2 - Fine-Tuning Block 5")
    model = tf.keras.models.load_model(stage1_ckpt)
    
    # Descongelar solo block5 y mantener congelado el resto (y BN)
    for layer in model.layers:
        if layer.name.startswith('block5'):
            layer.trainable = True
        elif isinstance(layer, tf.keras.layers.Conv2D) or isinstance(layer, tf.keras.layers.MaxPooling2D):
            # Congelar el resto del backbone
            layer.trainable = False
        elif isinstance(layer, tf.keras.layers.BatchNormalization):
            # Mantener BN congelado
            layer.trainable = False
            
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
                  loss='sparse_categorical_crossentropy', metrics=['accuracy'])
                  
    trainable_s2 = sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])
    non_trainable_s2 = sum([tf.keras.backend.count_params(w) for w in model.non_trainable_weights])
    print(f"Parámetros Entrenables S2: {trainable_s2}")
    print(f"Parámetros Congelados S2: {non_trainable_s2}")
    
    if seed == 42:
        # Save actual params counts
        arch = json.load(open(base_dir / 'results' / 'cnn' / 'experiments' / 'sam' / 'model_architecture.json'))
        arch["trainable_stage1"] = trainable_s1
        arch["non_trainable_stage1"] = non_trainable_s1
        arch["trainable_stage2"] = trainable_s2
        arch["non_trainable_stage2"] = non_trainable_s2
        with open(base_dir / 'results' / 'cnn' / 'experiments' / 'sam' / 'model_architecture.json', 'w') as f:
            json.dump(arch, f, indent=4)
            
    stage2_ckpt = str(model_dir / 'best_stage2.keras')
    ckpt_2 = tf.keras.callbacks.ModelCheckpoint(stage2_ckpt, monitor='val_f1_macro', mode='max', save_best_only=True, verbose=1)
    reduce_lr2 = tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=2, min_lr=1e-7, verbose=1)
    csv_2 = tf.keras.callbacks.CSVLogger(str(exp_dir / 'history_stage2.csv'))
    
    start_time = time.time()
    h2 = model.fit(train_ds, validation_data=val_ds, epochs=epochs_s1+epochs_s2, initial_epoch=epochs_s1, steps_per_epoch=steps_per_epoch,
                   callbacks=[f1_callback, ckpt_2, reduce_lr2, csv_2])
    s2_time = time.time() - start_time
    
    # ------------------ SELECTION ------------------
    # Compare Stage 1 vs Stage 2 using F1 macro, Balanced Acc, Recall min, Val Loss
    m1 = tf.keras.models.load_model(stage1_ckpt)
    m2 = tf.keras.models.load_model(stage2_ckpt)
    
    def evaluate(m):
        y_true, y_pred = [], []
        loss, acc = m.evaluate(val_ds, verbose=0)
        for x, y in val_ds:
            y_true.extend(y.numpy())
            preds = m.predict(x, verbose=0)
            y_pred.extend(np.argmax(preds, axis=1))
        f1_mac = f1_score(y_true, y_pred, average='macro', zero_division=0)
        bacc = balanced_accuracy_score(y_true, y_pred)
        recalls = recall_score(y_true, y_pred, average=None, zero_division=0)
        min_rec = np.min(recalls)
        rec_diff = np.max(recalls) - min_rec
        return f1_mac, bacc, min_rec, rec_diff, loss
        
    f1_1, bacc_1, min_rec_1, rec_diff_1, loss_1 = evaluate(m1)
    f1_2, bacc_2, min_rec_2, rec_diff_2, loss_2 = evaluate(m2)
    
    print("\n--- COMPARACIÓN ETAPA 1 vs ETAPA 2 ---")
    print(f"S1: F1={f1_1:.4f}, BAcc={bacc_1:.4f}, MinRec={min_rec_1:.4f}, DiffRec={rec_diff_1:.4f}, Loss={loss_1:.4f}")
    print(f"S2: F1={f1_2:.4f}, BAcc={bacc_2:.4f}, MinRec={min_rec_2:.4f}, DiffRec={rec_diff_2:.4f}, Loss={loss_2:.4f}")
    
    # Hierarchy: F1 > BAcc > MinRec > DiffRec (lower better) > Loss (lower better)
    winner = 1
    if f1_2 > f1_1: winner = 2
    elif f1_2 == f1_1:
        if bacc_2 > bacc_1: winner = 2
        elif bacc_2 == bacc_1:
            if min_rec_2 > min_rec_1: winner = 2
            elif min_rec_2 == min_rec_1:
                if rec_diff_2 < rec_diff_1: winner = 2
                elif rec_diff_2 == rec_diff_1:
                    if loss_2 < loss_1: winner = 2
                    
    print(f"GANADOR PARA SEED {seed}: ETAPA {winner}")
    
    metadata = {
        "seed": seed,
        "winner_stage": winner,
        "time_stage1_s": s1_time,
        "time_stage2_s": s2_time,
        "device": "GPU" if len(tf.config.list_physical_devices('GPU')) > 0 else "CPU",
        "metrics_s1": {"f1_macro": f1_1, "bacc": bacc_1, "min_rec": min_rec_1, "loss": loss_1},
        "metrics_s2": {"f1_macro": f1_2, "bacc": bacc_2, "min_rec": min_rec_2, "loss": loss_2},
    }
    with open(model_dir / 'metadata.json', 'w') as f:
        json.dump(metadata, f, indent=4)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-mode", action="store_true", help="Run a 1 epoch test on seed 42")
    args = parser.parse_args()
    
    if args.test_mode:
        run_experiment(42, is_test_mode=True)
    else:
        for seed in [42, 52, 62]:
            run_experiment(seed, is_test_mode=False)
