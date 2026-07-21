import os
import time
import argparse
import numpy as np
import pandas as pd
import tensorflow as tf
from pathlib import Path

from tensorflow.keras.applications import VGG16
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Flatten, Dropout
from tensorflow.keras.regularizers import l2
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau, Callback
from tensorflow.keras.applications.vgg16 import preprocess_input
from sklearn.metrics import f1_score, balanced_accuracy_score, recall_score

# Custom Generator that ensures EXACTLY 4 images per class per batch
class BalancedCropDataGenerator(tf.keras.utils.Sequence):
    def __init__(self, manifest_path, split='train', batch_size=16, augment=False, seed=42):
        self.manifest_path = Path(manifest_path)
        self.base_dir = self.manifest_path.parent
        df = pd.read_csv(manifest_path)
        
        # Filter by split and validity
        self.df = df[(df['split'] == split) & (df['detection_status'] == 'Válido')]
        self.classes = sorted(self.df['clase'].unique())
        self.class_indices = {cls: i for i, cls in enumerate(self.classes)}
        
        self.split = split
        self.batch_size = batch_size
        self.images_per_class = batch_size // len(self.classes)
        self.augment = augment
        self.rng = np.random.default_rng(seed)
        
        # Prepare lists of paths per class
        self.paths_by_class = {cls: self.df[self.df['clase'] == cls]['crop_path'].tolist() for cls in self.classes}
        
        if augment:
            self.datagen = tf.keras.preprocessing.image.ImageDataGenerator(
                horizontal_flip=True,
                rotation_range=10,
                width_shift_range=0.05,
                height_shift_range=0.05,
                zoom_range=0.10,
                brightness_range=[0.8, 1.2]
            )
        else:
            self.datagen = None
            
        # Debugging
        self.first_batch_logged = False

    def __len__(self):
        if self.split == 'train':
            return 49 # strict requirement
        else:
            return int(np.ceil(len(self.df) / float(self.batch_size)))

    def __getitem__(self, idx):
        batch_x = []
        batch_y = []
        
        if self.split == 'train':
            # Exactly 4 per class, sampled with replacement
            for cls in self.classes:
                sampled_paths = self.rng.choice(self.paths_by_class[cls], self.images_per_class, replace=True)
                for p in sampled_paths:
                    batch_x.append(str(self.base_dir / p))
                    batch_y.append(self.class_indices[cls])
                    
            # Shuffle within batch
            combined = list(zip(batch_x, batch_y))
            self.rng.shuffle(combined)
            batch_x, batch_y = zip(*combined)
        else:
            # Sequential for validation
            start = idx * self.batch_size
            end = min((idx + 1) * self.batch_size, len(self.df))
            for i in range(start, end):
                row = self.df.iloc[i]
                batch_x.append(str(self.base_dir / row['crop_path']))
                batch_y.append(self.class_indices[row['clase']])

        # Load and process images
        x_array = []
        raw_x_array = []
        for p in batch_x:
            # cv2 load -> RGB -> TF resize
            img = cv2.imread(p)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = tf.image.resize(img, (224, 224), method="bilinear", antialias=False).numpy()
            raw_x_array.append(img.copy())
            
            if self.augment:
                img = self.datagen.random_transform(img)
                
            x_array.append(img)
            
        x_array = np.array(x_array, dtype=np.float32)
        raw_x_array = np.array(raw_x_array, dtype=np.float32)
        
        preprocessed_x = preprocess_input(x_array)
        y_array = np.array(batch_y, dtype=np.int32)
        
        if not self.first_batch_logged and self.split == 'train':
            print(f"--- DEBUG BATCH ---")
            print(f"Shape X: {preprocessed_x.shape}, Dtype: {preprocessed_x.dtype}")
            print(f"Shape Y: {y_array.shape}, Dtype: {y_array.dtype}")
            print(f"Rango crudo antes de preprocess: min={np.min(raw_x_array):.2f}, max={np.max(raw_x_array):.2f}")
            print(f"Rango despues de preprocess: min={np.min(preprocessed_x):.2f}, max={np.max(preprocessed_x):.2f}")
            print(f"Distribución de clases en el batch: {np.bincount(y_array, minlength=4)}")
            if np.isnan(preprocessed_x).any() or np.isinf(preprocessed_x).any():
                print("¡ALERTA! NaN o Inf detectados en el batch.")
            self.first_batch_logged = True
            
        return preprocessed_x, y_array

class MetricsCallback(Callback):
    def __init__(self, val_gen):
        super().__init__()
        self.val_gen = val_gen

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        y_true = []
        y_pred = []
        
        for i in range(len(self.val_gen)):
            x, y = self.val_gen[i]
            preds = self.model.predict(x, verbose=0)
            y_true.extend(y)
            y_pred.extend(np.argmax(preds, axis=1))
            if i == 0:
                print(f"Suma de probabilidades de la primera predicción: {np.sum(preds[0]):.4f}")
                
        f1 = f1_score(y_true, y_pred, average='macro')
        bacc = balanced_accuracy_score(y_true, y_pred)
        recalls = recall_score(y_true, y_pred, average=None)
        
        logs['val_f1_macro'] = f1
        logs['val_bacc'] = bacc
        logs['val_min_recall'] = np.min(recalls)
        
        print(f" - val_f1_macro: {f1:.4f} - val_bacc: {bacc:.4f} - val_min_recall: {np.min(recalls):.4f}")

def build_model():
    base_model = VGG16(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    for layer in base_model.layers:
        layer.trainable = False
        
    x = base_model.output
    x = Flatten()(x)
    x = Dense(512, activation='relu', kernel_regularizer=l2(0.001))(x)
    x = Dropout(0.50)(x)
    x = Dense(256, activation='relu', kernel_regularizer=l2(0.001))(x)
    x = Dropout(0.40)(x)
    x = Dense(128, activation='relu', kernel_regularizer=l2(0.001))(x)
    x = Dropout(0.30)(x)
    predictions = Dense(4, activation='softmax')(x)
    
    model = Model(inputs=base_model.input, outputs=predictions)
    return model, base_model

import cv2 # required for data generator

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, required=True, choices=['debug', 'full'])
    args = parser.parse_args()
    
    base_dir = Path("C:/Users/juanf/OneDrive/Desktop/ProyectoIntegradorML-VCP")
    manifest_path = base_dir / "data/processed/sam_v2_face_crop/crop_manifest.csv"
    
    if args.mode == 'debug':
        print("INICIANDO PRUEBA TÉCNICA DE UNA ÉPOCA (SEED 42)")
        out_dir = base_dir / "results/cnn/experiments/sam_v2_face_crop/debug_seed_42"
        out_dir.mkdir(parents=True, exist_ok=True)
        seed = 42
        
        train_gen = BalancedCropDataGenerator(manifest_path, split='train', batch_size=16, augment=True, seed=seed)
        val_gen = BalancedCropDataGenerator(manifest_path, split='validation', batch_size=16, augment=False, seed=seed)
        
        tf.random.set_seed(seed)
        np.random.seed(seed)
        
        model, _ = build_model()
        
        optimizer = Adam(learning_rate=0.0001)
        model.compile(optimizer=optimizer, loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        
        metrics_cb = MetricsCallback(val_gen)
        checkpoint = ModelCheckpoint(
            filepath=str(out_dir / "best_model.keras"),
            monitor='val_f1_macro',
            mode='max',
            save_best_only=True,
            verbose=1
        )
        reduce_lr = ReduceLROnPlateau(monitor='val_f1_macro', factor=0.5, patience=3, min_lr=1e-6, mode='max', verbose=1)
        
        t0 = time.time()
        history = model.fit(
            train_gen,
            steps_per_epoch=49,
            epochs=1,
            validation_data=val_gen,
            callbacks=[metrics_cb, checkpoint, reduce_lr],
            verbose=1
        )
        t1 = time.time()
        
        print(f"Tiempo de la época: {t1 - t0:.2f} s")
        pd.DataFrame(history.history).to_csv(out_dir / "history.csv", index=False)
        print("Prueba técnica completada. Artefactos guardados en debug_seed_42")

    elif args.mode == 'full':
        seeds = [42, 52, 62]
        
        for seed in seeds:
            print(f"\n\n========================================")
            print(f"INICIANDO ENTRENAMIENTO SEED {seed}")
            print(f"========================================\n")
            
            out_dir = base_dir / f"results/cnn/experiments/sam_v2_face_crop/seed_{seed}"
            out_dir.mkdir(parents=True, exist_ok=True)
            
            train_gen = BalancedCropDataGenerator(manifest_path, split='train', batch_size=16, augment=True, seed=seed)
            val_gen = BalancedCropDataGenerator(manifest_path, split='validation', batch_size=16, augment=False, seed=seed)
            
            tf.random.set_seed(seed)
            np.random.seed(seed)
            
            model, base_model = build_model()
            
            # STAGE 1
            print(f"--- ETAPA 1 (Cabezal) - SEED {seed} ---")
            optimizer = Adam(learning_rate=0.0001) # Same as SAM v1
            model.compile(optimizer=optimizer, loss='sparse_categorical_crossentropy', metrics=['accuracy'])
            
            metrics_cb = MetricsCallback(val_gen)
            checkpoint_path_1 = str(out_dir / "stage_1_best.keras")
            checkpoint_1 = ModelCheckpoint(filepath=checkpoint_path_1, monitor='val_f1_macro', mode='max', save_best_only=True, verbose=1)
            reduce_lr_1 = ReduceLROnPlateau(monitor='val_f1_macro', factor=0.5, patience=3, min_lr=1e-6, mode='max', verbose=1)
            
            t0 = time.time()
            hist1 = model.fit(train_gen, steps_per_epoch=49, epochs=10, validation_data=val_gen, callbacks=[metrics_cb, checkpoint_1, reduce_lr_1], verbose=1)
            t1 = time.time()
            pd.DataFrame(hist1.history).to_csv(out_dir / "stage_1_history.csv", index=False)
            print(f"Tiempo Etapa 1: {t1 - t0:.2f} s")
            
            # STAGE 2
            print(f"--- ETAPA 2 (Fine-Tuning block 5) - SEED {seed} ---")
            model.load_weights(checkpoint_path_1)
            
            for layer in base_model.layers:
                if layer.name.startswith('block5_'):
                    layer.trainable = True
                else:
                    layer.trainable = False
                    
            optimizer_ft = Adam(learning_rate=0.00001) # Same as SAM v1 fine-tuning
            model.compile(optimizer=optimizer_ft, loss='sparse_categorical_crossentropy', metrics=['accuracy'])
            
            metrics_cb_ft = MetricsCallback(val_gen)
            checkpoint_path_2 = str(out_dir / "stage_2_best.keras")
            checkpoint_2 = ModelCheckpoint(filepath=checkpoint_path_2, monitor='val_f1_macro', mode='max', save_best_only=True, verbose=1)
            reduce_lr_2 = ReduceLROnPlateau(monitor='val_f1_macro', factor=0.5, patience=3, min_lr=1e-6, mode='max', verbose=1)
            
            t2 = time.time()
            hist2 = model.fit(train_gen, steps_per_epoch=49, epochs=10, validation_data=val_gen, callbacks=[metrics_cb_ft, checkpoint_2, reduce_lr_2], verbose=1)
            t3 = time.time()
            pd.DataFrame(hist2.history).to_csv(out_dir / "stage_2_history.csv", index=False)
            print(f"Tiempo Etapa 2: {t3 - t2:.2f} s")
            print(f"Tiempo Total Seed {seed}: {t3 - t0:.2f} s")

if __name__ == "__main__":
    main()
