# Inventario de Celdas: Modelo_amigo_original.ipynb

Este documento contiene la inspección completa de todas las celdas del notebook original de referencia proporcionado por un compañero.

## Celda 0
- **Índice:** 0
- **Objetivo:** Modelado SVM optimizado con PCA y GridSearchCV.
- **Librerías utilizadas:** os, json, numpy, pandas, matplotlib.pyplot, pathlib, sklearn (train_test_split, GridSearchCV, StandardScaler, PCA, SVC, metrics).
- **Archivos de entrada:** Rutas locales del autor original (e.g. `C:\Users\Christian\...`).
- **Problemas técnicos / Dependencias:** Emplea variables globales con rutas absolutas locales del usuario original.
- **Estado:** Se ignora en esta integración ya que el requisito es extraer solo MobileNetV2.

## Celda 1
- **Índice:** 1
- **Objetivo:** Fase 5 - Pipeline de CNN unificado y optimizado (MobileNetV2). Esta es la arquitectura base que debe extraerse.
- **Librerías utilizadas:** os, json, numpy, pandas, matplotlib.pyplot, pathlib, sklearn (train_test_split, compute_class_weight, metrics), tensorflow, keras (Sequential, Input, Flatten, Dense, Dropout, Adam, ImageDataGenerator, MobileNetV2).
- **Archivos de entrada:** `data/processed/clahe/`
- **Archivos de salida:** Modelos entrenados, matrices de confusión, historias de entrenamiento (rutas locales del usuario).
- **Rutas absolutas:** Contiene rutas absolutas hacia la PC del autor.
- **Preprocesamiento:** Utiliza un `ImageDataGenerator` que aplica transformaciones y redimensionamiento. Detectado el uso de divisiones de test.
- **Problemas técnicos:** Rutas absolutas, uso inadecuado de test data para el proyecto unificado, reescalado manual en lugar de la función predeterminada del modelo.
- **Estado:** Seleccionada para extracción y refactorización.

## Celda 2
- **Índice:** 2
- **Objetivo:** Extracción con VGG-Face de procesados.
- **Librerías utilizadas:** os, sys, json, time, subprocess, pathlib, tf_keras, deepface, cv2, numpy, pandas.
- **Archivos de entrada:** Imágenes preprocesadas.
- **Problemas técnicos:** Instalación de dependencias por subprocess (`pip install tf-keras`, `deepface`), variable de entorno forzada `TF_USE_LEGACY_KERAS="1"`.
- **Estado:** Se ignora en esta integración.

## Celda 3
- **Índice:** 3
- **Objetivo:** Entrenamiento SVM optimizado para embeddings.
- **Librerías utilizadas:** sklearn.svm.SVC, sklearn.model_selection.
- **Archivos de entrada:** Embeddings generados previamente.
- **Estado:** Se ignora en esta integración.

## Celda 4
- **Índice:** 4
- **Objetivo:** Evaluación auto-contenida con procesamiento dinámico de tensores (Evaluación del modelo VGG-Face).
- **Librerías utilizadas:** sklearn.metrics, tensorflow.keras.preprocessing.image, tensorflow.
- **Estado:** Se ignora en esta integración.
