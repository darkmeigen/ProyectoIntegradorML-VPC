# CONTEXTO COMPLETO DEL PROYECTO (Machine Learning & Computer Vision)

## Objetivo del Proyecto
El proyecto busca clasificar imágenes faciales en cuatro fenotipos (Afro-ecuadorians, European descendants, Indigenous, Mestizos) procedentes de un dataset fuertemente desbalanceado. Se exploró la aproximación clásica (extracción de características manual + clasificadores tradicionales) y Deep Learning (CNN convolucional basada en MobileNetV2).

## Estructura Actual del Repositorio
El repositorio se estructuró de manera modular en `src/machine/` y `src/vision/`.
- `classical/`: Entrenó 12 modelos exploratorios combinando descriptores y clasificadores.
- `classical_optimization/`: Ejecutó búsqueda exhaustiva de hiperparámetros (RandomizedSearchCV) sobre los modelos promisorios.
- `cnn/`: Contiene todo el código de entrenamiento, evaluación y balanceo de datos en Deep Learning usando TensorFlow/Keras.
- `docs/`: Bitácoras y logs técnicos.
- `models/` y `results/`: Almacenamiento organizado de artefactos `.joblib`, `.keras`, métricas (JSON, CSV) y matrices de confusión.

## Dataset y Distribución
El dataset consta de imágenes a color agrupadas en 4 clases, con un split garantizado y congelado (`data/metadata/split.csv`):
- **Train (301 imágenes)**: Afro (35), Euro (35), Indigenous (35), Mestizos (196).
- **Validation (64 imágenes)**: Afro (8), Euro (8), Indigenous (8), Mestizos (40).
- **Test (65 imágenes)**: Afro (7), Euro (8), Indigenous (8), Mestizos (42).

## Características y Descriptores
Se utilizaron los siguientes descriptores de Visión por Computador para la aproximación clásica:
- **Hu Moments (7 características)**
- **Spatial LBP (160 características)**
- **HOG (8100 características)**
*Nota Crítica: Los scripts de extracción de HOG y LBP y sus hiperparámetros no se encuentran en este repositorio, ya que los archivos CSV pre-calculados (`features_hog.csv`, `features_lbp.csv`) fueron inyectados directamente.*

## Clasificadores y Resultados Históricos
Se evaluaron 12 combinaciones Baseline. Se seleccionaron SVM y Random Forest para optimización profunda.

### Modelos Finalistas (Clásicos)
**1. LBP + SVM:** 
- *Hiperparámetros congelados:* `sampler=RandomOverSampler(random_state=42), norm=Normalizer(), C=0.01, kernel='linear', tol=0.0001`
- *Rendimiento (Validation):* F1 Macro = 0.39, Accuracy = 0.52
- *Rendimiento (Test):* F1 Macro = 0.46, Accuracy = 0.57 (Recall 0.0 en clase Afro-ecuadoriana).
- *Archivo:* `models/classical/optimized/finalists/svm_finalist.joblib`

**2. HOG + Random Forest:**
- *Hiperparámetros congelados:* `selector__k=512, sampler=PassthroughSampler(), n_estimators=200, class_weight='balanced', max_features=0.25, min_samples_split=2`
- *Rendimiento (Validation):* F1 Macro = 0.43, Accuracy = 0.62
- *Rendimiento (Test):* F1 Macro = 0.46, Accuracy = 0.61
- *Archivo:* `models/classical/optimized/finalists/random_forest_finalist.joblib`

### Deep Learning (CNN Ganadora)
**CNN Balanced Batches (MobileNetV2 Fine-Tuned):**
Utilizó una estrategia de "Balanced Batches" a nivel de Data Pipeline nativo en TF (evitando oversampling masivo en disco). 
- *Rendimiento (Test):* F1 Macro = 0.558, Accuracy = 0.692. Mejor modelo absoluto.

## Estado Actual
- **Fase:** Experimentación y evaluación cerradas bajo el tag Git `v1.0-resultados-finales`. 
- **Conclusión General:** La CNN rinde mejor pero es más lenta; RF y SVM son extremadamente rápidos (~0.01s) pero rinden moderadamente menos o fallan en clases minoritarias severas.
- Ningún modelo se reentrenó sobre Test. El set de Test fue revelado únicamente en el paso final.

## Nueva Propuesta Experimental (Balanceamiento de Datos Clásicos)
El proyecto ha abierto una nueva rama `experiment/dataset-balancing`. El objetivo de esta nueva etapa es explorar **exclusivamente** cómo afecta el balanceamiento físico del dataset a los dos clasificadores clásicos ganadores. 
- **Escenario 0:** Baseline (rendimiento original sin tocar).
- **Escenario A (Undersampling):** Reducir "Mestizos" a 35 muestras, igualando a las clases minoritarias (140 muestras de Train total). Se correrá con 3 semillas (42, 52, 62).
- **Escenario B (Oversampling Sintético):** Ampliar las 3 clases minoritarias hasta llegar a 196 imágenes cada una usando Image Augmentation sin llegar a usar imágenes generativas profundas. 
- **Regla Crítica:** Para el Escenario B, las imágenes aumentadas deberán extraer nuevamente sus características (HOG y LBP). Dado que no existen los scripts de extracción, el experimento de extracción de características se encuentra actualmente **bloqueado**.
