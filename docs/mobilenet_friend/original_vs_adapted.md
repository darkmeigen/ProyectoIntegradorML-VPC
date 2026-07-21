# MobileNetV2: Original vs Adaptado

Esta tabla enumera las diferencias específicas entre la implementación de MobileNetV2 encontrada en el notebook original del compañero y la versión adaptada integrada en el repositorio oficial.

| Elemento | Notebook Original | Versión Adaptada | Motivo del Cambio |
|----------|-------------------|------------------|-------------------|
| Tamaño de entrada | (128, 128, 3) | (128, 128, 3) | Conservado de la propuesta original. |
| Número de clases | 4 | 4 | Requisito del dominio. |
| Learning Rate | 1e-4 | 1e-4 | Conservado de la propuesta original. |
| Batch Size | 32 | 32 | Conservado de la propuesta original. |
| Cantidad de Épocas | 30 | 30 | Conservado de la propuesta original. |
| Optimizador | Adam | Adam | Conservado de la propuesta original. |
| Pérdida | sparse_categorical_crossentropy | sparse_categorical_crossentropy | Conservado de la propuesta original. |
| Capas congeladas | Todas excepto las últimas 30. | Todas excepto las últimas 30. Las BN permanecen congeladas. | Conservado; se verifica explícitamente el estado de las BatchNormalization. |
| Preprocesamiento | `rescale=1./255.` | `mobilenet_v2.preprocess_input` | El preprocesamiento se ajustó al esperado por MobileNetV2 con pesos ImageNet. |
| Split | `train_test_split` (80/20) dinámico. Test accedido. | Split oficial `split.csv` estático. Test bloqueado. | Asegurar consistencia, aislamiento y reproducibilidad oficial. |
| Aumentación | `ImageDataGenerator` (rotation, shift, zoom, horizontal_flip, shear) | (rotation, shift, zoom, horizontal_flip). Sin shear. | Estandarizar aumentación sin causar deformaciones faciales severas. |
| Estrategia de Balance | `class_weight="balanced"` calculado con todos los datos. | `class_weight="balanced"` calculado únicamente sobre el split de Train. | Evitar fuga de datos provenientes de Validation. |
| Rutas y Archivos | Rutas absolutas (`C:\Users\Christian\...`) | Rutas relativas calculadas dinámicamente desde `PROJECT_ROOT`. | Portabilidad entre sistemas Windows/Linux de cualquier usuario. |
| EarlyStopping | Ausente. | Callbacks para Checkpoints y ReduceLROnPlateau, sin EarlyStopping. | Entrenamiento forzado de 30 épocas para revisión de curvas. |
| Arquitectura (Top) | Flatten -> Dense(64, ReLU) -> Dropout(0.5) -> Dense(4, Softmax) | Flatten -> Dense(64, ReLU) -> Dropout(0.5) -> Dense(4, Softmax) | Conservado de la propuesta original. |
