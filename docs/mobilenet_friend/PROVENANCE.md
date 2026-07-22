# Documento de Procedencia (Provenance)

- **Archivos de referencia:** `Modelo_amigo_original.ipynb`
- **Origen:** Notebook desarrollado originalmente por un compañero (Christian).

## Adaptación al Proyecto Oficial
La arquitectura de la CNN basada en MobileNetV2 ha sido tomada como base del notebook original. Sin embargo, para cumplir con los estándares de reproducibilidad, limpieza de código y aislamiento de datos de nuestro repositorio, se ha adaptado la lógica. 

**Las modificaciones realizadas son las siguientes:**

1. **Rutas Relativas y Modulares:** Las rutas, división de datos, métricas, preprocesamiento, callbacks y estructura de artefactos fueron adaptados al proyecto actual. Se erradicaron las rutas absolutas.
2. **División de Datos (Split):** El notebook original utiliza `train_test_split` con una división 80/20 propia. La versión adaptada utiliza el **split oficial** del proyecto (`data/metadata/split.csv`).
3. **Métricas:** La versión adaptada implementa el estándar unificado de métricas del proyecto (F1 macro, Balanced Accuracy, matrices de confusión estandarizadas).
4. **Preprocesamiento:** Se modificó el escalado manual a `mobilenet_v2.preprocess_input` porque el backbone usa pesos de ImageNet.
5. **No Mezcla:** La versión adaptada no mezcla la ejecución de SVM, PCA, VGG-Face y MobileNetV2 en un solo archivo. Ha sido desacoplada.

**Atribución:**
Las ideas fundacionales de la arquitectura, hiperparámetros iniciales y el experimento con la arquitectura MobileNetV2 provienen del archivo mencionado. La versión adaptada aquí documentada **no debe presentarse como una copia exacta de los resultados originales**, ya que las condiciones experimentales han sido estandarizadas y los datos de Test están protegidos.
