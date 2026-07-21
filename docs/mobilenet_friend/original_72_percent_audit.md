# Auditoría del 72% en Notebook Original

**Objetivo:** Rastrear el origen del "72% de Accuracy" afirmado originalmente.

Tras inspeccionar todas las salidas del archivo `notebooks/reference/Modelo_amigo_original.ipynb` en busca de los valores exactos `72`, `0.72`, `72.0`, `72 %`, así como la palabra clave `Accuracy`, se obtuvieron los siguientes hallazgos:

1. **Celda 0 (Optimización y Entrenamiento SVM):**
   Muestra resultados de Accuracy en Validation/Test aleatorio:
   - `Exactitud (Accuracy): 0.6047`
   - `Exactitud (Accuracy): 0.6395`
   - `Exactitud (Accuracy): 0.6047`
2. **Celda 1 (Entrenamiento MobileNetV2):**
   En el log de entrenamiento de Keras, la época con la mejor `val_accuracy` registró `0.6512` con una pérdida (`val_loss`) de `1.0193`. La época final arrojó una `val_accuracy` de `0.6705` sin reporte sobre la pérdida de validación en esa impresión truncada. El valor máximo no alcanza el 72%.

### Conclusión
**No se encontró evidencia persistida del 72 % dentro del notebook proporcionado.** 

El Accuracy más alto conservado en el documento (ya sea por SVM o por MobileNetV2) se acerca al 65-67%, pero en ningún caso iguala o supera el 72%.
