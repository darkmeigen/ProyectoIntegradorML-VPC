# Resumen de los 10 Modelos Locales (Clásicos)

## Introducción y Métricas
Este archivo resume el estado provisional del entrenamiento de 10 de los 12 modelos planificados de Machine Learning clásico (faltando aún HOG + Random Forest y HOG + MLP, los cuales se ejecutarán en Google Colab).
Al tratar con un dataset fuertemente desbalanceado (gran mayoría de "Mestizos" y pocas muestras de "Europeos", "Afroecuatorianos" e "Indígenas"), es crucial entender las métricas:
- **Accuracy (Exactitud):** Mide el porcentaje total de aciertos sin importar la clase. Puede ser engañoso si el modelo solo adivina "Mestizos" en todas las fotos.
- **Balanced Accuracy (Exactitud Balanceada):** Promedia los recalls (sensibilidad) de cada clase por separado y luego los junta. Otorga el mismo peso estadístico a "Europeos" (7 fotos) que a "Mestizos" (42 fotos), dándonos una visión real de si la red está aprendiendo a generalizar o solo memorizando la clase dominante.
- **F1 Macro:** Es la métrica reina elegida para este proyecto. Promedia el F1 Score (equilibrio entre precisión y recall) de cada clase sin importar su tamaño. Si el modelo no puede reconocer Indígenas, el F1 de Indígenas será 0 y arrastrará todo el F1 Macro hacia abajo. 

## Modelos Provisionales Destacados
* **Mejor modelo global (por F1 Macro y Balanced Accuracy):** LBP + MLP
  * F1 Macro: 0.4125
  * Balanced Accuracy: 0.4524
* **Modelo más equilibrado (menor diferencia entre recalls y mayor recall mínimo):** HU + Decision Tree
  * Aunque su F1 Macro es bajo (0.2327), fue capaz de adivinar al menos algo de las 4 clases (mínimo de recall de 14.2%). La gran mayoría de modelos tiene recall 0% para Indígenas y Europeos.
* **Modelo más rápido de entrenar:** HU + Decision Tree
* **Modelo más lento de entrenar:** LBP + Random Forest

## Rendimiento por Clasificador (Provisional)
- **Random Forest:** LBP ha demostrado un F1 de 0.3402 frente al HU (0.2271). A la espera de HOG.
- **SVM:** LBP (0.3605) supera cómodamente a HOG (0.3195) y HU (0.1652).
- **Decision Tree:** LBP (0.2822) venció ligeramente a HOG (0.2552) y HU (0.2327).
- **MLP:** LBP (0.4125) vence a HU (0.3144). A la espera de HOG.

## Conclusión Provisional
El descriptor **LBP (Local Binary Patterns)** ha dominado en todos los frentes sobre HU y sobrepasó a HOG en las combinaciones locales (SVM y Decision Tree).
Sin embargo, **la inmensa mayoría de modelos falló críticamente en predecir Indígenas o Europeos** (F1 = 0), un síntoma directo de la falta de datos o incapacidad de estas features clásicas para encontrar un hiperplano de separación adecuado sin red profunda. El único modelo que adivinó correctamente los 8 Afroecuatorianos de validación fue `lbp_mlp` (Recall 1.0) pero erró totalmente en Europeos.

*NOTA: Selección definitiva sujeta a la llegada de los modelos de Colab.*
