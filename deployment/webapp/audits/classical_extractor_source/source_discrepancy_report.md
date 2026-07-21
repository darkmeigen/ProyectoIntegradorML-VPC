# Reporte de Discrepancia del Código Histórico

**Fecha:** 2026-07-21
**Componente:** Preprocesamiento desde imagen original hacia Extractor Clásico.

## Contexto de la Discrepancia
1. Inicialmente se localizó `Vision.ipynb`, cuyas operaciones (*resize* con *padding reflexivo*, *CLAHE*, filtro bilateral y *Otsu*) parecían matemáticas compatibles con los nombres de artefactos procesados (`_clahe.png` y `_binary.png`).
2. El usuario, como experto de dominio, ha confirmado explícitamente que `Vision.ipynb` corresponde a una **versión anterior** del trabajo y no debe utilizarse como evidencia definitiva para el preprocesamiento final.
3. Se ha adjuntado un bloque literal de código que contiene las fórmulas exactas para extraer **Hu, HOG y LBP** a partir de imágenes previamente cargadas.

## Estado de la Resolución
1. El código de extracción de Hu, HOG y LBP proporcionado por el usuario se ha aceptado como la **fuente de verdad indiscutible** para esa fase matemática. La WebApp basará su inferencia en estas fórmulas exactas.
2. El preprocesamiento desde la imagen original hasta `_clahe.png` y `_binary.png` **continúa sin una fuente confirmada**. 
3. Por consiguiente, los modelos clásicos (HOG + RF, Spatial LBP + SVM) **no pueden habilitarse** para predicción hasta que se encuentre o se deduzca un pipeline de preprocesamiento que logre reproducir exactamente los vectores documentados en `features_hu.csv`, `features_hog.csv` y `features_lbp.csv`.

## Acciones Siguientes
- Realizar una búsqueda empírica de otros scripts o notebooks candidatos.
- Ejecutar una auditoría empírica sobre los pipelines candidatos comprobando la paridad numérica estricta contra los CSV.
- Mantener los botones de inferencia clásica deshabilitados en la interfaz gráfica indicando el motivo técnico.
