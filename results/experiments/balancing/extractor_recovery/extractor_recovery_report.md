# Forensic Recovery Report

## Objetivo
Reproducir exactamente las características de `features_hog.csv` y `features_lbp.csv` que fueron encontradas en el sistema, pero cuyo código de extracción había sido borrado.

## Metodología
Buscando en los logs y objetos borrados de Git (commit `5f7488d3`), recuperamos el archivo `Vision.ipynb`. Replicamos el pipeline de preprocesamiento (CLAHE -> Bilateral Filter -> imwrite -> imread) y los extractores.

## Resultados
Se analizaron 20 imágenes aleatorias:
- **HOG Recuperado**: Sí (20/20 coincidencias perfectas, MAE < 1e-4)
- **LBP Recuperado**: Sí (20/20 coincidencias perfectas, MAE < 1e-4)

## Conclusión
Podemos proceder con el Escenario B de Oversampling físico porque los extractores están 100% recuperados y podemos generar las características de las imágenes aumentadas.
