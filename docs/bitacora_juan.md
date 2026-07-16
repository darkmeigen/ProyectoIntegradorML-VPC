# Bitácora de Proyecto: Evaluación del rendimiento de algoritmos de clasificación y agrupamiento de imágenes
**Autor:** Juan (Registro Automatizado)

## Fase 1: Estructura, Configuración y Análisis del Dataset
**Fecha de Inicio:** 2026-07-14
**Estado:** Finalizada la implementación de código

### Archivos creados / modificados
- `src/vision/` y `src/machine/` (Migración segura desde carpetas antiguas, que estaban vacías)
- `data/` (Estructura de directorios base: `raw`, `processed`, `features`, `metadata/original`, `raw_archives`)
- `config/config.yaml` (Archivo de configuración centralizado, incluye 4x4 spatial grid para LBP y otras correcciones)
- `src/shared/paths.py` y `src/shared/config_loader.py` (Lógica para resolución de rutas dinámicas y carga de YAML)
- `src/vision/dataset_analysis.py` (Script que escanea y descubre archivos de imagen, genera `image_id` determinista, detecta problemas/duplicados y crea el catálogo)
- `README.md` y `requirements.txt` (Documentación base y dependencias requeridas)
- `docs/bitacora_juan.md` (Esta bitácora acumulativa)

### Decisiones y Parámetros
- **Estructura**: Se implementó una estructura modular separando `src`, `data`, `config` y `results` para facilitar la reproducibilidad.
- **image_id**: Es completamente determinista (basado en índice alfabético de la clase y de la imagen). 
- **Duplicados**: Se usa SHA-256 de forma independiente para generar un reporte `duplicate_images.csv`.
- **Validación de imágenes**: Se lee cada imagen y se comprueba si `cv2.imread()` devuelve `None`. Si es así, se marca como inválida y no afecta el conteo de las sanas, pero se documenta en el catálogo y en `corrupted_images.csv`.
- **Hardware y OS**: El script incluye en `dataset_analysis.py` la extracción automática mediante `psutil` de OS, procesador, cores y RAM, reportándose en `results/vision/dataset_analysis/system_info.json`.

### Comandos implementados
- El usuario debe asegurar tener Python instalado. Para ejecutar esta fase, correr:
  ```bash
  pip install -r requirements.txt
  python src/vision/dataset_analysis.py
  ```

### Pendientes (Siguientes Fases)
- **Fase 2**: Implementar preprocesamiento. El padding solo se aplicará cuando haga falta analizando las dimensiones primero. Las imágenes fallidas no se rellenarán con ceros.
- **Fases 3, 4 y 5**: Desarrollar Momentos de Hu, HOG y LBP con las instrucciones específicas (Hu con validación de polaridad y máscara; HOG guardado en CSV y NPZ; LBP con cuadrícula de 4x4).

### Correcciones aplicadas (Fase 1)
- **Migración de Metadata**: El directorio `Metadata` fue identificado erróneamente como clase. Se movió de forma segura a `data/metadata/original/`.
- **Búsqueda recursiva y minúsculas**: Se modificó `dataset_analysis.py` para usar `rglob("*")` garantizando que las imágenes en subcarpetas se detecten, y se forzó `suffix.lower()` para comparar de forma segura con `.jpg, .png`, etc.
- **Conteo exacto**: `total_files_scanned` ahora lleva el registro de cualquier archivo hallado en las clases, y el script arroja un `ValueError` claro si el conteo de imágenes válidas es 0.
- **Sobrescritura**: Tras los arreglos, se ejecutó de nuevo el pipeline sobrescribiendo los artefactos del análisis de forma segura y controlada con las clases reales.
