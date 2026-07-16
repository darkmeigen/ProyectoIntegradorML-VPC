# Evaluación del rendimiento de algoritmos de clasificación y agrupamiento de imágenes

Este repositorio contiene la implementación del proyecto integrador, centrado inicialmente en la extracción y análisis de características visuales (Módulo de Visión por Computador).

## Estructura de Directorios

- `data/raw_archives/`: Coloque aquí los archivos `.rar` originales. Estos no serán modificados por el código.
- `data/raw/`: Imágenes extraídas, organizadas en 4 carpetas por clase (`afro_ecuatoriano`, `descendiente_europeo`, `indigena`, `mestizo`).
- `config/config.yaml`: Parámetros centralizados del pipeline.
- `docs/bitacora_juan.md`: Bitácora acumulativa de decisiones, procesos y resultados.
- `src/vision/`: Scripts para el pipeline de Visión por Computador.
- `src/machine/`: Scripts para los modelos de Machine Learning (Fases futuras).
- `results/`: Resultados analíticos, gráficas, CSVs comparativos y métricas.

## Instalación

1. Clona el repositorio.
2. Crea un entorno virtual e instala las dependencias:
   ```bash
   pip install -r requirements.txt
   ```

## Fase 1: Análisis del Dataset

Para ejecutar el análisis exploratorio y generar el catálogo base (asegúrese de haber extraído las imágenes en `data/raw/`):

```bash
python src/vision/dataset_analysis.py
```
Los reportes estadísticos y el catálogo se generarán en `data/metadata/` y `results/vision/dataset_analysis/`.