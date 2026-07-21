import os
import time
import json
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from skimage.feature import hog, local_binary_pattern


DIR_PROYECTO = Path(r"C:\Users\Christian\Proyecto_Prediccion")
DIR_METADATOS = DIR_PROYECTO / "data" / "metadata"
DIR_PROCESADOS = DIR_PROYECTO / "data" / "processed"
DIR_CARACTERISTICAS = DIR_PROYECTO / "data" / "features"
DIR_RESULTADOS = DIR_PROYECTO / "results" / "vision"

# Parámetros fijos de descriptores (Keras/Scikit-Image)
CONF_HOG = {"orientations": 9, "pixels_per_cell": (8, 8), "cells_per_block": (2, 2)}
CONF_LBP = {"radius": 1, "neighbors": 8, "grid_size": (4, 4)}


# FUNCIONES MODULARES DE EXTRACCIÓN
def extraer_caracteristicas_hu(imagen_binaria):
    momentos = cv2.moments(imagen_binaria)
    momentos_hu = cv2.HuMoments(momentos).flatten()
    hu_log = [
        -1.0 * np.sign(val) * np.log10(np.abs(val)) if val != 0 else 0.0
        for val in momentos_hu
    ]
    return np.array(hu_log, dtype=np.float32)

def extraer_caracteristicas_hog(imagen_clahe):
    caracteristicas = hog(
        imagen_clahe,
        orientations=CONF_HOG["orientations"],
        pixels_per_cell=CONF_HOG["pixels_per_cell"],
        cells_per_block=CONF_HOG["cells_per_block"],
        visualize=False
    )
    return caracteristicas.astype(np.float32)

def extraer_caracteristicas_lbp_espacial(imagen_clahe):
    cuadricula_alto, cuadricula_ancho = CONF_LBP["grid_size"]
    radio = CONF_LBP["radius"]
    vecinos = CONF_LBP["neighbors"]
    
    lbp_completo = local_binary_pattern(imagen_clahe, vecinos, radio, method="uniform")
    imagen_alto, imagen_ancho = imagen_clahe.shape
    celda_alto, celda_ancho = imagen_alto // cuadricula_alto, imagen_ancho // cuadricula_ancho
    
    histogramas_espaciales = []
    for r in range(cuadricula_alto):
        for c in range(cuadricula_ancho):
            celda = lbp_completo[r*celda_alto : (r+1)*celda_alto, c*celda_ancho : (c+1)*celda_ancho]
            histograma, _ = np.histogram(celda, bins=np.arange(0, vecinos + 3), range=(0, vecinos + 2))
            histograma = histograma.astype("float32")
            histograma /= (histograma.sum() + 1e-6) # Previene división para celdas vacías
            histogramas_espaciales.append(histograma)
            
    return np.concatenate(histogramas_espaciales)

def construir_fila_caracteristicas(id_imagen, clase, etiqueta, tiempo_ms, prefijo, vector):
    fila = {
        "image_id": id_imagen,
        "clase": clase,
        "label": etiqueta,
        "time_ms": tiempo_ms
    }
    fila.update({f"{prefijo}_{i}": val for i, val in enumerate(vector)})
    return fila


# PIPELINE PRINCIPAL DE EXTRACCIÓN
def ejecutar_extraccion_caracteristicas():
    os.makedirs(DIR_CARACTERISTICAS, exist_ok=True)
    os.makedirs(DIR_RESULTADOS, exist_ok=True)
    
    ruta_catalogo = DIR_METADATOS / "dataset_catalog.csv"
    if not ruta_catalogo.exists():
        raise FileNotFoundError(f"No se encontró el catálogo de imágenes en: {ruta_catalogo}")
        
    df_catalogo = pd.read_csv(ruta_catalogo)
    
    # Inicialización de almacenamiento y contadores de auditoría
    datos_hu, datos_hog, datos_lbp = [], [], []
    contador_procesadas = 0
    contador_omitidas = 0
    contador_errores = 0
    
    print("Iniciando extracción masiva de características...")
    tiempo_inicio = time.perf_counter()
    
    for idx, fila in df_catalogo.iterrows():
        id_imagen = fila["image_id"]
        clase = fila["clase"]
        etiqueta = fila["label"]
        
        ruta_binaria = DIR_PROCESADOS / "binary" / f"{id_imagen}_binary.png"
        ruta_clahe = DIR_PROCESADOS / "clahe" / f"{id_imagen}_clahe.png"
        
        # Validar existencia física del preprocesamiento antes de cargar
        if not ruta_binaria.exists() or not ruta_clahe.exists():
            contador_omitidas += 1
            continue
            
        try:
            imagen_binaria = cv2.imread(str(ruta_binaria), cv2.IMREAD_GRAYSCALE)
            imagen_clahe = cv2.imread(str(ruta_clahe), cv2.IMREAD_GRAYSCALE)
            
            if imagen_binaria is None or imagen_clahe is None:
                contador_errores += 1
                continue
                
            # 1. Extracción de Momentos de Hu
            t0 = time.perf_counter()
            vector_hu = extraer_caracteristicas_hu(imagen_binaria)
            tiempo_hu = (time.perf_counter() - t0) * 1000
            datos_hu.append(construir_fila_caracteristicas(id_imagen, clase, etiqueta, tiempo_hu, "hu", vector_hu))
            
            # 2. Extracción de HOG
            t0 = time.perf_counter()
            vector_hog = extraer_caracteristicas_hog(imagen_clahe)
            tiempo_hog = (time.perf_counter() - t0) * 1000
            datos_hog.append(construir_fila_caracteristicas(id_imagen, clase, etiqueta, tiempo_hog, "hog", vector_hog))
            
            # 3. Extracción de LBP Espacial 4x4
            t0 = time.perf_counter()
            vector_lbp = extraer_caracteristicas_lbp_espacial(imagen_clahe)
            tiempo_lbp = (time.perf_counter() - t0) * 1000
            datos_lbp.append(construir_fila_caracteristicas(id_imagen, clase, etiqueta, tiempo_lbp, "lbp", vector_lbp))
            
            contador_procesadas += 1
            
        except Exception as e:
            contador_errores += 1
            continue

    tiempo_total_segundos = time.perf_counter() - tiempo_inicio

    # Exportar archivos CSV listos para Aprendizaje Automático
    df_hu = pd.DataFrame(datos_hu)
    df_hog = pd.DataFrame(datos_hog)
    df_lbp = pd.DataFrame(datos_lbp)
    
    df_hu.to_csv(DIR_CARACTERISTICAS / "features_hu.csv", index=False)
    df_hog.to_csv(DIR_CARACTERISTICAS / "features_hog.csv", index=False)
    df_lbp.to_csv(DIR_CARACTERISTICAS / "features_lbp.csv", index=False)
    

    # PROFILADO COMPUTACIONAL Y RESUMEN ESTADÍSTICO

    # Calcular métricas para comparación técnica
    estadisticas_comparativas = [
        {
            "Descriptor": "Hu Moments",
            "N. de Características": len(vector_hu),
            "Formato": str(vector_hu.dtype),
            "Tiempo promedio (ms)": round(df_hu["time_ms"].mean(), 4),
            "Costo computacional": "Bajo",
            "Tipo de representación": "Forma / Geometria"
        },
        {
            "Descriptor": "HOG",
            "N. de Características": len(vector_hog),
            "Formato": str(vector_hog.dtype),
            "Tiempo promedio (ms)": round(df_hog["time_ms"].mean(), 4),
            "Costo computacional": "Alto",
            "Tipo de representación": "Forma / Gradientes"
        },
        {
            "Descriptor": "Spatial LBP (4x4)",
            "N. de Características": len(vector_lbp),
            "Formato": str(vector_lbp.dtype),
            "Tiempo promedio (ms)": round(df_lbp["time_ms"].mean(), 4),
            "Costo computacional": "Medio",
            "Tipo de representación": "Textura"
        }
    ]
    
    df_comparativa = pd.DataFrame(estadisticas_comparativas)
    df_comparativa.to_csv(DIR_RESULTADOS / "descriptor_comparison.csv", index=False)
    
    # Generar y persistir metadata resumen (JSON)
    estadisticas_resumen = {
        "ejecucion": {
            "total_imagenes_catalogadas": len(df_catalogo),
            "exitosas": contador_procesadas,
            "omitidas": contador_omitidas,
            "errores": contador_errores,
            "tiempo_total_segundos": round(tiempo_total_segundos, 4)
        },
        "descriptores": {
            "hu": {
                "features_count": len(vector_hu),
                "mean_ms": round(df_hu["time_ms"].mean(), 4),
                "std_ms": round(df_hu["time_ms"].std(), 4),
                "min_ms": round(df_hu["time_ms"].min(), 4),
                "max_ms": round(df_hu["time_ms"].max(), 4)
            },
            "hog": {
                "features_count": len(vector_hog),
                "mean_ms": round(df_hog["time_ms"].mean(), 4),
                "std_ms": round(df_hog["time_ms"].std(), 4),
                "min_ms": round(df_hog["time_ms"].min(), 4),
                "max_ms": round(df_hog["time_ms"].max(), 4)
            },
            "lbp": {
                "features_count": len(vector_lbp),
                "mean_ms": round(df_lbp["time_ms"].mean(), 4),
                "std_ms": round(df_lbp["time_ms"].std(), 4),
                "min_ms": round(df_lbp["time_ms"].min(), 4),
                "max_ms": round(df_lbp["time_ms"].max(), 4)
            }
        }
    }
    
    with open(DIR_METADATOS / "descriptor_summary.json", "w", encoding="utf-8") as f:
        json.dump(estadisticas_resumen, f, indent=4)

    # Mostrar reporte de rendimiento en pantalla
    print("\n" + "="*80)
    print("      REPORTE DE EXTRACCIÓN Y DIAGNÓSTICO COMPUTACIONAL - META 3")
    print("="*80)
    print(df_comparativa.to_string(index=False))
    print("-" * 80)
    print(f"  * Rostros procesados con éxito: {contador_procesadas:<5} | Fallidos/Errores: {contador_errores}")
    print(f"  * Tiempo total de extracción:   {tiempo_total_segundos:.2f} segundos")
    print(f"  * Reporte JSON guardado en:      {DIR_METADATOS / 'descriptor_summary.json'}")
    print("="*80)

ejecutar_extraccion_caracteristicas()
