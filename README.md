\------------------------------------------------------------------------------

1\. REQUISITOS DEL SISTEMA

\------------------------------------------------------------------------------

Este proyecto está programado en Python 3 y requiere las siguientes librerías:



&#x20; - opencv-python   (Procesamiento de imágenes y Momentos de Hu)

&#x20; - scikit-image    (Descriptores HOG y LBP)

&#x20; - pandas          (Gestión de catálogos y generación de CSVs)

&#x20; - numpy           (Cálculo matricial)

&#x20; - pyyaml          (Carga de configuración yaml)



Para instalar las dependencias de forma rápida, puedes correr el comando:

&#x20; pip install opencv-python scikit-image pandas numpy pyyaml



\------------------------------------------------------------------------------

2\. ESTRUCTURA DE CARPETAS DEL PROYECTO

\------------------------------------------------------------------------------

El proyecto se auto-organiza bajo la siguiente estructura modular:



Proyecto\_Prediccion/

├── config/

│   └── config.yaml            <-- Parámetros de mejoramiento y descriptores

├── data/

│   ├── metadata/              <-- dataset\_catalog.csv y class\_mapping.json

│   ├── processed/             <-- Imágenes binarizadas, CLAHE y resized

│   └── features/              <-- Los 3 CSVs de descriptores (Hu, HOG, LBP)

├── src/

│   └── vision/                <-- Tus scripts de procesamiento de imagen

└── results/

&#x20;   └── vision/                <-- Gráficos e informes de rendimiento de CV



\------------------------------------------------------------------------------

3\. FLUJO DE TRABAJO Y EJECUCIÓN (PASO A PASO)

\------------------------------------------------------------------------------

Para correr el proyecto integrador de forma exitosa, ejecuta las celdas de tu

Jupyter Notebook en el siguiente orden:



PASO 1: Extracción del Dataset

&#x20; Extraer el archivo "8266730.zip" de tu carpeta de descargas en la ruta

&#x20; física "data/raw/" de tu proyecto. Asegúrate de descomprimir las clases

&#x20; internas (.rar) de forma manual y borrar los comprimidos.



PASO 2: Análisis y Catalogación (Fase 1)

&#x20; Ejecutar la Celda de Análisis. Escaneará tu carpeta "data/raw/", generará

&#x20; un hash SHA-256 por cada imagen para omitir duplicados y creará el archivo

&#x20; "dataset\_catalog.csv" con la columna "clase" mapeada numéricamente.



PASO 3: Preprocesamiento y Mejoramiento de Imágenes (Fase 2)

&#x20; Ejecutar la Celda de Preprocesamiento. Tomará las imágenes del catálogo,

&#x20; las redimensionará a 128x128 píxeles con relleno de reflexión de borde,

&#x20; aplicará CLAHE para el contraste local, filtro bilateral para eliminar el

&#x20; ruido de fondo, y binarización global de Otsu.



PASO 4: Extracción de Características (Fase 3)

&#x20; Ejecutar la Celda de Extracción. Obtendrá de forma secuencial:

&#x20;   - 7 Momentos logarítmicos de Hu (geometría de silueta binaria).

&#x20;   - HOG (rasgos espaciales y formas de rostros).

&#x20;   - Spatial LBP en cuadrícula 4x4 (textura facial preservando geometría).

&#x20; Exportará de forma automática 3 archivos CSV numéricos listos para ML.

