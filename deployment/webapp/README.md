# Interfaz Web - Proyecto Integrador ML-VCP

Esta aplicación web permite explorar y probar los modelos de Machine Learning desarrollados para el Proyecto Integrador ML-VCP.

## Características

- **Exploración de Modelos Clásicos:** Visualiza resultados, hiperparámetros y matrices de confusión para todos los modelos base y optimizados (HOG, LBP, Hu Moments).
- **Inferencia S.A.M. v1 (Sistema de Aprendizaje Multiclase):** Carga de imágenes en tiempo real y clasificación con la red neuronal convolucional VGG16 ajustada.
- **Experimento S.A.M. v2 (Face Crop):** Integra la inferencia mediante un pipeline en dos etapas (detección MTCNN, recorte con padding REFLECT y clasificación v2), permitiendo auditar la regresión frente al entrenamiento y evaluar la robustez al contexto visual.
- **Comparación de Modelos:** Permite la comparación visual de métricas y matrices contra la red S.A.M.
- **Pipeline de Visión por Computador:** Explicación técnica de las capas de preprocesamiento requeridas por cada familia de modelos.
- **Docker-ready:** Arquitectura aislada de solo lectura, desplegable a través de Docker Compose con proxy reverso Nginx.

## Requisitos Previos

- Docker
- Docker Compose

## Despliegue con Docker Compose

1. Desde el directorio raíz del repositorio (o desde la carpeta `deployment/webapp`), ejecuta:

```bash
docker compose build
docker compose up -d
```

2. Abre tu navegador y dirígete a: [http://localhost:8080](http://localhost:8080)

## Estructura de la Aplicación

- `backend/`: API escrita en FastAPI que se encarga de realizar la inferencia y leer las métricas de disco.
- `frontend/`: Interfaz Vanilla (HTML5, CSS3, JS Vanilla sin frameworks) expuesta mediante Nginx.
- `config/models_registry.json`: Archivo de configuración central que mapea los modelos válidos y sus respectivos artefactos, sin exponer el sistema de archivos subyacente.

## Seguridad

Los directorios `models`, `results` y `data` se montan como **solo lectura** en los contenedores. No es posible que el servicio modifique ni sobrescriba los resultados experimentales. El puerto 8000 interno no se expone a la máquina host, todas las peticiones pasan de forma segura por el proxy inverso en el puerto 8080.
