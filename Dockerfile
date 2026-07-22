FROM tensorflow/tensorflow:2.21.0

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    BASE_DIR=/app \
    MODELS_DIR=/app/models \
    RESULTS_DIR=/app/results \
    DATA_METADATA_DIR=/app/data/metadata \
    CONFIG_DIR=/app/deployment/webapp/config

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgomp1 \
    libgl1 \
    libsm6 \
    libxext6 \
    && rm -rf /var/lib/apt/lists/*

COPY deployment/webapp/backend/requirements.txt /tmp/requirements-webapp.txt
RUN grep -vE '^(tensorflow-cpu|keras)==' /tmp/requirements-webapp.txt > /tmp/requirements-docker.txt \
    && pip install --no-cache-dir -r /tmp/requirements-docker.txt

# Copia el proyecto completo para que modelos, resultados, data, frontend,
# notebooks y artefactos historicos queden disponibles dentro de la imagen.
COPY . /app

WORKDIR /app/deployment/webapp/backend

EXPOSE 5780

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "5780"]
