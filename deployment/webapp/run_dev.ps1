$env:BASE_DIR="C:/Users/juanf/OneDrive/Desktop/ProyectoIntegradorML-VCP"
$env:MODELS_DIR="$env:BASE_DIR/models"
$env:RESULTS_DIR="$env:BASE_DIR/results"
$env:DATA_METADATA_DIR="$env:BASE_DIR/data/metadata"
$env:CONFIG_DIR="$env:BASE_DIR/deployment/webapp/config"
$env:PYTHONPATH="$env:BASE_DIR/deployment/webapp/backend"

Write-Host "Iniciando backend..."
Start-Process -FilePath "$env:BASE_DIR\venv\Scripts\python.exe" -ArgumentList "-m uvicorn app:app --host 127.0.0.1 --port 8000" -WorkingDirectory "$env:BASE_DIR/deployment/webapp/backend" -NoNewWindow
