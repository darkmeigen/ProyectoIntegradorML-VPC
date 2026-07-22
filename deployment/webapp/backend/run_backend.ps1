$env:CONFIG_DIR="../config"
$env:MODELS_DIR="../../../models"
$env:RESULTS_DIR="../../../results"
$env:DATA_METADATA_DIR="../../../data/metadata"
$env:BASE_DIR="../../.."
$env:PYTHONPATH="."
..\..\..\venv\Scripts\python -m uvicorn app:app --port 8000
