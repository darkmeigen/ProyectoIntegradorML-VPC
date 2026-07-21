$ErrorActionPreference = "Stop"
$models = @(
    @("hog", "svm"),
    @("lbp", "svm"),
    @("hu", "svm"),
    @("lbp", "random_forest"),
    @("hu", "random_forest"),
    @("hog", "random_forest")
)

$total = $models.Length
$i = 1

foreach ($model in $models) {
    $desc = $model[0]
    $clf = $model[1]
    
    Write-Host ""
    Write-Host "============================================================" -ForegroundColor Cyan
    Write-Host "PROGRESO GLOBAL: $i / $total" -ForegroundColor Cyan
    Write-Host "Lanzando Optimizacion para: $desc + $clf" -ForegroundColor Cyan
    Write-Host "============================================================" -ForegroundColor Cyan
    
    # We use try-catch so one failing model doesn't stop the whole pipeline entirely without logging,
    # though the python script itself handles exceptions and saves status="failed".
    try {
        & .\venv\Scripts\python.exe -u src\machine\classical_optimization\optimize_models.py --resume --descriptor $desc --classifier $clf --n-iter 20 --cv-folds 5
    } catch {
        Write-Host "[ERROR] El script lanzo una excepcion externa para $desc + $clf." -ForegroundColor Red
    }
    
    $i++
}

Write-Host "============================================================" -ForegroundColor Green
Write-Host "TODAS LAS OPTIMIZACIONES FINALIZADAS" -ForegroundColor Green
Write-Host "============================================================" -ForegroundColor Green
