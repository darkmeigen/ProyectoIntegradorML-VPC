$ErrorActionPreference = "Stop"

$models = @(
    @("hu", "random_forest"),
    @("hu", "svm"),
    @("hu", "decision_tree"),
    @("hu", "mlp"),
    @("lbp", "random_forest"),
    @("lbp", "svm"),
    @("lbp", "decision_tree"),
    @("lbp", "mlp"),
    @("hog", "svm"),
    @("hog", "decision_tree")
)

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host " INICIANDO ENTRENAMIENTO DISTRIBUIDO (10 MODELOS LOCALES)" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

$total = $models.Count
$idx = 1

foreach ($model in $models) {
    $desc = $model[0]
    $clf = $model[1]
    
    Write-Host "`n[$idx/$total] Entrenando: Descriptor=$desc, Clasificador=$clf" -ForegroundColor Yellow
    
    try {
        # Ejecutar de forma síncrona para que no corran a la vez
        & .\venv\Scripts\python.exe -u src\machine\classical\train_12_models.py --resume --descriptor $desc --classifier $clf --n-jobs 4
        
        if ($LASTEXITCODE -ne 0) {
            Write-Host "[ADVERTENCIA] El entrenamiento de $desc + $clf terminó con código de error $LASTEXITCODE." -ForegroundColor Red
            Write-Host "El script continuará con el siguiente modelo asumiendo un fallo individual." -ForegroundColor Red
        } else {
            Write-Host "[EXITO] $desc + $clf completado." -ForegroundColor Green
        }
    } catch {
        Write-Host "[ERROR CRITICO] Ocurrió una interrupción severa: $_" -ForegroundColor Red
        Write-Host "Deteniendo todo el proceso." -ForegroundColor Red
        Read-Host "Presiona Enter para salir"
        exit 1
    }
    
    $idx++
}

Write-Host "`n============================================================" -ForegroundColor Cyan
Write-Host " TODOS LOS ENTRENAMIENTOS LOCALES FINALIZADOS" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan
Read-Host "Presiona Enter para cerrar"
