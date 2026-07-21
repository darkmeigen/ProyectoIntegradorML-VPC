// comparacion.js

async function openComparison(sourceModelId) {
    // Escondemos las demas vistas
    document.querySelectorAll('.view').forEach(v => v.classList.add('hidden'));
    showElement('view-comparison');
    
    const sourceCol = document.getElementById("comp-source");
    const targetCol = document.getElementById("comp-target");
    
    sourceCol.innerHTML = "<p>Cargando detalles del modelo base...</p>";
    targetCol.innerHTML = "<p>Cargando comparación con S.A.M....</p>";
    
    // Obtener detalles del source
    const sourceDetails = await getModelDetails(sourceModelId);
    // Target siempre es SAM
    const targetId = "sam_seed_52";
    const targetDetails = await getModelDetails(targetId);
    
    if (!sourceDetails || !targetDetails) {
        sourceCol.innerHTML = "<p>Error al cargar la comparación.</p>";
        targetCol.innerHTML = "";
        return;
    }
    
    const sourceDataset = sourceDetails.info.dataset || "Validation";
    const targetDataset = targetDetails.info.dataset || "Validation";
    
    let datasetWarning = "";
    if (sourceDataset !== targetDataset) {
        datasetWarning = `
            <div class="alert alert-warning">
                <div class="alert-icon">⚠️</div>
                <div class="alert-content">
                    <p>Atención: Se están comparando métricas evaluadas sobre conjuntos diferentes (${sourceDataset} vs ${targetDataset}).</p>
                </div>
            </div>
        `;
    }
    
    sourceCol.innerHTML = `
        <div class="card">
            <h3 class="card-title">${sourceDetails.info.name}</h3>
            ${datasetWarning}
            ${renderMetricsTable(sourceDetails.metrics, sourceDataset)}
            ${sourceDetails.assets && sourceDetails.assets.confusion_matrix ? 
                `<img src="${sourceDetails.assets.confusion_matrix}" alt="CM" class="cm-image">` : ''}
        </div>
    `;
    
    targetCol.innerHTML = `
        <div class="card">
            <h3 class="card-title">${targetDetails.info.name}</h3>
            ${renderMetricsTable(targetDetails.metrics, targetDataset)}
            ${targetDetails.assets && targetDetails.assets.confusion_matrix ? 
                `<img src="${targetDetails.assets.confusion_matrix}" alt="CM" class="cm-image">` : ''}
        </div>
    `;
}

document.getElementById("btn-close-comparison").addEventListener("click", () => {
    hideElement('view-comparison');
    showElement('view-classics'); // Volver a clásicos por defecto
});
