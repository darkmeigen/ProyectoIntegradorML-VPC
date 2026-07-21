// modelos.js

let allModelsCache = null;

async function renderClassics() {
    if (!allModelsCache) {
        allModelsCache = await getModels();
    }
    
    if (!allModelsCache) {
        document.getElementById("classics-container").innerHTML = "<p>Error al cargar los modelos.</p>";
        return;
    }
    
    const algoFilter = document.getElementById("filter-algorithm").value;
    const descFilter = document.getElementById("filter-descriptor").value;
    const verFilter = document.getElementById("filter-version").value;
    
    let html = "";
    
    for (const [id, model] of Object.entries(allModelsCache)) {
        if (!model.display_enabled || model.family !== "classical") continue;
        
        if (algoFilter !== "all" && model.algorithm !== algoFilter) continue;
        if (descFilter !== "all" && model.descriptor !== descFilter) continue;
        if (verFilter !== "all" && model.version !== verFilter) continue;
        
        html += createModelCard(id, model);
    }
    
    if (html === "") {
        html = "<p>No se encontraron modelos con los filtros seleccionados.</p>";
    }
    
    document.getElementById("classics-container").innerHTML = html;
}

function createModelCard(id, model) {
    const isInferable = model.inference_available;
    const btnText = isInferable ? "Probar modelo" : "Inferencia deshabilitada";
    const btnClass = isInferable ? "btn-primary" : "btn-secondary";
    const btnDisabled = isInferable ? "" : "disabled";
    
    let warningHtml = "";
    if (!isInferable && model.disabled_reason) {
        warningHtml = `<p class="upload-hint">ℹ️ ${model.disabled_reason}</p>`;
    }
    
    return `
        <div class="card">
            <h3 class="card-title">${model.name}</h3>
            <p><strong>Dataset evaluado:</strong> ${model.dataset || "Validation"}</p>
            <div class="btn-group">
                <button class="btn btn-secondary" onclick="openComparison('${id}')">Ver detalles / Comparar</button>
                <button class="btn ${btnClass}" ${btnDisabled} onclick="openInference('${id}', '${model.name}')">${btnText}</button>
            </div>
            ${warningHtml}
        </div>
    `;
}

async function renderSAM() {
    if (!allModelsCache) {
        allModelsCache = await getModels();
    }
    
    const samId = "sam_seed_52";
    const samModel = allModelsCache ? allModelsCache[samId] : null;
    
    if (!samModel) return;
    
    const details = await getModelDetails(samId);
    if (!details) return;
    
    const container = document.getElementById("sam-metrics-container");
    
    let html = `
        <div class="card">
            <h3 class="card-title">Métricas Oficiales</h3>
            ${renderMetricsTable(details.metrics, samModel.dataset)}
            <div class="btn-group">
                <button class="btn btn-primary" onclick="openInference('${samId}', '${samModel.name}')">Probar modelo</button>
            </div>
        </div>
    `;
    
    if (details.assets && details.assets.confusion_matrix) {
        html += `
            <div class="card">
                <h3 class="card-title">Matriz de Confusión</h3>
                <img src="${details.assets.confusion_matrix}" alt="Matriz de Confusión SAM" class="cm-image">
            </div>
        `;
    }
    
    container.innerHTML = html;
}

document.getElementById("filter-algorithm").addEventListener("change", renderClassics);
document.getElementById("filter-descriptor").addEventListener("change", renderClassics);
document.getElementById("filter-version").addEventListener("change", renderClassics);
