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
    const btnText = "Probar este modelo";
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
                <button class="btn btn-primary" onclick="openInference('${samId}', '${samModel.name}')">Probar este modelo</button>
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

async function renderSamV2() {
    if (!allModelsCache) {
        allModelsCache = await getModels();
    }
    
    const samId = "sam_v2_face_crop";
    const samModel = allModelsCache ? allModelsCache[samId] : null;
    
    if (!samModel) return;
    
    const details = await getModelDetails(samId);
    if (!details) return;
    
    const container = document.getElementById("sam-v2-metrics-container");
    
    let html = "";
    
    // Pipeline Face Crop
    html += `
        <div class="card">
            <h3>Pipeline Face Crop</h3>
            <p><strong>Detector:</strong> ${samModel.face_detector}</p>
            <p><strong>Margen:</strong> ${samModel.crop_margin * 100}%</p>
            <p><strong>Padding:</strong> ${samModel.padding_mode}</p>
            <p><strong>Resize:</strong> ${samModel.resize_method} (${samModel.input_size.join('x')})</p>
            <p><strong>Preprocesamiento:</strong> ${samModel.preprocessing}</p>
            <p class="upload-hint">Nota: La aumentación dinámica solo fue usada en Train. Validation permaneció sin aumentación. Tres imágenes de Train fueron rechazadas por el detector. Validation conservó sus 64 imágenes originales.</p>
            <div class="pipeline-visual">
                <span class="badge">Imagen original</span> → <span class="badge">MTCNN</span> → <span class="badge">BB + Margen 20%</span> → <span class="badge">Recorte + Padding</span> → <span class="badge">Resize 224x224</span> → <span class="badge">VGG16 Preprocess</span> → <span class="badge">Modelo v2</span>
            </div>
        </div>
    `;
    
    // Distribución de datos
    html += `
        <div class="card">
            <h3>Distribución de Datos</h3>
            <div style="display: flex; gap: 20px; flex-wrap: wrap;">
                <div style="flex: 1; min-width: 250px;">
                    <h4>Train Válido</h4>
                    <ul>
                        <li>Afro-ecuadorians: 35</li>
                        <li>European descendants: 35</li>
                        <li>Indigenous: 34</li>
                        <li>Mestizos: 194</li>
                        <li><strong>Total: 298</strong></li>
                    </ul>
                </div>
                <div style="flex: 1; min-width: 250px;">
                    <h4>Rechazos del Detector (Train)</h4>
                    <ul>
                        <li>Mestizos: 2</li>
                        <li>Indigenous: 1</li>
                        <li>Afro-ecuadorians: 0</li>
                        <li>European descendants: 0</li>
                    </ul>
                </div>
            </div>
        </div>
    `;
    
    // Métricas por seed
    const seedsResponse = await fetch('/api/models/sam_v2_face_crop/seeds');
    if (seedsResponse.ok) {
        const seedsData = await seedsResponse.json();
        html += `
            <div class="card">
                <h3>Métricas por Seed</h3>
                <div class="table-responsive">
                    <table class="metrics-table">
                        <thead>
                            <tr>
                                <th>Seed</th>
                                <th>Etapa</th>
                                <th>F1 macro</th>
                                <th>Balanced Accuracy</th>
                                <th>Recall mínimo</th>
                                <th>Accuracy</th>
                            </tr>
                        </thead>
                        <tbody>
                            ${seedsData.map(r => `
                                <tr>
                                    <td>${r.Seed || 'Promedio'}</td>
                                    <td>${r['Etapa seleccionada'] || '-'}</td>
                                    <td>${r['F1 macro'] != null ? Number(r['F1 macro']).toFixed(4) : '-'}</td>
                                    <td>${r['Balanced Accuracy'] != null ? Number(r['Balanced Accuracy']).toFixed(4) : '-'}</td>
                                    <td>${r['Recall mínimo'] != null ? Number(r['Recall mínimo']).toFixed(4) : '-'}</td>
                                    <td>${r['Accuracy'] != null ? Number(r['Accuracy']).toFixed(4) : '-'}</td>
                                </tr>
                            `).join('')}
                        </tbody>
                    </table>
                </div>
            </div>
        `;
    }
    
    // Comparación v1 vs v2
    html += `
        <div class="card">
            <h3>Comparación S.A.M. v1 vs S.A.M. v2</h3>
            <p>Comparación de la mejor seed y promedios.</p>
            <button class="btn btn-secondary" onclick="openComparison('sam_v2_face_crop', 'sam_seed_52')">Comparar S.A.M. v1 vs S.A.M. v2</button>
        </div>
    `;

    // Robustez al Contexto
    const contextResponse = await fetch('/api/models/sam_v2_face_crop/context-robustness');
    if (contextResponse.ok) {
        const contextData = await contextResponse.json();
        html += `
            <div class="card">
                <h3>Sensibilidad al Contexto Visual</h3>
                <p>Resultados de las modificaciones controladas en Validation.</p>
                <div class="table-responsive">
                    <table class="metrics-table">
                        <thead>
                            <tr>
                                <th>Condición</th>
                                <th>F1 macro</th>
                                <th>Accuracy</th>
                                <th>Cambios (%)</th>
                                <th>Entropía</th>
                            </tr>
                        </thead>
                        <tbody>
                            ${contextData.map(r => `
                                <tr>
                                    <td>${r['Condicion']}</td>
                                    <td>${r['F1 macro'] != null ? Number(r['F1 macro']).toFixed(4) : '-'}</td>
                                    <td>${r['Accuracy'] != null ? Number(r['Accuracy']).toFixed(4) : '-'}</td>
                                    <td>${r['Cambios vs Original (%)'] != null ? Number(r['Cambios vs Original (%)']).toFixed(1) + '%' : '-'}</td>
                                    <td>${r['Entropia Media'] != null ? Number(r['Entropia Media']).toFixed(4) : '-'}</td>
                                </tr>
                            `).join('')}
                        </tbody>
                    </table>
                </div>
                <p class="upload-hint"><strong>Conclusión:</strong> Las predicciones de S.A.M. v1 mostraron sensibilidad alta ante determinadas modificaciones controladas del contexto visual, especialmente al neutralizar el fondo.</p>
            </div>
        `;
    }
    
    // Prueba externa
    const extResponse = await fetch('/api/models/sam_v2_face_crop/external-comparison');
    if (extResponse.ok) {
        const extData = await extResponse.json();
        html += `
            <div class="card">
                <h3>Comparación con Imágenes Externas</h3>
                <p class="upload-hint">Estas imágenes externas no poseen etiquetas verificadas. Los resultados sirven para estudiar estabilidad y sensibilidad al encuadre, no para medir exactitud.</p>
                <p><strong>Consistencia por persona:</strong> No calculable: solo existe una fotografía por grupo.</p>
                
                <div class="external-grid" style="display:grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 15px; margin-top: 15px;">
                    ${extData.map(r => `
                        <div style="border: 1px solid var(--border-color); border-radius: 4px; padding: 10px;">
                            <h4>${r.image_name}</h4>
                            <p><strong>Pred. v1 (Original):</strong> ${r.sam_v1_original_pred} (confianza: ${Number(r.sam_v1_original_conf).toFixed(4)})</p>
                            <p><strong>Pred. v2 (Crop):</strong> ${r.sam_v2_crop_pred} (confianza: ${Number(r.sam_v2_crop_conf).toFixed(4)})</p>
                            ${r.class_changed ? '<span class="badge badge-error">Cambio de clase detectado</span>' : '<span class="badge">Misma clase</span>'}
                        </div>
                    `).join('')}
                </div>
            </div>
        `;
    }
    
    // Matrices de confusión
    if (details.assets && details.assets.confusion_matrix) {
        html += `
            <div class="card">
                <h3 class="card-title">Matriz de Confusión (Mejor Seed)</h3>
                <img src="${details.assets.confusion_matrix}" alt="Matriz de Confusión SAM v2" class="cm-image" style="max-width: 100%; height: auto;">
            </div>
        `;
    }

    // Inference btn
    const isInferable = samModel.inference_available;
    const btnText = "Probar este modelo";
    const btnClass = isInferable ? "btn-primary" : "btn-secondary";
    const btnDisabled = isInferable ? "" : "disabled";
    
    let warningHtml = "";
    if (!isInferable && samModel.inference_disabled_reason) {
        warningHtml = `<p class="upload-hint">ℹ️ ${samModel.inference_disabled_reason}</p>`;
    }

    html += `
        <div class="card" style="margin-top: 20px;">
            <h3>Probar Experimento</h3>
            ${warningHtml}
            <div class="btn-group">
                <button class="btn ${btnClass}" ${btnDisabled} onclick="openInferenceSamV2('${samId}', '${samModel.name}')">${btnText}</button>
            </div>
        </div>
    `;
    
    container.innerHTML = html;
}

document.getElementById("filter-algorithm").addEventListener("change", renderClassics);
document.getElementById("filter-descriptor").addEventListener("change", renderClassics);
document.getElementById("filter-version").addEventListener("change", renderClassics);
