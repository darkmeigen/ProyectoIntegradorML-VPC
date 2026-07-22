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

    document.getElementById("classics-container").innerHTML =
        html || "<p>No se encontraron modelos con los filtros seleccionados.</p>";
}

function createModelCard(id, model) {
    const isInferable = model.inference_available;
    const isBestClassical = id === "rf_hog_optimized";
    const warningHtml = (!isInferable && model.disabled_reason)
        ? `<p class="upload-hint">Info: ${model.disabled_reason}</p>`
        : "";
    const bestBadgeHtml = isBestClassical
        ? `<div class="best-model-row"><span class="badge badge-best">Mejor modelo clásico</span><span class="best-model-note"></span></div>`
        : "";

    return `
        <div class="card ${isBestClassical ? "best-model-card" : ""}">
            ${bestBadgeHtml}
            <h3 class="card-title">${model.name}</h3>
            <p><strong>Dataset evaluado:</strong> ${model.dataset || "Validation"}</p>
            <div class="btn-group">
                <button class="btn btn-secondary" onclick="openComparison('${id}')">Ver detalles / Comparar</button>
                <button class="btn ${isInferable ? "btn-primary" : "btn-secondary"}" ${isInferable ? "" : "disabled"} onclick="openInference('${id}', '${model.name}')">Probar este modelo</button>
            </div>
            ${warningHtml}
        </div>
    `;
}

function renderNeuralNetworkCard(samId, modelName) {
    return `
        <div class="card nn-card">
            <div class="nn-card-header">
                <div>
                    <h3 class="card-title">Visualización de la Red Neuronal</h3>
                    <p>Representación conceptual de S.A.M. v1: imagen facial, extracción convolucional con VGG16, capas densas y salida Softmax.</p>
                </div>
                <span class="badge">Modelo seleccionado</span>
            </div>

            <div class="nn-visual-wrapper">
                <svg class="nn-svg" viewBox="0 0 1060 430" role="img" aria-label="Diagrama conceptual de la red neuronal S.A.M. v1">
                    <defs>
                        <linearGradient id="nnInput" x1="0" x2="1">
                            <stop offset="0%" stop-color="#0a4d7c"/>
                            <stop offset="100%" stop-color="#f2c500"/>
                        </linearGradient>
                        <linearGradient id="nnFeature" x1="0" x2="1">
                            <stop offset="0%" stop-color="#dfeaf2"/>
                            <stop offset="100%" stop-color="#0a4d7c"/>
                        </linearGradient>
                    </defs>

                    <text x="34" y="34" class="nn-section-title">Entrada</text>
                    <text x="205" y="34" class="nn-section-title">Extracción de características</text>
                    <text x="548" y="34" class="nn-section-title">Capas densas</text>
                    <text x="880" y="34" class="nn-section-title">Salida</text>

                    <rect x="42" y="150" width="92" height="92" rx="4" class="nn-image-frame"/>
                    <rect x="56" y="164" width="64" height="64" rx="3" fill="url(#nnInput)"/>
                    <text x="36" y="270" class="nn-label">Imagen de Entrada</text>
                    <text x="38" y="290" class="nn-small">224x224x3</text>

                    <g>
                        <rect x="210" y="118" width="42" height="142" rx="4" fill="url(#nnFeature)"/>
                        <rect x="238" y="132" width="42" height="142" rx="4" fill="url(#nnFeature)"/>
                        <rect x="266" y="146" width="42" height="142" rx="4" fill="url(#nnFeature)"/>
                        <text x="205" y="315" class="nn-label">VGG16</text>
                        <text x="190" y="335" class="nn-small">13 convolucionales</text>
                    </g>

                    <g>
                        <rect x="390" y="132" width="72" height="116" rx="4" class="nn-layer-box"/>
                        <text x="384" y="276" class="nn-label">Fine-tuning</text>
                        <text x="388" y="296" class="nn-small">block5 activo</text>
                    </g>

                    <g class="nn-dense-layer">
                        <circle cx="570" cy="108" r="18"/>
                        <circle cx="570" cy="158" r="18"/>
                        <circle cx="570" cy="208" r="18"/>
                        <circle cx="570" cy="258" r="18"/>
                        <circle cx="570" cy="308" r="18"/>
                        <text x="532" y="354" class="nn-label">Densas</text>
                    </g>

                    <g class="nn-dense-layer">
                        <circle cx="720" cy="132" r="18"/>
                        <circle cx="720" cy="182" r="18"/>
                        <circle cx="720" cy="232" r="18"/>
                        <circle cx="720" cy="282" r="18"/>
                        <text x="690" y="354" class="nn-label">Dropout</text>
                    </g>

                    <g class="nn-output-layer">
                        <rect class="nn-class-box" data-class="Afro-ecuadorians" x="880" y="86" width="138" height="38" rx="4"/>
                        <rect class="nn-class-box" data-class="European descendants" x="880" y="146" width="138" height="38" rx="4"/>
                        <rect class="nn-class-box" data-class="Indigenous" x="880" y="206" width="138" height="38" rx="4"/>
                        <rect class="nn-class-box" data-class="Mestizos" x="880" y="266" width="138" height="38" rx="4"/>
                        <text x="897" y="110">Afroecuatorianos</text>
                        <text x="895" y="170">Desc. europeos</text>
                        <text x="914" y="230">Indígenas</text>
                        <text x="918" y="290">Mestizos</text>
                        <text x="908" y="354" class="nn-label">Softmax</text>
                    </g>

                    <g class="nn-links">
                        <path d="M134 188 C170 188, 176 188, 210 188"/>
                        <path d="M308 188 C340 188, 352 190, 390 190"/>
                        <path d="M462 190 C500 120, 518 108, 552 108"/>
                        <path d="M462 190 C500 155, 518 158, 552 158"/>
                        <path d="M462 190 C500 190, 518 208, 552 208"/>
                        <path d="M462 190 C500 250, 518 258, 552 258"/>
                        <path d="M462 190 C500 305, 518 308, 552 308"/>
                        <path d="M588 108 C630 110, 662 126, 702 132"/>
                        <path d="M588 158 C630 160, 662 176, 702 182"/>
                        <path d="M588 208 C630 210, 662 226, 702 232"/>
                        <path d="M588 258 C630 260, 662 276, 702 282"/>
                        <path d="M588 308 C635 300, 665 286, 702 282"/>
                        <path d="M738 132 C790 118, 825 105, 880 105"/>
                        <path d="M738 182 C790 172, 825 165, 880 165"/>
                        <path d="M738 232 C790 226, 825 225, 880 225"/>
                        <path d="M738 282 C790 274, 825 285, 880 285"/>
                    </g>
                </svg>
            </div>

            <div class="table-wrapper">
                <table class="metrics-table summary-table">
                    <thead>
                        <tr>
                            <th>Bloque</th>
                            <th>Qué hace</th>
                            <th>Salida esperada</th>
                        </tr>
                    </thead>
                    <tbody>
                        <tr>
                            <td>Entrada</td>
                            <td>Recibe la imagen facial redimensionada.</td>
                            <td>224x224x3</td>
                        </tr>
                        <tr>
                            <td>VGG16</td>
                            <td>Extrae bordes, texturas, formas y rasgos visuales.</td>
                            <td>Mapas de características</td>
                        </tr>
                        <tr>
                            <td>Capas densas</td>
                            <td>Combinan las características aprendidas para separar clases.</td>
                            <td>Representación compacta</td>
                        </tr>
                        <tr>
                            <td>Softmax</td>
                            <td>Convierte la salida en probabilidades para las cuatro categorías.</td>
                            <td>4 probabilidades</td>
                        </tr>
                    </tbody>
                </table>
            </div>

            <div class="btn-group nn-action-row">
                <button class="btn btn-primary" onclick="openInference('${samId}', '${modelName}')">Probar este modelo</button>
            </div>
        </div>
    `;
}

function highlightNeuralOutput(className) {
    document.querySelectorAll(".nn-class-box").forEach(box => {
        box.classList.toggle("active", box.dataset.class === className);
    });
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
        ${renderNeuralNetworkCard(samId, samModel.name)}
        <div class="card">
            <h3 class="card-title">Métricas Oficiales</h3>
            ${renderMetricsTable(details.metrics, samModel.dataset)}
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

    html += `
        <div class="card">
            <h3>Pipeline Face Crop</h3>
            <p><strong>Detector:</strong> ${samModel.face_detector}</p>
            <p><strong>Margen:</strong> ${samModel.crop_margin * 100}%</p>
            <p><strong>Padding:</strong> ${samModel.padding_mode}</p>
            <p><strong>Resize:</strong> ${samModel.resize_method} (${samModel.input_size.join("x")})</p>
            <p><strong>Preprocesamiento:</strong> ${samModel.preprocessing}</p>
            <p class="upload-hint">Nota: La aumentación dinámica solo fue usada en Train. Validation permaneció sin aumentación. Tres imágenes de Train fueron rechazadas por el detector. Validation conservó sus 64 imágenes originales.</p>
            <div class="pipeline-visual">
                <span class="badge">Imagen original</span> → <span class="badge">MTCNN</span> → <span class="badge">BB + Margen 20%</span> → <span class="badge">Recorte + Padding</span> → <span class="badge">Resize 224x224</span> → <span class="badge">VGG16 Preprocess</span> → <span class="badge">Modelo v2</span>
            </div>
        </div>
    `;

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

    const seedsResponse = await fetch(`${API_BASE}/models/sam_v2_face_crop/seeds`);
    if (seedsResponse.ok) {
        const seedsData = await seedsResponse.json();
        if (Array.isArray(seedsData)) {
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
                                        <td>${r.Seed || "Promedio"}</td>
                                        <td>${r["Etapa seleccionada"] || "-"}</td>
                                        <td>${r["F1 macro"] != null ? Number(r["F1 macro"]).toFixed(4) : "-"}</td>
                                        <td>${r["Balanced Accuracy"] != null ? Number(r["Balanced Accuracy"]).toFixed(4) : "-"}</td>
                                        <td>${r["Recall mínimo"] != null ? Number(r["Recall mínimo"]).toFixed(4) : "-"}</td>
                                        <td>${r.Accuracy != null ? Number(r.Accuracy).toFixed(4) : "-"}</td>
                                    </tr>
                                `).join("")}
                            </tbody>
                        </table>
                    </div>
                </div>
            `;
        }
    }

    html += `
        <div class="card">
            <h3>Comparación S.A.M. v1 vs S.A.M. v2</h3>
            <p>Comparación de la mejor seed y promedios.</p>
            <button class="btn btn-secondary" onclick="openComparison('sam_v2_face_crop', 'sam_seed_52')">Comparar S.A.M. v1 vs S.A.M. v2</button>
        </div>
    `;

    const contextResponse = await fetch(`${API_BASE}/models/sam_v2_face_crop/context-robustness`);
    if (contextResponse.ok) {
        const contextData = await contextResponse.json();
        if (Array.isArray(contextData)) {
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
                                        <td>${r.Condicion}</td>
                                        <td>${r["F1 macro"] != null ? Number(r["F1 macro"]).toFixed(4) : "-"}</td>
                                        <td>${r.Accuracy != null ? Number(r.Accuracy).toFixed(4) : "-"}</td>
                                        <td>${r["Cambios vs Original (%)"] != null ? Number(r["Cambios vs Original (%)"]).toFixed(1) + "%" : "-"}</td>
                                        <td>${r["Entropia Media"] != null ? Number(r["Entropia Media"]).toFixed(4) : "-"}</td>
                                    </tr>
                                `).join("")}
                            </tbody>
                        </table>
                    </div>
                    <p class="upload-hint"><strong>Conclusión:</strong> Las predicciones de S.A.M. v1 mostraron sensibilidad alta ante determinadas modificaciones controladas del contexto visual, especialmente al neutralizar el fondo.</p>
                </div>
            `;
        }
    }

    if (details.assets && details.assets.confusion_matrix) {
        html += `
            <div class="card">
                <h3 class="card-title">Matriz de Confusión (Mejor Seed)</h3>
                <img src="${details.assets.confusion_matrix}" alt="Matriz de Confusión SAM v2" class="cm-image" style="max-width: 100%; height: auto;">
            </div>
        `;
    }

    const isInferable = samModel.inference_available;
    const warningHtml = (!isInferable && samModel.inference_disabled_reason)
        ? `<p class="upload-hint">Info: ${samModel.inference_disabled_reason}</p>`
        : "";

    html += `
        <div class="card" style="margin-top: 20px;">
            <h3>Probar Experimento</h3>
            ${warningHtml}
            <div class="btn-group">
                <button class="btn ${isInferable ? "btn-primary" : "btn-secondary"}" ${isInferable ? "" : "disabled"} onclick="openInferenceSamV2('${samId}', '${samModel.name}')">Probar este modelo</button>
            </div>
        </div>
    `;

    container.innerHTML = html;
}

document.getElementById("filter-algorithm").addEventListener("change", renderClassics);
document.getElementById("filter-descriptor").addEventListener("change", renderClassics);
document.getElementById("filter-version").addEventListener("change", renderClassics);
