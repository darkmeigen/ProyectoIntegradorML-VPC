// vision.js

async function renderVisionPipeline() {
    const container = document.getElementById("vision-pipeline-container");
    const data = await getVisionPipeline();
    
    if (!data) {
        container.innerHTML = "<p>Error al cargar la información del pipeline.</p>";
        return;
    }
    
    let html = `
        <div class="card">
            <h3 class="card-title">Distribución del Dataset</h3>
            <div class="table-wrapper">
                <table class="metrics-table summary-table">
                    <thead>
                        <tr>
                            <th>Partición</th>
                            <th>Total de imágenes</th>
                        </tr>
                    </thead>
                    <tbody>
                        <tr>
                            <td>Entrenamiento</td>
                            <td>${data.dataset_info.train}</td>
                        </tr>
                        <tr>
                            <td>Validación</td>
                            <td>${data.dataset_info.validation}</td>
                        </tr>
                        <tr>
                            <td>Prueba (Test)</td>
                            <td>${data.dataset_info.test}</td>
                        </tr>
                        <tr>
                            <td><strong>Total</strong></td>
                            <td><strong>${data.dataset_info.total_images}</strong></td>
                        </tr>
                    </tbody>
                </table>
            </div>
        </div>
        
        <div class="comparison-grid">
            <div class="comparison-column">
                <div class="card">
                    <h3 class="card-title">Pipeline Clásico</h3>
                    <ul>
    `;
    
    data.classical.forEach(step => {
        html += `<li><strong>${step.step}:</strong> ${step.description}</li>`;
    });
    
    html += `
                    </ul>
                </div>
            </div>
            <div class="comparison-column">
                <div class="card">
                    <h3 class="card-title">Pipeline CNN (S.A.M.)</h3>
                    <ul>
    `;
    
    data.cnn.forEach(step => {
        html += `<li><strong>${step.step}:</strong> ${step.description}</li>`;
    });
    
    html += `
                    </ul>
                </div>
            </div>
        </div>
    `;
    
    container.innerHTML = html;

    // Attach listener to live vision button
    const btnLiveVision = document.getElementById("btn-live-vision");
    if (btnLiveVision) {
        btnLiveVision.addEventListener("click", () => {
            openLiveVisionModal();
        });
    }
}

function openLiveVisionModal() {
    let modal = document.getElementById("live-vision-modal");
    if (!modal) {
        // Create modal dynamically
        modal = document.createElement("div");
        modal.id = "live-vision-modal";
        modal.className = "modal-overlay";
        modal.innerHTML = `
            <div class="modal" style="max-width: 900px; width: 90%; max-height: 90vh; overflow-y: auto;">
                <div class="modal-header">
                    <h2>Procesamiento y Extracción en Vivo</h2>
                    <button class="close-btn" id="close-live-vision-modal">&times;</button>
                </div>
                <div class="modal-body">
                    <div class="upload-zone" id="lv-upload-zone" style="margin-bottom: 20px;">
                        <p>Arrastra y suelta una imagen aquí, o</p>
                        <input type="file" id="lv-file-input" accept=".jpg, .jpeg, .png, .webp" class="hidden">
                        <button class="btn btn-secondary" id="lv-btn-select">Seleccionar archivo</button>
                    </div>
                    
                    <div id="lv-loading" class="inference-loading hidden">
                        <div class="spinner"></div>
                        <p>Procesando y extrayendo características...</p>
                    </div>

                    <div id="lv-error" class="alert alert-error hidden"></div>

                    <div id="lv-results" class="hidden">
                        <h3>Etapas Visuales (Preprocesamiento)</h3>
                        <div class="cards-grid" id="lv-stages" style="grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 15px; margin-bottom: 30px;">
                            <!-- Etapas visuales -->
                        </div>
                        
                        <h3>Características Extraídas</h3>
                        <div class="cards-grid" style="grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 15px;">
                            <div class="card">
                                <h4>Hu Moments (7)</h4>
                                <div style="max-height: 150px; overflow-y: auto; background: #f8f9fa; padding: 10px; border-radius: 4px;">
                                    <pre id="lv-hu" style="font-size: 12px; margin: 0;"></pre>
                                </div>
                            </div>
                            <div class="card">
                                <h4>HOG (8100)</h4>
                                <p style="font-size: 12px; color: #666;">Mostrando primeros 20 valores:</p>
                                <div style="max-height: 150px; overflow-y: auto; background: #f8f9fa; padding: 10px; border-radius: 4px;">
                                    <pre id="lv-hog" style="font-size: 12px; margin: 0;"></pre>
                                </div>
                            </div>
                            <div class="card">
                                <h4>Spatial LBP (160)</h4>
                                <p style="font-size: 12px; color: #666;">Mostrando primeros 20 valores:</p>
                                <div style="max-height: 150px; overflow-y: auto; background: #f8f9fa; padding: 10px; border-radius: 4px;">
                                    <pre id="lv-lbp" style="font-size: 12px; margin: 0;"></pre>
                                </div>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
        `;
        document.body.appendChild(modal);

        document.getElementById("close-live-vision-modal").addEventListener("click", () => {
            modal.classList.add("hidden");
        });

        const uploadZone = document.getElementById("lv-upload-zone");
        const fileInput = document.getElementById("lv-file-input");
        const btnSelect = document.getElementById("lv-btn-select");

        btnSelect.addEventListener("click", () => fileInput.click());

        fileInput.addEventListener("change", (e) => {
            if (e.target.files.length > 0) {
                processLiveImage(e.target.files[0]);
            }
        });

        uploadZone.addEventListener("dragover", (e) => {
            e.preventDefault();
            uploadZone.style.borderColor = "var(--primary-color)";
            uploadZone.style.backgroundColor = "rgba(9, 114, 211, 0.05)";
        });

        uploadZone.addEventListener("dragleave", (e) => {
            e.preventDefault();
            uploadZone.style.borderColor = "#ddd";
            uploadZone.style.backgroundColor = "#fafafa";
        });

        uploadZone.addEventListener("drop", (e) => {
            e.preventDefault();
            uploadZone.style.borderColor = "#ddd";
            uploadZone.style.backgroundColor = "#fafafa";
            if (e.dataTransfer.files.length > 0) {
                processLiveImage(e.dataTransfer.files[0]);
            }
        });
    }

    modal.classList.remove("hidden");
}

async function processLiveImage(file) {
    const loading = document.getElementById("lv-loading");
    const errorDiv = document.getElementById("lv-error");
    const resultsDiv = document.getElementById("lv-results");

    loading.classList.remove("hidden");
    errorDiv.classList.add("hidden");
    resultsDiv.classList.add("hidden");

    try {
        const formData = new FormData();
        formData.append("file", file);

        const response = await fetch(`${API_BASE}/vision/extract-live`, {
            method: "POST",
            body: formData
        });

        if (!response.ok) {
            const errData = await response.json();
            throw new Error(errData.detail || "Error en la extracción");
        }

        const data = await response.json();

        // Populate stages
        const stagesContainer = document.getElementById("lv-stages");
        stagesContainer.innerHTML = "";
        const stagesInfo = [
            { key: "original", label: "Original" },
            { key: "grayscale", label: "Grayscale" },
            { key: "clahe", label: "CLAHE" },
            { key: "binary", label: "Binary (OTSU)" }
        ];

        stagesInfo.forEach(info => {
            if (data.stages[info.key]) {
                stagesContainer.innerHTML += `
                    <div style="text-align: center;">
                        <img src="${data.stages[info.key]}" style="width: 100%; max-width: 150px; border-radius: 4px; border: 1px solid #ddd;" />
                        <p style="font-size: 13px; font-weight: bold; margin-top: 5px;">${info.label}</p>
                    </div>
                `;
            }
        });

        // Populate features
        document.getElementById("lv-hu").textContent = JSON.stringify(data.features.hu, null, 2);
        
        // Truncate long arrays for display
        const hogDisplay = data.features.hog.slice(0, 20).map(v => v.toFixed(6));
        document.getElementById("lv-hog").textContent = `[\n  ${hogDisplay.join(',\n  ')}\n  ...\n]`;
        
        const lbpDisplay = data.features.lbp.slice(0, 20).map(v => v.toFixed(6));
        document.getElementById("lv-lbp").textContent = `[\n  ${lbpDisplay.join(',\n  ')}\n  ...\n]`;

        resultsDiv.classList.remove("hidden");
    } catch (error) {
        console.error(error);
        errorDiv.textContent = error.message;
        errorDiv.classList.remove("hidden");
    } finally {
        loading.classList.add("hidden");
    }
}
