// prediccion.js

let currentModelId = null;
let currentFile = null;

function openInference(modelId, modelName) {
    currentModelId = modelId;
    document.getElementById("modal-model-name").textContent = modelName;
    
    // Reseteamos el modal
    clearImage();
    hideElement("inference-loading");
    hideElement("inference-error");
    hideElement("inference-results");
    
    showElement("inference-modal");
}

function closeInference() {
    hideElement("inference-modal");
    currentModelId = null;
    clearImage();
}

document.getElementById("close-modal").addEventListener("click", closeInference);

// Manejo de archivos
const uploadZone = document.getElementById("upload-zone");
const fileInput = document.getElementById("file-input");
const btnSelect = document.getElementById("btn-select-file");
const btnClear = document.getElementById("btn-clear-image");
const btnClassify = document.getElementById("btn-classify");
const imagePreview = document.getElementById("image-preview");

btnSelect.addEventListener("click", () => fileInput.click());

fileInput.addEventListener("change", (e) => {
    if (e.target.files.length > 0) {
        handleFile(e.target.files[0]);
    }
});

uploadZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    uploadZone.style.borderColor = "var(--action-primary)";
});

uploadZone.addEventListener("dragleave", (e) => {
    e.preventDefault();
    uploadZone.style.borderColor = "var(--border-color)";
});

uploadZone.addEventListener("drop", (e) => {
    e.preventDefault();
    uploadZone.style.borderColor = "var(--border-color)";
    if (e.dataTransfer.files.length > 0) {
        handleFile(e.dataTransfer.files[0]);
    }
});

function handleFile(file) {
    if (!["image/jpeg", "image/png", "image/webp"].includes(file.type)) {
        showError("Formato no soportado. Usa JPG, PNG o WEBP.");
        return;
    }
    
    if (file.size > 5 * 1024 * 1024) {
        showError("El archivo supera los 5MB.");
        return;
    }
    
    currentFile = file;
    hideElement("inference-error");
    hideElement("inference-results");
    
    const reader = new FileReader();
    reader.onload = (e) => {
        imagePreview.src = e.target.result;
        hideElement("upload-zone");
        showElement("preview-container");
    };
    reader.readAsDataURL(file);
}

function clearImage() {
    currentFile = null;
    fileInput.value = "";
    imagePreview.src = "";
    showElement("upload-zone");
    hideElement("preview-container");
    hideElement("inference-results");
    hideElement("inference-error");
}

btnClear.addEventListener("click", clearImage);

function showError(msg) {
    const errEl = document.getElementById("inference-error");
    errEl.textContent = msg;
    showElement("inference-error");
}

btnClassify.addEventListener("click", async () => {
    if (!currentFile || !currentModelId) return;
    
    hideElement("inference-error");
    hideElement("inference-results");
    showElement("inference-loading");
    btnClassify.disabled = true;
    btnClear.disabled = true;
    
    try {
        const result = await predictImage(currentModelId, currentFile);
        renderResults(result);
    } catch (error) {
        showError(error.message);
    } finally {
        hideElement("inference-loading");
        btnClassify.disabled = false;
        btnClear.disabled = false;
    }
});

function renderResults(result) {
    const container = document.getElementById("inference-results");
    
    let html = `
        <div style="margin-bottom: 20px;">
            <h3>Predicción Principal: <span class="metric-value highlight">${result.predicted_class}</span></h3>
            <p><strong>Probabilidad producida por el modelo:</strong> ${(result.confidence * 100).toFixed(2)}%</p>
            <p style="font-size: 0.9em; color: var(--text-secondary); margin-top: 5px;"><em>Las probabilidades del modelo no están calibradas y no representan certeza estadística sobre una persona.</em></p>
        </div>
        <h4>Distribución de Probabilidades</h4>
    `;
    
    const probs = result.probabilities;
    const order = result.class_order;
    
    order.forEach(cls => {
        const val = probs[cls];
        const percent = (val * 100).toFixed(2);
        const isWinner = cls === result.predicted_class;
        
        html += `
            <div class="prob-bar-container">
                <div class="prob-label">
                    <span>${cls}</span>
                    <span>${percent}%</span>
                </div>
                <div class="prob-track">
                    <div class="prob-fill ${isWinner ? 'winner' : ''}" style="width: ${percent}%;"></div>
                </div>
            </div>
        `;
    });
    
    html += `
        <div style="margin-top: 20px; font-size: 12px; color: var(--text-secondary);">
            <p>Tiempo de inferencia: ${result.inference_time_ms.toFixed(2)} ms</p>
            <p>Preprocesamiento aplicado: VGG16 preprocess_input</p>
        </div>
    `;
    
    container.innerHTML = html;
    showElement("inference-results");
}
