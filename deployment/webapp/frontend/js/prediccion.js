let currentModelId = null;
let currentFile = null;
let isSamV2Mode = false;
let currentCropToken = null;

function openInference(modelId, modelName) {
    isSamV2Mode = false;
    currentCropToken = null;
    currentModelId = modelId;
    document.getElementById("modal-model-name").textContent = modelName;
    
    // Reseteamos el modal
    clearImage();
    hideElement("inference-loading");
    hideElement("inference-error");
    hideElement("inference-results");
    
    const btnClassify = document.getElementById("btn-classify");
    btnClassify.textContent = "Clasificar imagen";
    btnClassify.className = "btn btn-primary";
    
    showElement("inference-modal");
}

function openInferenceSamV2(modelId, modelName) {
    isSamV2Mode = true;
    currentCropToken = null;
    currentModelId = modelId;
    document.getElementById("modal-model-name").textContent = modelName;
    
    clearImage();
    hideElement("inference-loading");
    hideElement("inference-error");
    hideElement("inference-results");
    
    const btnClassify = document.getElementById("btn-classify");
    btnClassify.textContent = "Detectar y Recortar Rostro";
    btnClassify.className = "btn btn-primary";
    
    showElement("inference-modal");
}

function closeInference() {
    hideElement("inference-modal");
    currentModelId = null;
    isSamV2Mode = false;
    currentCropToken = null;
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
    currentCropToken = null;
    if (isSamV2Mode) {
        btnClassify.textContent = "Detectar y Recortar Rostro";
    }
    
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
    currentCropToken = null;
    fileInput.value = "";
    imagePreview.src = "";
    
    // Cleanup generated overlays
    const wrapper = document.querySelector(".img-overlay-container");
    if (wrapper && imagePreview.parentNode === wrapper) {
        wrapper.parentNode.insertBefore(imagePreview, wrapper);
        wrapper.remove();
    }
    const thumbnail = document.getElementById("crop-thumbnail");
    if (thumbnail) {
        thumbnail.remove();
    }
    
    if (isSamV2Mode) {
        btnClassify.textContent = "Detectar y Recortar Rostro";
    } else {
        btnClassify.textContent = "Clasificar imagen";
    }
    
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
        if (isSamV2Mode) {
            if (!currentCropToken) {
                // Paso 1: Detectar rostro
                document.querySelector("#inference-loading p").textContent = "Analizando rostro...";
                const detectResult = await detectFaceSamV2(currentFile);
                currentCropToken = detectResult.crop_token;
                
                // Actualizar UI con el bounding box y el recorte
                const box = detectResult.face_detection.bounding_box;
                const natWidth = detectResult.face_detection.dimensions.width;
                const natHeight = detectResult.face_detection.dimensions.height; // Wait, dimensions is the crop dimensions!
                // We don't have original dimensions from backend. Let's get them from the image.
                const scaleX = imagePreview.width / imagePreview.naturalWidth;
                const scaleY = imagePreview.height / imagePreview.naturalHeight;
                
                const overlay = document.createElement("div");
                overlay.className = "face-bbox-overlay";
                overlay.style.position = "absolute";
                overlay.style.border = "3px solid var(--action-primary, #0d6efd)";
                overlay.style.boxShadow = "0 0 0 9999px rgba(0, 0, 0, 0.5)"; // Darken outside
                overlay.style.left = `${box.x * scaleX}px`;
                overlay.style.top = `${box.y * scaleY}px`;
                overlay.style.width = `${box.width * scaleX}px`;
                overlay.style.height = `${box.height * scaleY}px`;
                
                // Ensure preview container is relative and add overlay
                const imgContainer = document.createElement("div");
                imgContainer.className = "img-overlay-container";
                imgContainer.style.position = "relative";
                imgContainer.style.display = "inline-block";
                imgContainer.style.overflow = "hidden"; // To contain the box shadow
                imgContainer.style.borderRadius = "8px";
                
                imagePreview.parentNode.insertBefore(imgContainer, imagePreview);
                imgContainer.appendChild(imagePreview);
                imgContainer.appendChild(overlay);

                // Also show the crop preview as a small thumbnail!
                const cropImg = document.createElement("img");
                cropImg.src = `${API_BASE}/temp-assets/${currentCropToken}`;
                cropImg.style.width = "80px";
                cropImg.style.height = "80px";
                cropImg.style.borderRadius = "8px";
                const cropInfo = document.createElement("div");
                cropInfo.style.marginTop = "10px";
                cropInfo.style.fontSize = "0.9em";
                cropInfo.innerHTML = `
                    <p><strong>Confianza MTCNN:</strong> ${(detectResult.face_detection.confidence * 100).toFixed(2)}%</p>
                    <p><strong>Margen aplicado:</strong> ${(detectResult.face_detection.margin * 100)}%</p>
                    <p><strong>Padding:</strong> ${detectResult.face_detection.padding_mode}</p>
                `;
                
                const thumbContainer = document.createElement("div");
                thumbContainer.id = "crop-thumbnail";
                thumbContainer.style.display = "flex";
                thumbContainer.style.flexDirection = "column";
                thumbContainer.style.alignItems = "center";
                thumbContainer.style.marginTop = "15px";
                
                thumbContainer.appendChild(cropImg);
                thumbContainer.appendChild(cropInfo);
                
                imgContainer.parentNode.insertBefore(thumbContainer, imgContainer.nextSibling);
                
                btnClassify.textContent = "Clasificar recorte";
                
                const timeStr = Number(detectResult.inference_time_ms || 0).toFixed(2);
                document.getElementById("inference-error").className = "alert alert-success";
                document.getElementById("inference-error").innerHTML = `<p><strong>Exactamente 1 rostro detectado</strong> en ${timeStr} ms. Confirma para clasificar el recorte cuadrado exacto mostrado arriba.</p>`;
                showElement("inference-error");
            } else {
                // Paso 2: Clasificar
                document.getElementById("inference-error").className = "alert alert-info";
                showElement("inference-error");
                document.getElementById("inference-error").innerHTML = `<p>Enviando token de recorte seguro...</p>`;
                document.querySelector("#inference-loading p").textContent = "Clasificando el recorte...";
                
                const result = await predictSamV2(currentCropToken);
                renderResults(result);
                
                // El token se usó y se invalidó
                currentCropToken = null;
                btnClassify.disabled = true; // Ya no se puede volver a clasificar sin subir de nuevo
            }
        } else {
            // Modelo Clásico o SAM v1
            document.querySelector("#inference-loading p").textContent = "Procesando imagen...";
            const result = await predictImage(currentModelId, currentFile);
            renderResults(result);
        }
    } catch (error) {
        document.getElementById("inference-error").className = "alert alert-error";
        let msg = error.message;
        
        // Translate known backend error texts or generic JS errors
        if (msg.includes("Invalid image file") || msg.includes("Invalid file type")) {
            msg = "Archivo inválido o imagen corrupta.";
        } else if (msg.includes("too large")) {
            msg = "El archivo supera los 5 MB.";
        } else if (msg.includes("No se detect") || msg.includes("No face detected")) {
            msg = "Ningún rostro detectado en la imagen.";
        } else if (msg.includes("Múltiples") || msg.includes("Expected 1 face")) {
            msg = "Se detectaron varios rostros. Para esta prueba usa una imagen con una sola persona visible, o recorta la foto antes de subirla.";
        } else if (msg.includes("insuficiente") || msg.includes("too small")) {
            msg = "Rostro demasiado pequeño.";
        } else if (msg.includes("Bounding box") || msg.includes("bounds")) {
            msg = "Bounding box inválido.";
        } else if (msg.includes("padding") || msg.includes("reflect")) {
            msg = "Error de padding.";
        } else if (msg.includes("expir") || msg.includes("Token not found")) {
            msg = "El token ha expirado o es inválido. Por favor vuelve a detectar el rostro.";
        } else if (msg.includes("not available") || msg.includes("not loaded")) {
            msg = "El modelo no está cargado o la inferencia no está habilitada.";
        } else {
            msg = "Error de inferencia: " + msg;
        }

        showError(msg);
        
        // Si falló algo en el v2, permitimos volver a intentar si tenemos archivo
        if (isSamV2Mode && !currentCropToken) {
            btnClassify.textContent = "Detectar y Recortar Rostro";
        }
    } finally {
        hideElement("inference-loading");
        if (!currentCropToken || !isSamV2Mode) {
            btnClassify.disabled = false;
        } else if (isSamV2Mode && currentCropToken) {
            btnClassify.disabled = false;
        }
        btnClear.disabled = false;
    }
});

function renderResults(result) {
    const container = document.getElementById("inference-results");
    if (typeof highlightNeuralOutput === "function") {
        highlightNeuralOutput(result.predicted_class);
    }
    
    const labelsEs = {
        "Afro-ecuadorians": "Afroecuatorianos",
        "European descendants": "Descendientes europeos",
        "Indigenous": "Indígenas",
        "Mestizos": "Mestizos"
    };
    
    let html = `
        <div style="margin-bottom: 20px;">
            <h3>Clase predicha: <span class="metric-value highlight">${labelsEs[result.predicted_class] || result.predicted_class}</span></h3>
            <p style="color: var(--text-secondary); font-size: 0.9em; margin-bottom: 10px;">Nombre técnico: ${result.predicted_class}</p>
        </div>
        <h4>Distribución de Probabilidades</h4>
    `;
    
    const probs = result.probabilities;
    const order = result.class_order || Object.keys(probs || {});
    
    order.forEach(cls => {
        const val = probs[cls];
        const percent = (val * 100).toFixed(2);
        const isWinner = cls === result.predicted_class;
        const displayName = labelsEs[cls] || cls;
        
        html += `
            <div class="prob-bar-container">
                <div class="prob-label">
                    <span>${displayName}</span>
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
        </div>
    `;
    
    container.innerHTML = html;
    showElement("inference-results");
}
