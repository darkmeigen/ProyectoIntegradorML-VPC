let API_BASE = "/api";
if (window.location.protocol === 'file:' || (window.location.hostname === '127.0.0.1' && window.location.port !== '8080') || (window.location.hostname === 'localhost' && window.location.port !== '8080')) {
    API_BASE = "http://127.0.0.1:8000/api";
}

async function checkHealth() {
    try {
        const response = await fetch(`${API_BASE}/health`);
        const data = await response.json();
        return data;
    } catch (error) {
        console.error("Health check failed", error);
        return null;
    }
}

async function getModels() {
    try {
        const response = await fetch(`${API_BASE}/models/`);
        const data = await response.json();
        return data;
    } catch (error) {
        console.error("Failed to fetch models", error);
        return null;
    }
}

async function getModelDetails(modelId) {
    try {
        const response = await fetch(`${API_BASE}/models/${modelId}`);
        const data = await response.json();
        return data;
    } catch (error) {
        console.error(`Failed to fetch details for ${modelId}`, error);
        return null;
    }
}

async function getVisionPipeline() {
    try {
        const response = await fetch(`${API_BASE}/vision/pipeline`);
        const data = await response.json();
        return data;
    } catch (error) {
        console.error("Failed to fetch vision pipeline", error);
        return null;
    }
}

async function predictImage(modelId, file) {
    const formData = new FormData();
    formData.append("model_id", modelId);
    formData.append("image", file);

    try {
        const response = await fetch(`${API_BASE}/predict/${modelId}`, {
            method: "POST",
            body: formData
        });
        const data = await response.json();
        if (!response.ok) {
            throw new Error(data.detail || "Error en la predicción");
        }
        return data;
    } catch (error) {
        throw error;
    }
}

async function detectFaceSamV2(file) {
    const formData = new FormData();
    formData.append("image", file);

    try {
        const response = await fetch(`${API_BASE}/predict/sam_v2_face_crop/detect-face`, {
            method: "POST",
            body: formData
        });
        const data = await response.json();
        if (!response.ok) {
            throw new Error(data.detail || "Error al detectar rostro");
        }
        return data;
    } catch (error) {
        throw error;
    }
}

async function predictSamV2(cropToken) {
    try {
        const response = await fetch(`${API_BASE}/predict/sam_v2_face_crop/predict`, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ crop_token: cropToken })
        });
        const data = await response.json();
        if (!response.ok) {
            throw new Error(data.detail || "Error en la inferencia");
        }
        return data;
    } catch (error) {
        throw error;
    }
}
