// vision.js

async function renderVisionPipeline() {
    const container = document.getElementById("vision-pipeline-container");
    const data = await getVisionPipeline();
    
    if (!data) {
        container.innerHTML = "<p>Error al cargar la información del pipeline.</p>";
        return;
    }
    
    let html = `
        <div class="metrics-grid">
            <div class="metric-item">
                <span class="metric-label">Total Imágenes</span>
                <span class="metric-value">${data.dataset_info.total_images}</span>
            </div>
            <div class="metric-item">
                <span class="metric-label">Entrenamiento</span>
                <span class="metric-value">${data.dataset_info.train}</span>
            </div>
            <div class="metric-item">
                <span class="metric-label">Validación</span>
                <span class="metric-value">${data.dataset_info.validation}</span>
            </div>
            <div class="metric-item">
                <span class="metric-label">Prueba (Test)</span>
                <span class="metric-value">${data.dataset_info.test}</span>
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
}
