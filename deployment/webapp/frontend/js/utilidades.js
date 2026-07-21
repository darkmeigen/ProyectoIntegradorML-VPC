// utilidades.js

function formatNumber(num) {
    if (num === null || num === undefined) return "No disponible";
    return Number(num).toFixed(4);
}

function showElement(id) {
    const el = document.getElementById(id);
    if (el) el.classList.remove('hidden');
}

function hideElement(id) {
    const el = document.getElementById(id);
    if (el) el.classList.add('hidden');
}

function renderMetricsTable(metrics, dataset) {
    if (!metrics) return "<p>Métricas no disponibles.</p>";
    
    let html = `
        <div class="metrics-grid">
            <div class="metric-item">
                <span class="metric-label">Dataset</span>
                <span class="metric-value">${dataset || "Validation"}</span>
            </div>
            <div class="metric-item">
                <span class="metric-label">F1 Macro</span>
                <span class="metric-value highlight">${metrics.f1_macro ? formatNumber(metrics.f1_macro.value) : "N/A"}</span>
            </div>
            <div class="metric-item">
                <span class="metric-label">Balanced Accuracy</span>
                <span class="metric-value">${metrics.balanced_accuracy ? formatNumber(metrics.balanced_accuracy.value) : "N/A"}</span>
            </div>
            <div class="metric-item">
                <span class="metric-label">Minimum Recall</span>
                <span class="metric-value">${metrics.recall_min ? formatNumber(metrics.recall_min.value) : "N/A"}</span>
            </div>
        </div>
    `;
    
    // Si hay class_metrics
    if (metrics.class_metrics && metrics.class_metrics.value) {
        html += `
            <div class="table-wrapper">
                <table>
                    <thead>
                        <tr>
                            <th>Clase</th>
                            <th>Precision</th>
                            <th>Recall</th>
                            <th>F1-Score</th>
                            <th>Soporte</th>
                        </tr>
                    </thead>
                    <tbody>
        `;
        
        for (const [className, clsMetrics] of Object.entries(metrics.class_metrics.value)) {
            if (typeof clsMetrics === 'object') {
                html += `
                    <tr>
                        <td>${className}</td>
                        <td>${formatNumber(clsMetrics.precision)}</td>
                        <td>${formatNumber(clsMetrics.recall)}</td>
                        <td>${formatNumber(clsMetrics.f1_score || clsMetrics['f1-score'])}</td>
                        <td>${clsMetrics.support}</td>
                    </tr>
                `;
            }
        }
        
        html += `</tbody></table></div>`;
    }
    
    return html;
}
