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
        <div class="table-wrapper">
            <table class="metrics-table summary-table">
                <thead>
                    <tr>
                        <th>Dataset</th>
                        <th>F1 Macro</th>
                        <th>Balanced Accuracy</th>
                        <th>Recall mínimo</th>
                    </tr>
                </thead>
                <tbody>
                    <tr>
                        <td>${dataset || "Validation"}</td>
                        <td><strong class="metric-value highlight">${metrics.f1_macro ? formatNumber(metrics.f1_macro.value) : "N/A"}</strong></td>
                        <td>${metrics.balanced_accuracy ? formatNumber(metrics.balanced_accuracy.value) : "N/A"}</td>
                        <td>${metrics.recall_min ? formatNumber(metrics.recall_min.value) : "N/A"}</td>
                    </tr>
                </tbody>
            </table>
        </div>
    `;
    
    // Si hay class_metrics
    if (metrics.class_metrics && metrics.class_metrics.value) {
        html += `
            <div class="table-wrapper">
                <table class="metrics-table">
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
