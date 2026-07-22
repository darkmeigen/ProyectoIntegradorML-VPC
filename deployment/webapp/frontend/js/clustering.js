async function loadClusteringView() {
    const container = document.getElementById("clustering-container");
    container.innerHTML = `<div class="spinner"></div><p>Cargando análisis de clustering...</p>`;

    try {
        const [summaryRes, cellsRes] = await Promise.all([
            fetch(`${API_BASE}/clustering/summary`),
            fetch(`${API_BASE}/clustering/cells`)
        ]);

        if (!summaryRes.ok || !cellsRes.ok) {
            throw new Error("No se pudo cargar la información de clustering");
        }

        const summary = await summaryRes.json();
        const cells = await cellsRes.json();

        let html = `
            <div class="card" style="margin-bottom: 20px;">
                <h3>Información del Análisis</h3>
                <ul>
                    <li><strong>Dataset:</strong> ${escapeHtml(summary.dataset)}</li>
                    <li><strong>Algoritmo:</strong> ${escapeHtml(summary.algorithm)}</li>
                    <li><strong>Clusters:</strong> ${escapeHtml(String(summary.n_clusters))}</li>
                    <li><strong>Métricas:</strong> ${escapeHtml(summary.metrics)}</li>
                </ul>
                <p class="text-secondary" style="font-size: 0.85em; margin-top: 10px;">
                    Notebook original: ${escapeHtml(summary.notebook_name)} (SHA-256: ${escapeHtml(summary.sha256)})
                </p>
            </div>

            <div class="card" style="margin-bottom: 20px;">
                <h3>Qué hace este clustering</h3>
                <p>
                    El clustering toma las características LBP de las imágenes y busca grupos de muestras que se parecen entre sí numéricamente.
                    No predice una clase ni identifica etnia; solo agrupa por similitud entre vectores de características.
                </p>
                <p>
                    En este notebook se comparan K-Means y clustering jerárquico Ward con K = 4.
                    Las gráficas usan PCA para comprimir la matriz a dos ejes y poder ver los grupos en pantalla.
                </p>
                <p class="text-secondary" style="font-size: 0.9em;">
                    Una forma como (430, 164) significa 430 imágenes y 164 columnas en el CSV.
                    No todas son características: también hay columnas de metadata como image_id, clase, label y time_ms.
                    Las características LBP reales son 160; tras filtrar columnas numéricas, el notebook trabaja con una matriz de 430 muestras y 161 columnas numéricas.
                </p>
            </div>

            <div class="notebook-cells">
        `;

        cells.forEach(cell => {
            if (cell.cell_type === "markdown") {
                html += `<div class="notebook-markdown">${cell.source}</div>`;
                return;
            }

            if (cell.cell_type !== "code" || !cell.outputs || cell.outputs.length === 0) {
                return;
            }

            let cellHtml = "";
            cell.outputs.forEach(out => {
                if (out.output_type !== "execute_result" && out.output_type !== "display_data") {
                    return;
                }

                if (out["text/html"]) {
                    cellHtml += `<div class="output-html">${out["text/html"]}</div>`;
                } else if (out.html_file) {
                    cellHtml += `<iframe class="output-iframe" src="/api/clustering/${out.html_file}" style="width:100%; border:none; min-height: 300px;"></iframe>`;
                } else if (out.png_file) {
                    cellHtml += `<div class="output-image"><img src="/api/clustering/${out.png_file}" alt="Gráfica de clustering"></div>`;
                }
            });

            if (cellHtml) {
                html += `<div class="notebook-code-cell"><div class="notebook-outputs">${cellHtml}</div></div>`;
            }
        });

        html += `</div>`;
        container.innerHTML = html;
    } catch (error) {
        console.error(error);
        container.innerHTML = `<div class="alert alert-error">Error al cargar la sección de clustering. ${error.message}</div>`;
    }
}

function escapeHtml(unsafe) {
    if (!unsafe) return "";
    return unsafe
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#039;");
}
