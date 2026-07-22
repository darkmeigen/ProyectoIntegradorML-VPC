async function loadClusteringView() {
    const container = document.getElementById("clustering-container");
    container.innerHTML = `<div class="spinner"></div><p>Cargando notebook original...</p>`;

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
                    <li><strong>Dataset:</strong> ${summary.dataset}</li>
                    <li><strong>Algoritmo:</strong> ${summary.algorithm}</li>
                    <li><strong>Clusters:</strong> ${summary.n_clusters}</li>
                    <li><strong>Métricas:</strong> ${summary.metrics}</li>
                    <li><strong>Total de celdas:</strong> ${summary.total_cells}</li>
                </ul>
                <p class="text-secondary" style="font-size: 0.85em; margin-top: 10px;">Notebook original: ${summary.notebook_name} (SHA-256: ${summary.sha256})</p>
            </div>
            
            <div class="notebook-cells">
        `;

        cells.forEach(cell => {
            if (cell.cell_type === "markdown") {
                html += `<div class="notebook-markdown">${cell.source}</div>`;
            } else if (cell.cell_type === "code") {
                html += `
                    <div class="notebook-code-cell">
                        <details class="code-details">
                            <summary>Ver código original</summary>
                            <pre><code class="language-python">${escapeHtml(cell.source)}</code></pre>
                        </details>
                `;
                
                if (cell.outputs && cell.outputs.length > 0) {
                    html += `<div class="notebook-outputs">`;
                    cell.outputs.forEach(out => {
                        if (out.output_type === "stream") {
                            html += `<pre class="output-stream">${escapeHtml(out.text)}</pre>`;
                        } else if (out.output_type === "execute_result" || out.output_type === "display_data") {
                            if (out["text/html"]) {
                                html += `<div class="output-html">${out["text/html"]}</div>`;
                            } else if (out.html_file) {
                                html += `<iframe class="output-iframe" src="/api/clustering/${out.html_file}" style="width:100%; border:none; min-height: 300px;"></iframe>`;
                            } else if (out.png_file) {
                                html += `<div class="output-image"><img src="/api/clustering/${out.png_file}" alt="Gráfica"></div>`;
                            } else if (out["text/plain"]) {
                                html += `<pre class="output-plain">${escapeHtml(out["text/plain"])}</pre>`;
                            }
                        } else if (out.output_type === "error") {
                            html += `
                                <div class="output-error">
                                    <strong>${escapeHtml(out.ename)}:</strong> ${escapeHtml(out.evalue)}
                                    <details>
                                        <summary>Traceback</summary>
                                        <pre>${escapeHtml(out.traceback.join('\\n'))}</pre>
                                    </details>
                                </div>
                            `;
                        }
                    });
                    html += `</div>`;
                }
                html += `</div>`;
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
