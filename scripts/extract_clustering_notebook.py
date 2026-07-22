import json
import hashlib
from pathlib import Path
import nbformat

def compute_sha256(filepath):
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            sha256.update(chunk)
    return sha256.hexdigest()

def main():
    notebook_path = Path("Algoritmo_Clustering/clustering_analysis.ipynb")
    audit_dir = Path("deployment/webapp/audits/clustering")
    data_dir = Path("deployment/webapp/data/clustering")
    
    audit_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "figures").mkdir(exist_ok=True)
    (data_dir / "tables").mkdir(exist_ok=True)

    file_size = notebook_path.stat().st_size
    sha256_hash = compute_sha256(notebook_path)

    with open(notebook_path, "r", encoding="utf-8") as f:
        nb = nbformat.read(f, as_version=4)

    total_cells = len(nb.cells)
    markdown_cells = sum(1 for c in nb.cells if c.cell_type == "markdown")
    code_cells = sum(1 for c in nb.cells if c.cell_type == "code")
    
    outputs_saved = 0
    cells_data = []
    
    fig_idx = 0
    table_idx = 0
    
    for i, cell in enumerate(nb.cells):
        cell_info = {
            "cell_index": i,
            "cell_type": cell.cell_type,
            "source": cell.source,
            "execution_count": getattr(cell, "execution_count", None),
            "outputs": []
        }
        
        if cell.cell_type == "code":
            for out in cell.get("outputs", []):
                outputs_saved += 1
                out_info = {"output_type": out.output_type}
                
                if out.output_type == "stream":
                    out_info["name"] = out.name
                    out_info["text"] = out.text
                elif out.output_type in ("execute_result", "display_data"):
                    if "text/html" in out.data:
                        html_content = out.data["text/html"]
                        table_filename = f"table_{table_idx}.html"
                        with open(data_dir / "tables" / table_filename, "w", encoding="utf-8") as tf:
                            tf.write(html_content)
                        out_info["html_file"] = f"tables/{table_filename}"
                        out_info["text/html"] = html_content
                        table_idx += 1
                        
                    if "image/png" in out.data:
                        import base64
                        png_data = base64.b64decode(out.data["image/png"])
                        fig_filename = f"figure_{fig_idx}.png"
                        with open(data_dir / "figures" / fig_filename, "wb") as pf:
                            pf.write(png_data)
                        out_info["png_file"] = f"figures/{fig_filename}"
                        fig_idx += 1
                        
                    if "text/plain" in out.data:
                        out_info["text/plain"] = out.data["text/plain"]
                        
                elif out.output_type == "error":
                    out_info["ename"] = out.ename
                    out_info["evalue"] = out.evalue
                    out_info["traceback"] = out.traceback
                
                cell_info["outputs"].append(out_info)
                
        cells_data.append(cell_info)

    audit_info = {
        "sha256": sha256_hash,
        "size_bytes": file_size,
        "total_cells": total_cells,
        "markdown_cells": markdown_cells,
        "code_cells": code_cells,
        "outputs_saved": outputs_saved,
        "kernel_name": nb.metadata.get("kernelspec", {}).get("name", "Unknown"),
        "kernel_display_name": nb.metadata.get("kernelspec", {}).get("display_name", "Unknown"),
        "metadata": dict(nb.metadata)
    }

    with open(audit_dir / "notebook_original_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit_info, f, indent=4)
        
    manifest = {
        "notebook_name": "clustering_analysis.ipynb",
        "sha256": sha256_hash,
        "total_cells": total_cells,
        "dataset": "No disponible en el notebook original.",
        "algorithm": "No disponible en el notebook original.",
        "n_clusters": "No disponible en el notebook original.",
        "metrics": "No disponible en el notebook original.",
        "status": "extracted_literally",
        "has_outputs": outputs_saved > 0
    }
    
    with open(data_dir / "notebook_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=4)
        
    with open(data_dir / "cells.json", "w", encoding="utf-8") as f:
        json.dump(cells_data, f, indent=4)

if __name__ == "__main__":
    main()
