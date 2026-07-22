from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from services.clustering_service import clustering_service

router = APIRouter(prefix="/clustering", tags=["clustering"])

@router.get("/summary")
async def get_summary():
    data = clustering_service.get_summary()
    if "error" in data:
        raise HTTPException(status_code=404, detail=data["error"])
    return data

@router.get("/cells")
async def get_cells():
    data = clustering_service.get_cells()
    if isinstance(data, dict) and "error" in data:
        raise HTTPException(status_code=404, detail=data["error"])
    return data

@router.get("/notebook-info")
async def get_notebook_info():
    data = clustering_service.get_notebook_info()
    if "error" in data:
        raise HTTPException(status_code=404, detail=data["error"])
    return data

@router.get("/figures")
async def list_figures():
    return clustering_service.list_figures()

@router.get("/tables")
async def list_tables():
    return clustering_service.list_tables()

@router.get("/figures/{filename}")
async def get_figure(filename: str):
    fig_path = clustering_service.get_figure_path(filename)
    if not fig_path.exists():
        raise HTTPException(status_code=404, detail="Figure not found")
    return FileResponse(str(fig_path))

@router.get("/tables/{filename}")
async def get_table(filename: str):
    table_path = clustering_service.get_table_path(filename)
    if not table_path.exists():
        raise HTTPException(status_code=404, detail="Table not found")
    return FileResponse(str(table_path))
