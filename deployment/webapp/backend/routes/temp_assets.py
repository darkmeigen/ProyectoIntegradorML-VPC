from fastapi import APIRouter, HTTPException, Response
from services.temp_assets_service import temp_assets

router = APIRouter(prefix="/temp-assets", tags=["assets"])

@router.get("/{token}")
async def get_temp_asset(token: str):
    data, content_type = temp_assets.get_asset(token)
    if not data:
        raise HTTPException(status_code=404, detail="Token expirado o inválido")
        
    return Response(content=data, media_type=content_type, headers={
        "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
        "Pragma": "no-cache",
        "Expires": "0"
    })

@router.delete("/{token}")
async def delete_temp_asset(token: str):
    success = temp_assets.remove_asset(token)
    return {"success": success}
