"""
File Upload API for standard images and geospatial data.
"""

from fastapi import APIRouter, UploadFile, File, HTTPException
from backend.schemas import UploadResponse
from backend.utils import generate_id, save_upload_file
import os

router = APIRouter(prefix="/upload", tags=["Data Ingestion"])


@router.post("/image", response_model=UploadResponse)
async def upload_image(file: UploadFile = File(...)):
    """Upload standard infrared images (PNG, JPG, TIFF)."""
    allowed_ext = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
    ext = os.path.splitext(file.filename)[1].lower()

    if ext not in allowed_ext:
        raise HTTPException(
            status_code=400, detail="Invalid file extension for standard image."
        )

    file_id = generate_id()
    await save_upload_file(file, file_id)

    return UploadResponse(
        file_id=file_id,
        filename=file.filename,
        message="Image uploaded successfully.",
        file_type="image",
    )


@router.post("/geotiff", response_model=UploadResponse)
async def upload_geotiff(file: UploadFile = File(...)):
    """Upload GeoTIFF spatial data."""
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in {".tif", ".tiff"}:
        raise HTTPException(
            status_code=400, detail="GeoTIFF must be a .tif or .tiff file."
        )

    file_id = generate_id()
    await save_upload_file(file, file_id)

    return UploadResponse(
        file_id=file_id,
        filename=file.filename,
        message="GeoTIFF uploaded successfully.",
        file_type="geotiff",
    )
