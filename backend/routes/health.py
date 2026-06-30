"""
Health and System Status API.
"""

import torch
from fastapi import APIRouter
from backend.schemas import HealthResponse
from backend.config import settings

router = APIRouter(prefix="/health", tags=["System Health"])


@router.get("/", response_model=HealthResponse)
async def check_health():
    """Checks API health and GPU accelerator availability."""
    gpu_available = torch.cuda.is_available()
    gpu_count = torch.cuda.device_count() if gpu_available else 0

    return HealthResponse(
        status="healthy",
        gpu_available=gpu_available,
        gpu_count=gpu_count,
        version=settings.version,
    )
