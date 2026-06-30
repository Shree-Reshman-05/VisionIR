"""
FastAPI Application Bootstrap and Router Configuration.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.config import settings
from backend.middleware import TimingAndLoggingMiddleware

# Import Routers
from backend.routes import health, upload, inference, reports


def create_app() -> FastAPI:
    """Factory function to configure and return the FastAPI application."""

    app = FastAPI(
        title=settings.app_name,
        version=settings.version,
        description="VisionIR: Semantic-Guided AI Framework for Infrared Satellite Image Processing",
    )

    # 1. CORS Configuration
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # 2. Custom Middleware
    app.add_middleware(TimingAndLoggingMiddleware)

    # 3. Register Route Modules
    app.include_router(health.router)
    app.include_router(upload.router)
    app.include_router(inference.router)
    app.include_router(reports.router)

    return app


app = create_app()
