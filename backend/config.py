"""
Backend configuration management using Pydantic BaseSettings.
"""

import os
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """FastAPI Application Settings."""

    # Application details
    app_name: str = "VisionIR Backend API"
    version: str = "1.0.0"
    debug: bool = False

    # Storage Directories
    upload_dir: str = os.path.join("data", "uploads")
    output_dir: str = os.path.join("data", "outputs")
    reports_dir: str = os.path.join("data", "reports")

    # VisionIR Config
    visionir_config_path: str = os.path.join("configs", "main_config.yaml")

    # Server configuration
    host: str = "0.0.0.0"
    port: int = 8000

    # CORS
    allowed_origins: list = ["*"]

    class Config:
        env_file = ".env"


# Global settings instance
settings = Settings()

# Ensure directories exist
os.makedirs(settings.upload_dir, exist_ok=True)
os.makedirs(settings.output_dir, exist_ok=True)
os.makedirs(settings.reports_dir, exist_ok=True)
