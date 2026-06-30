"""
Dependency injection for FastAPI routes.
"""

from fastapi import HTTPException, status
from backend.services.pipeline_service import PipelineService
from backend.services.report_service import ReportService
from backend.models import JobStore


def get_pipeline_service() -> PipelineService:
    """Returns the singleton instance of the PipelineService."""
    return PipelineService.get_instance()


def get_report_service() -> ReportService:
    """Returns the ReportService."""
    return ReportService()


def verify_job_exists(job_id: str):
    """Dependency to check if a job exists."""
    job = JobStore.get_job(job_id)
    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Job ID not found"
        )
    return job
