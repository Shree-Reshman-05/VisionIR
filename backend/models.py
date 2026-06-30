"""
Data models and state tracking for background MLOps jobs.
"""

from datetime import datetime
from typing import Dict, Any, Optional
from dataclasses import dataclass, field


@dataclass
class InferenceJob:
    """Tracks the state of a VisionIR inference pipeline execution."""

    job_id: str
    file_id: str
    file_path: str
    status: str = "pending"  # pending, processing, completed, failed
    created_at: datetime = field(default_factory=datetime.utcnow)
    completed_at: Optional[datetime] = None
    results: Dict[str, Any] = field(default_factory=dict)
    error_message: Optional[str] = None


class JobStore:
    """In-memory store for tracking jobs (use Redis/DB in multi-worker production)."""

    _jobs: Dict[str, InferenceJob] = {}

    @classmethod
    def create_job(cls, job_id: str, file_id: str, file_path: str) -> InferenceJob:
        job = InferenceJob(job_id=job_id, file_id=file_id, file_path=file_path)
        cls._jobs[job_id] = job
        return job

    @classmethod
    def get_job(cls, job_id: str) -> Optional[InferenceJob]:
        return cls._jobs.get(job_id)

    @classmethod
    def update_job(
        cls, job_id: str, status: str, results: Dict = None, error: str = None
    ) -> None:
        if job_id in cls._jobs:
            cls._jobs[job_id].status = status
            if results is not None:
                cls._jobs[job_id].results = results
            if error is not None:
                cls._jobs[job_id].error_message = error
            if status in ["completed", "failed"]:
                cls._jobs[job_id].completed_at = datetime.utcnow()
