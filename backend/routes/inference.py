"""
Inference API for triggering jobs and retrieving outputs.
"""

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from fastapi.responses import FileResponse
import os

from backend.schemas import JobResponse, PipelineInferenceResponse
from backend.dependencies import get_pipeline_service, verify_job_exists
from backend.services.pipeline_service import PipelineService
from backend.models import JobStore, InferenceJob
from backend.config import settings

router = APIRouter(prefix="/inference", tags=["Inference Engine"])


@router.post("/run/{file_id}", response_model=JobResponse)
async def run_pipeline(
    file_id: str,
    background_tasks: BackgroundTasks,
    pipeline_service: PipelineService = Depends(get_pipeline_service),
):
    """
    Triggers the full VisionIR pipeline as a background task.
    Returns a Job ID for polling.
    """
    # Locate file
    file_path = None
    for ext in [".png", ".jpg", ".jpeg", ".tif", ".tiff"]:
        temp_path = os.path.join(settings.upload_dir, f"{file_id}{ext}")
        if os.path.exists(temp_path):
            file_path = temp_path
            break

    if not file_path:
        raise HTTPException(status_code=404, detail="Uploaded file not found.")

    job_id = f"job_{file_id}"
    JobStore.create_job(job_id=job_id, file_id=file_id, file_path=file_path)

    # Delegate heavy lifting to background
    background_tasks.add_task(pipeline_service.execute_job_async, job_id, file_path)

    return JobResponse(
        job_id=job_id,
        status="pending",
        message="Pipeline execution started in background.",
    )


@router.get("/status/{job_id}", response_model=PipelineInferenceResponse)
async def get_job_status(job: InferenceJob = Depends(verify_job_exists)):
    """Polls the execution status and returns metrics once completed."""
    return PipelineInferenceResponse(
        job_id=job.job_id,
        status=job.status,
        detection_results=(
            job.results.get("detection_results") if job.status == "completed" else None
        ),
        output_paths=job.results.get("output_paths", {}),
        errors={"message": job.error_message} if job.error_message else {},
    )


@router.get("/{job_id}/artifact/{artifact_type}")
async def get_artifact(
    job_id: str, artifact_type: str, job: InferenceJob = Depends(verify_job_exists)
):
    """
    Streams output artifact images.
    artifact_type can be: 'rgb_png', 'geotiff_rgb', 'mask_png', etc.
    """
    if job.status != "completed":
        raise HTTPException(status_code=400, detail="Job is not completed yet.")

    paths = job.results.get("output_paths", {})
    artifact_path = paths.get(artifact_type)

    if not artifact_path or not os.path.exists(artifact_path):
        raise HTTPException(
            status_code=404, detail=f"Artifact {artifact_type} not generated or found."
        )

    return FileResponse(
        artifact_path,
        media_type="image/png" if artifact_path.endswith("png") else "image/tiff",
    )
