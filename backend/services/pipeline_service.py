"""
Service layer interacting with the core VisionIR Machine Learning pipeline.
"""

import asyncio

from src.pipeline.pipeline import VisionIR
from backend.config import settings
from backend.models import JobStore


class PipelineService:
    """Singleton service wrapping the core AI pipeline."""

    _instance = None
    _pipeline: VisionIR = None

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
            # Initialize pipeline (Models are loaded lazily or via explicit API call)
            cls._pipeline = VisionIR(config_path=settings.visionir_config_path)
        return cls._instance

    def get_pipeline(self) -> VisionIR:
        return self._pipeline

    async def execute_job_async(self, job_id: str, file_path: str):
        """Runs the PyTorch pipeline in a background thread to prevent event loop blocking."""
        JobStore.update_job(job_id, status="processing")

        try:
            # Run heavy ML inference in a separate thread
            result = await asyncio.to_thread(self._pipeline.process, file_path)

            if not result.is_successful:
                # Handled but contains errors
                JobStore.update_job(job_id, status="failed", error=str(result.errors))
                return

            # Format outputs for standard JSON return
            outputs = {
                "output_paths": result.output_paths,
                "consistency_metrics": result.consistency_metrics,
                "detection_results": result.detection_results,
                "evaluation_metrics": result.evaluation_metrics,
            }
            JobStore.update_job(job_id, status="completed", results=outputs)

        except Exception as e:
            JobStore.update_job(job_id, status="failed", error=str(e))
