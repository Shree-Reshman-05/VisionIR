"""
Service layer for generating structured evaluation reports.
"""

from src.evaluation.report_generator import ReportGenerator
from backend.config import settings
from backend.models import JobStore


class ReportService:
    def __init__(self):
        self.generator = ReportGenerator(output_dir=settings.reports_dir)

    def generate_report_for_job(self, job_id: str) -> str:
        """Generates a Markdown/PDF/JSON report for a completed inference job."""
        job = JobStore.get_job(job_id)
        if not job or job.status != "completed":
            raise ValueError("Job not found or not completed successfully.")

        # Extract metrics
        data = {}
        data.update(job.results.get("consistency_metrics", {}))
        data.update(job.results.get("evaluation_metrics", {}))

        # Utilize the core VisionIR report generator
        paths = self.generator.generate_all(data)

        # Return path to Markdown for general web consumption
        return paths.get("Markdown", "")
