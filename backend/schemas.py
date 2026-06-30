"""
Pydantic schemas for request/response validation.
"""

from pydantic import BaseModel
from typing import Dict, Optional, List


class HealthResponse(BaseModel):
    status: str
    gpu_available: bool
    gpu_count: int
    version: str


class UploadResponse(BaseModel):
    file_id: str
    filename: str
    message: str
    file_type: str


class JobResponse(BaseModel):
    job_id: str
    status: str
    message: str


class MetricResult(BaseModel):
    psnr: Optional[float] = None
    ssim: Optional[float] = None
    fid: Optional[float] = None
    lpips: Optional[float] = None


class SemanticConsistencyResult(BaseModel):
    object_preservation: Optional[float] = None
    hallucination_rate: Optional[float] = None


class DetectionResult(BaseModel):
    modality: str
    counts: Dict[str, int]


class PipelineInferenceResponse(BaseModel):
    job_id: str
    status: str
    detection_results: Optional[List[DetectionResult]] = None
    semantic_consistency: Optional[SemanticConsistencyResult] = None
    evaluation_metrics: Optional[MetricResult] = None
    output_paths: Dict[str, str] = {}
    errors: Dict[str, str] = {}
