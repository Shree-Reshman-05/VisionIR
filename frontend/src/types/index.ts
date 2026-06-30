export interface UploadResponse {
  file_id: string;
  filename: string;
  message: string;
  file_type: string;
}

export interface JobResponse {
  job_id: string;
  status: string;
  message: string;
}

export interface MetricResult {
  psnr?: number;
  ssim?: number;
  fid?: number;
  lpips?: number;
}

export interface SemanticConsistencyResult {
  object_preservation?: number;
  hallucination_rate?: number;
}

export interface DetectionResult {
  modality: string;
  counts: Record<string, number>;
}

export interface PipelineInferenceResponse {
  job_id: string;
  status: 'pending' | 'processing' | 'completed' | 'failed';
  detection_results?: DetectionResult[];
  semantic_consistency?: SemanticConsistencyResult;
  evaluation_metrics?: MetricResult;
  output_paths: Record<string, string>;
  errors: Record<string, string>;
}