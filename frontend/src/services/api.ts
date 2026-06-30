import axios from 'axios';
import { UploadResponse, JobResponse, PipelineInferenceResponse } from '@/types';

// Using Vite proxy to avoid CORS issues in dev
const apiClient = axios.create({
  baseURL: '/api',
  headers: {
    'Content-Type': 'application/json',
  },
});

export const apiService = {
  // Health
  checkHealth: async () => {
    const { data } = await apiClient.get('/health');
    return data;
  },

  // Upload
  uploadImage: async (file: File): Promise<UploadResponse> => {
    const formData = new FormData();
    formData.append('file', file);
    const { data } = await apiClient.post<UploadResponse>('/upload/image', formData, {
      headers: { 'Content-Type': 'multipart/form-data' },
    });
    return data;
  },

  uploadGeoTIFF: async (file: File): Promise<UploadResponse> => {
    const formData = new FormData();
    formData.append('file', file);
    const { data } = await apiClient.post<UploadResponse>('/upload/geotiff', formData, {
      headers: { 'Content-Type': 'multipart/form-data' },
    });
    return data;
  },

  // Pipeline execution
  runPipeline: async (fileId: string): Promise<JobResponse> => {
    const { data } = await apiClient.post<JobResponse>(`/inference/run/${fileId}`);
    return data;
  },

  getJobStatus: async (jobId: string): Promise<PipelineInferenceResponse> => {
    const { data } = await apiClient.get<PipelineInferenceResponse>(`/inference/status/${jobId}`);
    return data;
  },

  // Utility to generate image URLs directly to backend
  getArtifactUrl: (jobId: string, artifactType: string) => {
    return `/api/inference/${jobId}/artifact/${artifactType}`;
  },

  // Reports
  generateReport: async (jobId: string): Promise<JobResponse> => {
    const { data } = await apiClient.post<JobResponse>(`/reports/generate/${jobId}`);
    return data;
  },
};