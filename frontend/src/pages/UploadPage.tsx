import { useState, useCallback } from 'react';
import { useDropzone } from 'react-dropzone';
import { UploadCloud, File, AlertCircle } from 'lucide-react';
import { useNavigate } from 'react-router-dom';
import { motion } from 'framer-motion';
import { apiService } from '@/services/api';
import Layout from '@/components/layout/Layout';

export default function UploadPage() {
  const [file, setFile] = useState<File | null>(null);
  const [isUploading, setIsUploading] = useState(false);
  const [error, setError] = useState('');
  const navigate = useNavigate();

  const onDrop = useCallback((acceptedFiles: File[]) => {
    if (acceptedFiles.length > 0) {
      setFile(acceptedFiles[0]);
      setError('');
    }
  }, []);

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: {
      'image/png': ['.png'],
      'image/jpeg': ['.jpg', '.jpeg'],
      'image/tiff': ['.tif', '.tiff']
    },
    maxFiles: 1
  });

  const handleUpload = async () => {
    if (!file) return;
    setIsUploading(true);
    setError('');

    try {
      const isGeoTIFF = file.name.toLowerCase().endsWith('.tif') || file.name.toLowerCase().endsWith('.tiff');
      
      // Step 1: Upload
      const uploadRes = isGeoTIFF 
        ? await apiService.uploadGeoTIFF(file)
        : await apiService.uploadImage(file);

      // Step 2: Trigger Inference Pipeline
      const jobRes = await apiService.runPipeline(uploadRes.file_id);
      
      // Step 3: Navigate to progress tracker
      navigate(`/progress?job_id=${jobRes.job_id}`);
      
    } catch (err: any) {
      setError(err.response?.data?.detail || 'Upload failed. Please try again.');
    } finally {
      setIsUploading(false);
    }
  };

  return (
    <Layout>
      <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} className="max-w-3xl mx-auto mt-10">
        <h1 className="text-3xl font-bold mb-2">Upload Infrared Data</h1>
        <p className="text-gray-400 mb-8">Upload standard IR imagery or GeoTIFFs to process through the VisionIR pipeline.</p>

        <div 
          {...getRootProps()} 
          className={`border-2 border-dashed rounded-2xl p-12 text-center cursor-pointer transition-colors duration-300 ease-in-out
            ${isDragActive ? 'border-primary bg-primary/5' : 'border-gray-700 hover:border-gray-500 bg-surface/50'}
            backdrop-blur-sm shadow-glass`}
        >
          <input {...getInputProps()} />
          <UploadCloud className={`w-16 h-16 mx-auto mb-4 ${isDragActive ? 'text-primary' : 'text-gray-500'}`} />
          <h3 className="text-xl font-semibold mb-2">Drag & Drop your file here</h3>
          <p className="text-sm text-gray-400">Supports PNG, JPG, TIF, TIFF</p>
        </div>

        {file && (
          <div className="mt-8 bg-surface/80 p-4 rounded-xl flex items-center justify-between shadow-glass border border-gray-800">
            <div className="flex items-center gap-4">
              <div className="bg-primary/10 p-3 rounded-lg"><File className="text-primary w-6 h-6" /></div>
              <div>
                <p className="font-medium">{file.name}</p>
                <p className="text-xs text-gray-400">{(file.size / (1024 * 1024)).toFixed(2)} MB</p>
              </div>
            </div>
            <button
              onClick={handleUpload}
              disabled={isUploading}
              className="bg-primary hover:bg-primary-dark text-white px-6 py-2 rounded-lg font-medium transition-colors disabled:opacity-50"
            >
              {isUploading ? 'Processing...' : 'Run Pipeline'}
            </button>
          </div>
        )}

        {error && (
          <div className="mt-4 p-4 bg-red-500/10 border border-red-500/20 text-red-400 rounded-xl flex items-center gap-3">
            <AlertCircle className="w-5 h-5" />
            <p>{error}</p>
          </div>
        )}
      </motion.div>
    </Layout>
  );
}