import { useEffect, useState } from 'react';
import { useSearchParams, useNavigate } from 'react-router-dom';
import { motion } from 'framer-motion';
import { Activity, Loader2, CheckCircle, Database } from 'lucide-react';
import { apiService } from '@/services/api';
import Layout from '@/components/layout/Layout';

export default function ProgressPage() {
  const [searchParams] = useSearchParams();
  const jobId = searchParams.get('job_id');
  const navigate = useNavigate();
  const [status, setStatus] = useState('processing');
  
  useEffect(() => {
    if (!jobId) return;
    
    // Poll the backend every 2 seconds
    const interval = setInterval(() => {
      apiService.getJobStatus(jobId).then((res) => {
        setStatus(res.status);
        if (res.status === 'completed') {
          clearInterval(interval);
          setTimeout(() => navigate(`/results?job_id=${jobId}`), 1000);
        } else if (res.status === 'failed') {
          clearInterval(interval);
        }
      }).catch(console.error);
    }, 2000);
    
    return () => clearInterval(interval);
  }, [jobId, navigate]);

  if (!jobId) {
    return (
      <Layout>
        <div className="flex flex-col items-center justify-center h-[70vh]">
          <Database className="w-16 h-16 text-gray-700 mb-4" />
          <h2 className="text-2xl font-bold text-gray-300">No Job in Progress</h2>
          <p className="text-gray-500 mt-2">Upload a file to start the analysis pipeline.</p>
        </div>
      </Layout>
    );
  }

  return (
    <Layout>
      <div className="flex flex-col items-center justify-center h-[70vh] max-w-2xl mx-auto text-center">
        <motion.div 
          initial={{ scale: 0.8, opacity: 0 }} 
          animate={{ scale: 1, opacity: 1 }}
          className="bg-surface/80 border border-gray-800 shadow-glass p-12 rounded-3xl w-full relative overflow-hidden"
        >
          {/* Animated Background Gradient */}
          <div className="absolute inset-0 bg-gradient-to-r from-primary/5 via-accent/5 to-purple-500/5 animate-pulse pointer-events-none"></div>

          {status === 'processing' || status === 'pending' ? (
            <>
              <motion.div 
                animate={{ rotate: 360 }} 
                transition={{ duration: 2, repeat: Infinity, ease: "linear" }}
                className="inline-block mb-6"
              >
                <div className="w-20 h-20 border-4 border-gray-800 border-t-primary rounded-full"></div>
              </motion.div>
              <h2 className="text-3xl font-bold text-white mb-2">Analyzing Imagery</h2>
              <p className="text-gray-400 mb-8">
                VisionIR is running the ML pipeline. This involves Enhancement, Segmentation, Colorization, and Validation.
              </p>
              
              <div className="space-y-4 text-left bg-background/50 p-6 rounded-2xl border border-gray-800">
                <div className="flex items-center gap-3 text-primary">
                  <Loader2 className="w-5 h-5 animate-spin" />
                  <span className="font-medium">Executing Tensor Computations...</span>
                </div>
                <div className="flex items-center gap-3 text-gray-500">
                  <div className="w-5 h-5 rounded-full border-2 border-gray-700"></div>
                  <span>Semantic Consistency Check</span>
                </div>
                <div className="flex items-center gap-3 text-gray-500">
                  <div className="w-5 h-5 rounded-full border-2 border-gray-700"></div>
                  <span>Generating Final Artifacts</span>
                </div>
              </div>
            </>
          ) : status === 'completed' ? (
            <motion.div initial={{ scale: 0.9, opacity: 0 }} animate={{ scale: 1, opacity: 1 }}>
              <CheckCircle className="w-24 h-24 text-accent mx-auto mb-6" />
              <h2 className="text-3xl font-bold text-white mb-2">Pipeline Complete!</h2>
              <p className="text-gray-400">Redirecting to analysis dashboard...</p>
            </motion.div>
          ) : (
            <div className="text-red-400">
              <Activity className="w-24 h-24 mx-auto mb-6 opacity-50" />
              <h2 className="text-3xl font-bold mb-2">Pipeline Failed</h2>
              <p>Check the backend logs for details.</p>
            </div>
          )}
        </motion.div>
      </div>
    </Layout>
  );
}
