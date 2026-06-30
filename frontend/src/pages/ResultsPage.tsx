import { useEffect, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid } from 'recharts';
import { CheckCircle, AlertTriangle, Download } from 'lucide-react';
import { motion } from 'framer-motion';

import { apiService } from '@/services/api';
import { PipelineInferenceResponse } from '@/types';
import Layout from '@/components/layout/Layout';
import ImageComparisonSlider from '@/components/ui/ImageComparisonSlider';

export default function ResultsPage() {
  const [searchParams] = useSearchParams();
  const jobId = searchParams.get('job_id');
  const [data, setData] = useState<PipelineInferenceResponse | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    if (jobId) {
      apiService.getJobStatus(jobId).then((res) => {
        setData(res);
        setLoading(false);
      }).catch(console.error);
    }
  }, [jobId]);

  if (!jobId) return <Layout><div className="text-gray-400">No Job ID provided. Please run a pipeline first.</div></Layout>;
  if (loading) return <Layout><div className="animate-pulse text-primary">Loading results...</div></Layout>;
  if (data?.status !== 'completed') return <Layout><div className="text-yellow-400">Pipeline is still processing...</div></Layout>;

  // Format detection data for Recharts
  const chartData = data.detection_results?.map(res => ({
    modality: res.modality,
    ...res.counts
  })) || [];

  return (
    <Layout>
      <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} className="space-y-8 pb-12">
        <div className="flex justify-between items-end border-b border-gray-800 pb-4">
          <div>
            <h1 className="text-3xl font-bold mb-2">Analysis Results</h1>
            <p className="text-gray-400">Job ID: <span className="font-mono text-xs">{jobId}</span></p>
          </div>
          <button 
            onClick={() => apiService.generateReport(jobId).then(() => alert('Report generating!'))}
            className="flex items-center gap-2 bg-surface hover:bg-gray-800 border border-gray-700 px-4 py-2 rounded-lg transition-colors"
          >
            <Download className="w-4 h-4" /> Download Report
          </button>
        </div>

        {/* Visual Inspection Section */}
        <section>
          <h2 className="text-xl font-semibold mb-4">Visual Comparison</h2>
          <ImageComparisonSlider 
            beforeImage={apiService.getArtifactUrl(jobId, 'raw_ir_png')}
            afterImage={apiService.getArtifactUrl(jobId, 'rgb_png')}
          />
        </section>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
          {/* Quality Metrics */}
          <section className="bg-surface/50 p-6 rounded-2xl border border-gray-800 shadow-glass">
            <h2 className="text-lg font-semibold mb-4">Image Fidelity (RGB)</h2>
            <div className="grid grid-cols-2 gap-4">
              {[
                { label: 'PSNR', value: data.evaluation_metrics?.psnr?.toFixed(2) || 'N/A', unit: 'dB' },
                { label: 'SSIM', value: data.evaluation_metrics?.ssim?.toFixed(4) || 'N/A', unit: '' },
                { label: 'FID', value: data.evaluation_metrics?.fid?.toFixed(2) || 'N/A', unit: '' },
                { label: 'LPIPS', value: data.evaluation_metrics?.lpips?.toFixed(4) || 'N/A', unit: '' },
              ].map((m, i) => (
                <div key={i} className="bg-background/50 p-4 rounded-xl border border-gray-800/50">
                  <p className="text-gray-400 text-sm mb-1">{m.label}</p>
                  <p className="text-2xl font-bold text-white">{m.value} <span className="text-sm font-normal text-gray-500">{m.unit}</span></p>
                </div>
              ))}
            </div>
          </section>

          {/* Semantic Consistency */}
          <section className="bg-surface/50 p-6 rounded-2xl border border-gray-800 shadow-glass">
            <h2 className="text-lg font-semibold mb-4">Semantic Consistency Engine</h2>
            <div className="space-y-4">
              <div className="flex items-center justify-between p-4 bg-background/50 rounded-xl border border-gray-800/50">
                <div className="flex items-center gap-3">
                  <CheckCircle className="text-accent w-6 h-6" />
                  <div>
                    <p className="font-medium text-white">Object Preservation</p>
                    <p className="text-xs text-gray-400">Target structures successfully rendered.</p>
                  </div>
                </div>
                <span className="text-2xl font-bold text-accent">
                  {data.semantic_consistency?.object_preservation?.toFixed(1)}%
                </span>
              </div>
              <div className="flex items-center justify-between p-4 bg-background/50 rounded-xl border border-gray-800/50">
                <div className="flex items-center gap-3">
                  <AlertTriangle className="text-yellow-500 w-6 h-6" />
                  <div>
                    <p className="font-medium text-white">Hallucination Rate</p>
                    <p className="text-xs text-gray-400">Artifacts not present in original mask.</p>
                  </div>
                </div>
                <span className="text-2xl font-bold text-yellow-500">
                  {data.semantic_consistency?.hallucination_rate?.toFixed(1)}%
                </span>
              </div>
            </div>
          </section>
        </div>

        {/* Detection Performance Chart */}
        <section className="bg-surface/50 p-6 rounded-2xl border border-gray-800 shadow-glass">
          <h2 className="text-lg font-semibold mb-6">Detection Enhancement Gain (YOLO)</h2>
          <div className="h-80 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData} margin={{ top: 20, right: 30, left: 20, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#333" vertical={false} />
                <XAxis dataKey="modality" stroke="#888" tick={{ fill: '#888' }} />
                <YAxis stroke="#888" tick={{ fill: '#888' }} />
                <Tooltip 
                  cursor={{ fill: 'rgba(255,255,255,0.05)' }}
                  contentStyle={{ backgroundColor: '#111827', borderColor: '#333', borderRadius: '8px' }}
                />
                {/* Dynamically generating bars based on available keys could go here. Hardcoded for common ISRO demo classes */}
                <Bar dataKey="Building" fill="#3B82F6" radius={[4, 4, 0, 0]} />
                <Bar dataKey="Road" fill="#10B981" radius={[4, 4, 0, 0]} />
                <Bar dataKey="Vehicle" fill="#F59E0B" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>
      </motion.div>
    </Layout>
  );
}