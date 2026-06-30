import { motion } from 'framer-motion';
import { Info, Github, ShieldAlert } from 'lucide-react';
import Layout from '@/components/layout/Layout';

export default function AboutPage() {
  return (
    <Layout>
      <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} className="max-w-4xl mx-auto mt-10">
        <div className="flex items-center gap-3 mb-8">
          <Info className="text-primary w-8 h-8" />
          <h1 className="text-3xl font-bold text-white">About VisionIR</h1>
        </div>
        
        <div className="bg-surface/50 p-8 rounded-3xl border border-gray-800 shadow-glass">
          <h2 className="text-2xl font-semibold text-white mb-4">Semantic-Guided AI Framework</h2>
          <p className="text-gray-300 leading-relaxed mb-6">
            VisionIR is an advanced machine learning framework tailored for Infrared Satellite Image Processing. 
            It uniquely bridges the gap between raw thermal signatures and highly interpretable RGB imagery without introducing artificial hallucinations.
          </p>
          
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6 mb-8">
            <div className="p-4 bg-background/50 rounded-xl border border-gray-800/50">
              <ShieldAlert className="w-6 h-6 text-yellow-500 mb-2" />
              <h3 className="font-medium text-white mb-1">Architecture Validation</h3>
              <p className="text-sm text-gray-500">Every colorized pixel is verified against the original infrared structures using Laplacian boundary gradients.</p>
            </div>
            <div className="p-4 bg-background/50 rounded-xl border border-gray-800/50">
              <Github className="w-6 h-6 text-gray-400 mb-2" />
              <h3 className="font-medium text-white mb-1">Open Source Core</h3>
              <p className="text-sm text-gray-500">Built on top of leading architectures including Real-ESRGAN, SegFormer, and Ultralytics YOLOv11.</p>
            </div>
          </div>
          
          <div className="text-sm text-gray-600 pt-6 border-t border-gray-800/50 text-center">
            &copy; 2026 VisionIR Research Team. Designed for the Hackathon.
          </div>
        </div>
      </motion.div>
    </Layout>
  );
}
