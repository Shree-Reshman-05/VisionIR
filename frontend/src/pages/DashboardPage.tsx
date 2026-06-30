import { Link } from 'react-router-dom';
import { motion } from 'framer-motion';
import { Activity, UploadCloud, Layers, Cpu, ShieldCheck } from 'lucide-react';
import Layout from '@/components/layout/Layout';

export default function DashboardPage() {
  const containerVariants = {
    hidden: { opacity: 0 },
    visible: { 
      opacity: 1,
      transition: { staggerChildren: 0.1 }
    }
  };

  const itemVariants = {
    hidden: { y: 20, opacity: 0 },
    visible: { y: 0, opacity: 1, transition: { type: 'spring', stiffness: 100 } }
  };

  return (
    <Layout>
      <motion.div 
        variants={containerVariants}
        initial="hidden"
        animate="visible"
        className="space-y-8"
      >
        {/* Hero Section */}
        <motion.div variants={itemVariants} className="relative overflow-hidden rounded-3xl bg-surface border border-gray-800 shadow-glass p-8 md:p-12">
          <div className="absolute top-0 right-0 -mr-20 -mt-20 w-96 h-96 bg-primary/20 rounded-full blur-3xl pointer-events-none"></div>
          <div className="absolute bottom-0 left-0 -ml-20 -mb-20 w-72 h-72 bg-accent/20 rounded-full blur-3xl pointer-events-none"></div>
          
          <div className="relative z-10 max-w-3xl">
            <div className="flex items-center gap-3 mb-4">
              <Activity className="text-primary w-8 h-8" />
              <h1 className="text-4xl font-extrabold tracking-tight text-white">VisionIR</h1>
            </div>
            <p className="text-xl text-gray-300 mb-8 leading-relaxed">
              Semantic-Guided AI Framework for Infrared Satellite Image Processing. 
              Upload thermal/IR imagery to automatically enhance, colorize, and extract structural intelligence with unprecedented accuracy.
            </p>
            <Link 
              to="/upload" 
              className="inline-flex items-center gap-2 bg-primary hover:bg-primary-dark text-white px-8 py-4 rounded-xl font-bold transition-all hover:scale-105 hover:shadow-[0_0_20px_rgba(59,130,246,0.5)]"
            >
              <UploadCloud className="w-5 h-5" />
              Start New Analysis
            </Link>
          </div>
        </motion.div>

        {/* Feature Grid */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
          <motion.div variants={itemVariants} className="bg-surface/50 p-6 rounded-2xl border border-gray-800 shadow-glass group hover:bg-surface transition-colors">
            <div className="bg-blue-500/10 w-12 h-12 rounded-xl flex items-center justify-center mb-4 group-hover:scale-110 transition-transform">
              <Layers className="text-blue-500 w-6 h-6" />
            </div>
            <h3 className="text-xl font-bold text-white mb-2">Multimodal AI Pipeline</h3>
            <p className="text-gray-400 text-sm leading-relaxed">
              Real-ESRGAN super-resolution paired with SegFormer context-aware masking for mathematically pure RGB generation.
            </p>
          </motion.div>

          <motion.div variants={itemVariants} className="bg-surface/50 p-6 rounded-2xl border border-gray-800 shadow-glass group hover:bg-surface transition-colors">
            <div className="bg-accent/10 w-12 h-12 rounded-xl flex items-center justify-center mb-4 group-hover:scale-110 transition-transform">
              <ShieldCheck className="text-accent w-6 h-6" />
            </div>
            <h3 className="text-xl font-bold text-white mb-2">Semantic Consistency</h3>
            <p className="text-gray-400 text-sm leading-relaxed">
              Proprietary Laplacian edge extraction guarantees zero architectural hallucinations during the colorization phase.
            </p>
          </motion.div>

          <motion.div variants={itemVariants} className="bg-surface/50 p-6 rounded-2xl border border-gray-800 shadow-glass group hover:bg-surface transition-colors">
            <div className="bg-purple-500/10 w-12 h-12 rounded-xl flex items-center justify-center mb-4 group-hover:scale-110 transition-transform">
              <Cpu className="text-purple-500 w-6 h-6" />
            </div>
            <h3 className="text-xl font-bold text-white mb-2">GPU Accelerated</h3>
            <p className="text-gray-400 text-sm leading-relaxed">
              Asynchronous FastAPI orchestration routes tensor operations directly to CUDA buffers for massive batch throughput.
            </p>
          </motion.div>
        </div>
      </motion.div>
    </Layout>
  );
}
