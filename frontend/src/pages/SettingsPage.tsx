import { motion } from 'framer-motion';
import { Settings, Save } from 'lucide-react';
import Layout from '@/components/layout/Layout';

export default function SettingsPage() {
  return (
    <Layout>
      <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} className="max-w-4xl mx-auto mt-10">
        <div className="flex items-center gap-3 mb-8">
          <Settings className="text-primary w-8 h-8" />
          <h1 className="text-3xl font-bold text-white">System Settings</h1>
        </div>
        
        <div className="bg-surface/50 p-8 rounded-3xl border border-gray-800 shadow-glass space-y-6">
          <div>
            <h3 className="text-lg font-medium text-white mb-4">Pipeline Configuration</h3>
            <div className="space-y-4">
              <div className="flex items-center justify-between p-4 bg-background/50 rounded-xl border border-gray-800/50">
                <div>
                  <p className="font-medium text-gray-200">Enable Hardware Acceleration</p>
                  <p className="text-sm text-gray-500">Utilize NVIDIA CUDA for PyTorch operations</p>
                </div>
                <div className="w-12 h-6 bg-primary rounded-full relative cursor-pointer">
                  <div className="w-5 h-5 bg-white rounded-full absolute right-0.5 top-0.5 shadow-sm"></div>
                </div>
              </div>

              <div className="flex items-center justify-between p-4 bg-background/50 rounded-xl border border-gray-800/50">
                <div>
                  <p className="font-medium text-gray-200">Strict Semantic Consistency</p>
                  <p className="text-sm text-gray-500">Fail the pipeline if hallucination rate exceeds 5%</p>
                </div>
                <div className="w-12 h-6 bg-primary rounded-full relative cursor-pointer">
                  <div className="w-5 h-5 bg-white rounded-full absolute right-0.5 top-0.5 shadow-sm"></div>
                </div>
              </div>
            </div>
          </div>
          
          <div className="pt-4 border-t border-gray-800">
            <button className="bg-primary hover:bg-primary-dark text-white px-6 py-2 rounded-lg font-medium flex items-center gap-2 transition-colors">
              <Save className="w-4 h-4" />
              Save Configuration
            </button>
          </div>
        </div>
      </motion.div>
    </Layout>
  );
}
