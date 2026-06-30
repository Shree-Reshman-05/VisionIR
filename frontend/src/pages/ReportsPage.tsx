import { motion } from 'framer-motion';
import { FileText, Download } from 'lucide-react';
import Layout from '@/components/layout/Layout';

export default function ReportsPage() {
  return (
    <Layout>
      <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} className="max-w-4xl mx-auto mt-10">
        <div className="flex items-center gap-3 mb-8">
          <FileText className="text-primary w-8 h-8" />
          <h1 className="text-3xl font-bold text-white">Evaluation Reports</h1>
        </div>
        
        <div className="bg-surface/50 p-12 text-center rounded-3xl border border-gray-800 shadow-glass">
          <FileText className="w-16 h-16 text-gray-700 mx-auto mb-4" />
          <h2 className="text-2xl font-semibold text-gray-300 mb-2">No Reports Generated</h2>
          <p className="text-gray-500 mb-6">
            Run a pipeline job from the Dashboard or Upload page to automatically generate Markdown and PDF evaluation reports.
          </p>
          <button disabled className="bg-gray-800 text-gray-500 px-6 py-3 rounded-xl font-medium flex items-center gap-2 mx-auto cursor-not-allowed">
            <Download className="w-5 h-5" />
            Download Latest Report
          </button>
        </div>
      </motion.div>
    </Layout>
  );
}
