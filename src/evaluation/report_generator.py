"""
Automated generation of benchmark reports across multiple formats.
"""

import os
import json
import csv
from datetime import datetime
from typing import Dict, Any


class ReportGenerator:
    """Exports metrics to Markdown, JSON, and CSV formats."""

    def __init__(self, output_dir: str = "./evaluation_reports"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    def _get_filepath(self, ext: str) -> str:
        return os.path.join(
            self.output_dir, f"visionir_benchmark_{self.timestamp}.{ext}"
        )

    def generate_json(self, data: Dict[str, Any]) -> str:
        path = self._get_filepath("json")
        with open(path, "w") as f:
            json.dump(data, f, indent=4)
        return path

    def generate_csv(self, data: Dict[str, Any]) -> str:
        path = self._get_filepath("csv")
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Metric", "Value"])
            for key, value in data.items():
                if isinstance(value, (int, float)):
                    writer.writerow([key, f"{value:.4f}"])
                else:
                    writer.writerow([key, str(value)])
        return path

    def generate_markdown(self, data: Dict[str, Any]) -> str:
        path = self._get_filepath("md")
        md_content = [
            "# VisionIR Pipeline Evaluation Report",
            f"**Generated on:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "\n## 1. Quality & Fidelity Metrics",
            "| Metric | Score |",
            "|--------|-------|",
        ]

        quality_keys = ["PSNR", "SSIM", "FID", "LPIPS", "RMSE", "MAE"]
        for k in quality_keys:
            if k in data:
                md_content.append(f"| {k} | {data[k]:.4f} |")

        md_content.extend(
            [
                "\n## 2. Semantic Consistency",
                "| Metric | Percentage / Score |",
                "|--------|-------------------|",
            ]
        )

        sem_keys = [
            "Semantic_mIoU",
            "Pixel_Accuracy",
            "Object_Preservation_%",
            "Hallucination_%",
            "Missing_Object_%",
        ]
        for k in sem_keys:
            if k in data:
                md_content.append(f"| {k.replace('_', ' ')} | {data[k]:.2f} |")

        md_content.extend(
            [
                "\n## 3. Hardware Performance",
                "| Metric | Measurement |",
                "|--------|-------------|",
            ]
        )

        perf_keys = [
            "Throughput_FPS",
            "Avg_Batch_Time_Sec",
            "Avg_CPU_Mem_MB",
            "Peak_GPU_Allocated_MB",
        ]
        for k in perf_keys:
            if k in data:
                md_content.append(f"| {k.replace('_', ' ')} | {data[k]:.2f} |")

        with open(path, "w") as f:
            f.write("\n".join(md_content))
        return path

    def generate_all(self, data: Dict[str, Any]) -> Dict[str, str]:
        """Generates reports in all configured formats."""
        return {
            "JSON": self.generate_json(data),
            "CSV": self.generate_csv(data),
            "Markdown": self.generate_markdown(data),
        }
