"""
Performance and computational resource tracker.
"""

import time
import torch
import numpy as np
from typing import Dict
from src.evaluation.utils import get_cpu_memory_usage, get_gpu_memory_usage


class PerformanceTracker:
    """Tracks latency, throughput, and hardware memory consumption."""

    def __init__(self, device: torch.device):
        self.device = device
        self.batch_times = []
        self.cpu_memories = []
        self.gpu_allocated = []
        self.gpu_reserved = []
        self.total_samples = 0
        self.start_time = 0.0

    def start_timer(self) -> None:
        """Starts the timer for a single batch."""
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self.start_time = time.time()

    def stop_timer(self, batch_size: int) -> None:
        """Stops timer, records elapsed time and memory snapshots."""
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.time() - self.start_time

        self.batch_times.append(elapsed)
        self.total_samples += batch_size

        self.cpu_memories.append(get_cpu_memory_usage())
        gpu_alloc, gpu_res = get_gpu_memory_usage(self.device)
        self.gpu_allocated.append(gpu_alloc)
        self.gpu_reserved.append(gpu_res)

    def compute(self) -> Dict[str, float]:
        """Calculates aggregate performance statistics."""
        avg_batch_time = np.mean(self.batch_times) if self.batch_times else 0.0
        total_time = np.sum(self.batch_times)
        fps = self.total_samples / total_time if total_time > 0 else 0.0

        return {
            "Total_Time_Sec": float(total_time),
            "Avg_Batch_Time_Sec": float(avg_batch_time),
            "Throughput_FPS": float(fps),
            "Avg_CPU_Mem_MB": float(np.mean(self.cpu_memories)),
            "Peak_GPU_Allocated_MB": float(
                np.max(self.gpu_allocated) if self.gpu_allocated else 0.0
            ),
            "Peak_GPU_Reserved_MB": float(
                np.max(self.gpu_reserved) if self.gpu_reserved else 0.0
            ),
        }

    def reset(self) -> None:
        self.batch_times.clear()
        self.cpu_memories.clear()
        self.gpu_allocated.clear()
        self.gpu_reserved.clear()
        self.total_samples = 0
