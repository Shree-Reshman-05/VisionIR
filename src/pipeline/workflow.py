"""
Execution Workflow: Defines the sequential routing of tensors through models.
"""

import torch
import traceback
from typing import Optional

from src.utils.logger import get_logger
from src.pipeline.utils import PipelineResult
from src.pipeline.pipeline_manager import PipelineManager


class VisionIRWorkflow:
    """Executes the strict ordering of the VisionIR pipeline."""

    def __init__(self, manager: PipelineManager):
        self.manager = manager
        self.logger = get_logger("PipelineWorkflow")

    @torch.no_grad()
    def execute(
        self, ir_tensor: torch.Tensor, gt_rgb: Optional[torch.Tensor] = None
    ) -> PipelineResult:
        """
        Executes the end-to-end AI pipeline on a batch tensor.

        Args:
            ir_tensor: Tensor of shape [B, 1, H, W] in range [0, 1].
            gt_rgb: Optional ground truth RGB for evaluation mapping.

        Returns:
            PipelineResult containing multi-modal outputs and metrics.
        """
        result = PipelineResult(raw_ir=ir_tensor.cpu().numpy())
        device = self.manager.device
        ir_tensor = ir_tensor.to(device)

        # 1. Enhancement (Real-ESRGAN)
        try:
            enhancer = self.manager.get_model("enhancement")
            enhanced_ir = enhancer.enhance_tensor(ir_tensor)
            result.enhanced_ir = enhanced_ir.cpu().numpy()
        except Exception as e:
            result.errors["enhancement"] = str(e)
            self.logger.error(f"Enhancement failed: {traceback.format_exc()}")
            return result  # Critical failure, cannot proceed without enhanced IR

        # 2. Semantic Segmentation (SegFormer)
        try:
            segmenter = self.manager.get_model("segmentation")
            # Assuming segmentation can accept 1-channel or 3-channel
            seg_out = segmenter.model(enhanced_ir)
            semantic_mask = torch.argmax(seg_out["logits"], dim=1)
            result.semantic_mask = semantic_mask.cpu().numpy()
        except Exception as e:
            result.errors["segmentation"] = str(e)
            self.logger.error(f"Segmentation failed: {traceback.format_exc()}")
            return result  # Critical failure for downstream layout

        # 3. Colorization (Pix2PixHD)
        try:
            colorizer = self.manager.get_model("colorization")
            colorized_rgb = colorizer.process_tensors(enhanced_ir, semantic_mask)
            result.colorized_rgb = colorized_rgb.cpu().numpy()
        except Exception as e:
            result.errors["colorization"] = str(e)
            self.logger.error(f"Colorization failed: {traceback.format_exc()}")
            return result

        # 4. Semantic Consistency Verification
        try:
            engine = self.manager.get_model("semantic_engine")
            tracker = self.manager.metrics["semantic"]
            tracker.reset()

            # Re-evaluate RGB through segformer to check adherence
            _, _, pred_rgb_mask = engine(enhanced_ir, semantic_mask)
            tracker.update(semantic_mask, pred_rgb_mask)
            result.consistency_metrics = tracker.compute()
        except Exception as e:
            result.errors["semantic_consistency"] = str(e)
            self.logger.error(
                f"Semantic Consistency Check failed: {traceback.format_exc()}"
            )

        # 5. Object Detection Modality Comparison (YOLO)
        try:
            comparator = self.manager.get_model("detection_comparator")
            # Use the first item in batch for the comparative analysis visualizer
            raw_ir_np = result.raw_ir[0].transpose(1, 2, 0)
            enh_ir_np = result.enhanced_ir[0].transpose(1, 2, 0)
            rgb_np = result.colorized_rgb[0].transpose(1, 2, 0)

            det_results = comparator.evaluate_triplet(
                raw_ir_np, enh_ir_np, rgb_np, sample_id="pipeline_exec"
            )
            result.detection_results = det_results
        except Exception as e:
            result.errors["detection"] = str(e)
            self.logger.error(f"Detection failed: {traceback.format_exc()}")

        # Note: Broad Evaluation (PSNR/SSIM/FID) is typically handled over whole datasets
        # in the evaluation benchmark.py, but could be triggered here for single gt_rgb images.

        return result
