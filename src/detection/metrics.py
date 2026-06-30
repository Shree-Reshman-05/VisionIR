"""
Detection metric calculation (Object counts, Precision, Recall tracking).
"""

from typing import List, Dict, Any


class DetectionMetricsCalculator:
    """Calculates object counting statistics and inference speeds."""

    @staticmethod
    def get_object_counts(predictions: List[Dict[str, Any]]) -> Dict[str, int]:
        """Aggregates the count of each detected object class."""
        counts = {}
        for pred in predictions:
            cls_name = pred["class_name"]
            counts[cls_name] = counts.get(cls_name, 0) + 1
        return counts

    @staticmethod
    def compare_counts(
        count_a: Dict[str, int], count_b: Dict[str, int]
    ) -> Dict[str, int]:
        """
        Returns the absolute difference in object counts between two modalities.
        Positive value means count_b found more objects than count_a.
        """
        all_keys = set(count_a.keys()).union(set(count_b.keys()))
        differences = {}
        for k in all_keys:
            val_a = count_a.get(k, 0)
            val_b = count_b.get(k, 0)
            differences[k] = val_b - val_a
        return differences

    @staticmethod
    def calculate_fps(start_time: float, end_time: float, batch_size: int = 1) -> float:
        """Calculates Frames Per Second."""
        duration = end_time - start_time
        if duration == 0:
            return 0.0
        return batch_size / duration
