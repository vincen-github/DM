"""Backward-compatible imports for the renamed Batch-wise OT implementation."""

from .batchwise_ot import (
    BatchwiseOT,
    balanced_center_slots,
    batchwise_ot_loss,
    gen_etf_centers,
    hungarian_targets,
    perturb_targets,
)

BatchRegression = BatchwiseOT
batch_regression_loss = batchwise_ot_loss

__all__ = [
    "BatchRegression",
    "balanced_center_slots",
    "batch_regression_loss",
    "gen_etf_centers",
    "hungarian_targets",
    "perturb_targets",
]
