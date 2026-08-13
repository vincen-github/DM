from .dm import DM
from .batchwise_ot import BatchwiseOT


METHOD_LIST = ["dm", "batchwise_ot", "batch_regression"]
BatchRegression = BatchwiseOT

__all__ = ["DM", "BatchwiseOT", "BatchRegression", "METHOD_LIST", "get_method"]


def get_method(name):
    assert name in METHOD_LIST
    if name == "dm":
        return DM
    if name in {"batchwise_ot", "batch_regression"}:
        return BatchwiseOT
