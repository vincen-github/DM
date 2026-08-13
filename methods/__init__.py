from .dm import DM
from .batch_regression import BatchRegression


METHOD_LIST = ["dm", "batch_regression"]


def get_method(name):
    assert name in METHOD_LIST
    if name == "dm":
        return DM
    if name == "batch_regression":
        return BatchRegression
