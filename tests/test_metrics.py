import pandas as pd
import pytest

from ds_foundations.metrics import *

# calculate_performance_metrics
#     Raises:
#        TypeError: If either true or predictions is not a pandas Series.
#        ValueError: If true and predictions are not the same length.
#        ValueError: If any of the results are not 1 or 0.

def test_performance_matrix_counts_each_category():
    true = pd.Series([1, 1, 0, 0, 1, 1, 0, 1, 1, 1])
    pred = pd.Series([1, 0, 1, 0, 1, 1, 0, 0, 0, 0])
    assert performance_matrix(true, pred) == (3, 1, 4, 2) # Deliberately different scores

def test_performance_metrics_rejects_list():
    with pytest.raises(TypeError):
        performance_matrix([1, 0], pd.Series([1, 0]))

def test_performance_metrics_accepts_same_length_series():
    with pytest.raises(ValueError):
        performance_matrix(pd.Series([1, 0, 0]), pd.Series([1, 0]))

def test_performance_metrics_only_accepts_binary_inputs():
    with pytest.raises(ValueError):
        performance_matrix(pd.Series([2, 0]), pd.Series([1, 0]))