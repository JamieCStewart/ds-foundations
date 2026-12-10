import pandas as pd
import pytest

from ds_foundations.metrics import *

# calculate_performance_metrics
#     Raises:
#        TypeError: If either true or predictions is not a pandas Series.
#        ValueError: If true and predictions are not the same length.
#        ValueError: If any of the results are not 1 or 0.

def test_performance_matrix_counts_each_category():
    true = pd.Series([1, 1, 0, 0, 1, 1, 0, 0])
    pred = pd.Series([1, 0, 1, 0, 1, 1, 0, 1])
    # tp: positions 0 and 4; fn: 1; fp: 2; tn: 3
    assert performance_matrix(true, pred) == (3, 1, 2, 2)

def test_performance_metrics_rejects_list():
    with pytest.raises(TypeError):
        performance_matrix([1, 0], pd.Series([1, 0]))