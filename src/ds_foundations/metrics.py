import pandas as pd

def performance_matrix(
    true: pd.Series,
    predictions: pd.Series
    ) -> tuple[int, int, int, int]:
    """
    Count true-positives, false-positives, false-negatives and true-negatives for
    a set of binary 1-0 predictions.
    
    Args:
        true (df.Series): Binary score if an observation is true or false.
        predictions (df.Series): Binary model predictions if an observation is true or false.
    
    Returns:
        tuple[int, int, int, int]:
            tp: Count of true-positives (model predicts 1, result 1).
            fp: Count of false-positives (model predicts 1, result 0).
            fn: Count of false-negatives (model predicts 0, result 1).
            tn: Count of true-negatives (model predicts 0, result 0).
    
    Raises:
        TypeError: If either true or predictions is not a pandas Series.
        ValueError: If true and predictions are not the same length.
        ValueError: If any of the results are not 1 or 0.
    """
    if not isinstance(true, pd.Series) or not isinstance(predictions, pd.Series):
        raise TypeError("Both true and predictions must be pandas Series.")

    if true.shape[0] != predictions.shape[0]:
        raise ValueError("True and predictions must have the same shape.")

    # This may need to be changed to strip out column names.
    if not (true.isin([0, 1]).all() and predictions.isin([0, 1]).all()):
        raise ValueError("All values in true and predictions must be 1 or 0.")

    tp, tn, fp, fn = (0,)*4

    for actual, predict in zip(true, predictions):
        if predict == 1 and actual == 1:
            tp += 1
        if predict == 1 and actual == 1:
            fp += 1
        if predict == 0 and actual == 1:
            fn += 1
        if predict == 0 and actual == 0:
            tn += 1
    
    return tp, fp, fn, tn

def calculate_precision(tp: int, fp: int) -> float:
    """Calculate the precision of a model's predictions."""
    return tp / (tp + fp)

def calculate_recall(tp: int, fn: int) -> float:
    """Calculate the recall of a model's predictions."""
    return tp / (tp + fn)

def calculate_f1_score(tp: int, fp: int, fn: int) -> float:
    """Return the f1 score from the output of performance_matrix."""
    precision = calculate_precision(tp, fp)
    recall = calculate_recall(tp, fn)

    return (2 * precision * recall) / (precision + recall)

def calculate_fbeta_score(tp: int, fp: int, fn: int, beta: float) -> float:
    """Return the fbeta score from the output of performance_matrix."""
    # Errors to consider: 
    #   division by zero if tp is zero
    #   validating if beta is positive

    precision = calculate_precision(tp, fp)
    recall = calculate_recall(tp, fn)

    num = (1 + beta ** 2) * precision * recall
    den = ((beta ** 2) * precision) + recall

    return num / den