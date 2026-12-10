import pandas as pd
import numpy as np

def split_data(
    df: pd.DataFrame,
    target_column: str,
    test_size: float = 0.2,
    random_state: int = 42
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Splits a pandas dataframe into features and target_column, then into train and target sets.

    Args:
        df (pd.DataFrame): Dataset containing features and target_column, and independent rows.
    
    Returns:
        X_train (pd.DataFrame): Training dataset with features
        y_train (pd.DataFrame): Test dataset with features
        X_test (pd.Series): Training dataset with target
        y_test (pd.Series): Test dataset with target
    
    Raises:
        KeyError: If target_column does not appear in df
        ValueError: If test_size is not between 0 and 1 inclusive.    
    """
    if target_column not in df.columns:
        raise KeyError(f"The target_column: {target_column} must be a column within df.")

    if test_size < 0 or test_size > 1:
        raise ValueError("The test size must be between 0 and 1 inclusive.")

    # Use numpy to generate the index of rows used for the test dataset.
    rng = np.random.default_rng(random_state)

    num_of_observations = df.shape[0]
    n_test = int(round(num_of_observations * test_size))

    shuffled = rng.permutation(num_of_observations)   # every row position, in random order
    test_index = np.sort(shuffled[:n_test])
    train_index = np.sort(shuffled[n_test:])

    X = df.drop(columns=target_column)
    y = df[target_column]

    X_train = X.iloc[train_index]
    X_test = X.iloc[test_index]

    y_train  = y.iloc[train_index]
    y_test = y.iloc[test_index]

    return X_train, y_train, X_test, y_test