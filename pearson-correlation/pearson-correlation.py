import numpy as np

def pearson_correlation(X: list) -> np.ndarray:
    """
    Returns the correlation matrix as a NumPy array.
    """

    X = np.array(X).T
    M = X.mean(axis=1).reshape(X.shape[0],1)
    Sig = X.std(axis=1).reshape(X.shape[0],1)

    T = (X - M) / Sig

    return 1/(X.shape[1]) * T @ T.T
    