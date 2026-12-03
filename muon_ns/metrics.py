"""Reference solution and error measures.

All measurements are carried out in float64, regardless of the precision the
iterate was computed in, so that the measurement itself contributes no
significant error.
"""

import numpy as np


def polar_factor_svd(G):
    """Orthogonal polar factor Q = U V^T from the thin SVD, in float64.

    Parameters
    ----------
    G : array_like, shape (m, n)
        Input matrix. It is promoted to float64 *after* any rounding it has
        already undergone, so passing ``G.astype(np.float32)`` gives the exact
        polar factor of the float32-rounded input.

    Returns
    -------
    numpy.ndarray, shape (m, n), float64
    """
    G64 = np.asarray(G, dtype=np.float64)
    U, _, Vt = np.linalg.svd(G64, full_matrices=False)
    return U @ Vt


def polar_error(X, Q):
    """Relative polar-factor error ||X - Q||_F / ||Q||_F.

    Parameters
    ----------
    X : array_like
        Approximation (any float dtype).
    Q : array_like
        Reference polar factor.

    Returns
    -------
    float
    """
    X = np.asarray(X, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)
    return float(np.linalg.norm(X - Q, "fro") / np.linalg.norm(Q, "fro"))


def orthogonality_defect(X):
    """Orthogonality defect ||X^T X - I||_F / sqrt(n) (Gram on the small side).

    Parameters
    ----------
    X : array_like, shape (m, n)

    Returns
    -------
    float
    """
    X = np.asarray(X, dtype=np.float64)
    if X.shape[0] < X.shape[1]:
        X = X.T
    n = X.shape[1]
    E = X.T @ X
    E[np.diag_indices(n)] -= 1.0
    return float(np.linalg.norm(E, "fro") / np.sqrt(n))


def singular_values(X):
    """Singular values of X (computed in float64), in decreasing order."""
    return np.linalg.svd(np.asarray(X, dtype=np.float64), compute_uv=False)
