"""Test matrices with prescribed singular values.

A test matrix is built as G = U diag(sigma) V^T, where U (m x n) and V (n x n)
have orthonormal columns drawn from the Haar distribution (QR of a Gaussian
matrix with the sign correction of Mezzadri 2007). The library QR is used only
for generating these factors.
"""

import numpy as np


def random_orthonormal(m, n, rng):
    """Draw an m x n matrix with Haar-distributed orthonormal columns.

    Parameters
    ----------
    m, n : int
        Shape, with m >= n.
    rng : numpy.random.Generator
        Source of randomness (pass a seeded generator for reproducibility).

    Returns
    -------
    numpy.ndarray, shape (m, n), float64
        Q with Q^T Q = I_n.
    """
    if m < n:
        raise ValueError("need m >= n for orthonormal columns")
    Z = rng.standard_normal((m, n))
    Q, R = np.linalg.qr(Z)  # reduced QR
    # Fix the sign ambiguity of QR so that Q is Haar distributed.
    d = np.sign(np.diag(R))
    d[d == 0] = 1.0
    return Q * d


def singular_value_profile(kind, n, cond):
    """Return n singular values in decreasing order with max 1 and min 1/cond.

    Parameters
    ----------
    kind : {"flat", "geometric", "clustered"}
        * ``"flat"``      : linearly spaced on [1/cond, 1]; most values are
          O(1) and only a few are small.
        * ``"geometric"`` : logarithmically spaced, sigma_i = cond^{-i/(n-1)};
          the values are spread evenly across all scales.
        * ``"clustered"`` : the top half equal 1 and the bottom half equal
          1/cond (two tight clusters).
    n : int
        Number of singular values.
    cond : float
        2-norm condition number sigma_max / sigma_min (>= 1).

    Returns
    -------
    numpy.ndarray, shape (n,), float64
    """
    if cond < 1:
        raise ValueError("cond must be >= 1")
    if n == 1:
        return np.ones(1)
    if kind == "flat":
        s = np.linspace(1.0, 1.0 / cond, n)
    elif kind == "geometric":
        s = cond ** (-np.arange(n) / (n - 1))
    elif kind == "clustered":
        s = np.ones(n)
        s[n // 2:] = 1.0 / cond
    else:
        raise ValueError(f"unknown profile {kind!r}")
    return s


def make_test_matrix(m, n, sigma, rng):
    """Build G = U diag(sigma) V^T with random orthonormal U, V.

    Parameters
    ----------
    m, n : int
        Shape of G (m >= n).
    sigma : array_like, shape (n,)
        Prescribed singular values.
    rng : numpy.random.Generator
        Seeded generator.

    Returns
    -------
    G : numpy.ndarray, shape (m, n), float64
        The test matrix.
    Q_exact : numpy.ndarray, shape (m, n), float64
        U V^T, the polar factor of G up to the rounding committed in forming
        G. Experiments use the SVD of the (rounded) G as the reference
        instead; see ``metrics.polar_factor_svd``.
    """
    sigma = np.asarray(sigma, dtype=np.float64)
    if sigma.shape != (n,):
        raise ValueError("sigma must have length n")
    U = random_orthonormal(m, n, rng)
    V = random_orthonormal(n, n, rng)
    G = (U * sigma) @ V.T
    return G, U @ V.T
