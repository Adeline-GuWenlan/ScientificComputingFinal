r"""Newton--Schulz-type iterations for the orthogonal polar factor.

Background
----------
Let :math:`G \in \mathbb{R}^{m\times n}`, :math:`m \ge n`, have thin SVD
:math:`G = U \Sigma V^\top`. Its orthogonal polar factor is
:math:`Q_\star = U V^\top`.

An *odd matrix polynomial* iteration

.. math::

    X_{k+1} = X_k \left(c_0 I + c_1 A_k + c_2 A_k^2 + \dots\right),
    \qquad A_k = X_k^\top X_k,

keeps the singular vectors of :math:`X_0` fixed and maps every singular value
through the scalar odd polynomial

.. math::

    p(s) = c_0 s + c_1 s^3 + c_2 s^5 + \dots

so the iteration converges to :math:`Q_\star` exactly when the scalar iterates
:math:`p^{(k)}(s_i)` converge to 1 for every singular value :math:`s_i` of
:math:`X_0`.

Two choices of coefficients are studied:

* ``cubic``   : :math:`p_3(s) = \tfrac32 s - \tfrac12 s^3` -- the classical
  Newton--Schulz iteration (Higham 1986, Higham 2008 Ch. 8). Locally
  quadratically convergent to 1 for :math:`s \in (0, \sqrt{3})`.
* ``quintic`` : :math:`p_5(s) = 3.4445 s - 4.7750 s^3 + 2.0315 s^5` -- the
  coefficients used in Muon (Jordan et al. 2024). They trade convergence to
  exactly 1 for a much larger slope :math:`p_5'(0) = 3.4445` at the origin,
  so small singular values grow fast, but the iterates only settle into a
  band around 1 rather than converging.

Conventions
-----------
Muon normalises :math:`X_0 = G / (\|G\|_F + \varepsilon)` and transposes wide
matrices so that the Gram matrix is formed on the *smaller* dimension. This
module does the same; ``eps`` defaults to 0 for the numerical study.
"""

import numpy as np

#: Coefficients (c0, c1) of the classical cubic map p3(s) = 1.5 s - 0.5 s^3.
CUBIC_COEFFS = (1.5, -0.5)

#: Coefficients (c0, c1, c2) of Muon's quintic map (Jordan et al., 2024).
MUON_QUINTIC_COEFFS = (3.4445, -4.7750, 2.0315)

#: Named methods available throughout the code base.
METHODS = {
    "cubic": CUBIC_COEFFS,
    "quintic": MUON_QUINTIC_COEFFS,
}


def get_coeffs(method):
    """Resolve a method name or explicit coefficient sequence.

    Parameters
    ----------
    method : str or sequence of float
        Either a key of ``METHODS`` (``"cubic"`` or ``"quintic"``) or the
        coefficients ``(c0, c1, ...)`` of an odd polynomial
        ``p(s) = c0 s + c1 s^3 + c2 s^5 + ...``.

    Returns
    -------
    tuple of float
    """
    if isinstance(method, str):
        try:
            return tuple(METHODS[method])
        except KeyError as exc:
            raise ValueError(
                f"unknown method {method!r}; choose from {sorted(METHODS)}"
            ) from exc
    coeffs = tuple(float(c) for c in method)
    if len(coeffs) == 0:
        raise ValueError("need at least one coefficient")
    return coeffs


# ---------------------------------------------------------------------------
# Scalar maps (what the iteration does to each singular value)
# ---------------------------------------------------------------------------
def scalar_map(s, method="quintic"):
    """Evaluate the odd polynomial p(s) = c0 s + c1 s^3 + c2 s^5 + ...

    Parameters
    ----------
    s : array_like
        Points at which to evaluate (typically singular values).
    method : str or sequence of float
        See ``get_coeffs``.

    Returns
    -------
    numpy.ndarray
        ``p(s)``, same shape as ``s``, in float64.
    """
    coeffs = get_coeffs(method)
    s = np.asarray(s, dtype=np.float64)
    s2 = s * s
    # Horner's rule in the variable s^2.
    acc = np.full_like(s, coeffs[-1])
    for c in reversed(coeffs[:-1]):
        acc = acc * s2 + c
    return acc * s


def scalar_map_iterates(s0, steps, method="quintic"):
    """Apply the scalar map repeatedly: s_k = p(s_{k-1}), k = 1..steps.

    This is the exact-arithmetic prediction of how each singular value of
    X_0 evolves under the matrix iteration.

    Parameters
    ----------
    s0 : array_like
        Initial values (e.g. singular values of X_0).
    steps : int
        Number of applications of p.
    method : str or sequence of float
        See ``get_coeffs``.

    Returns
    -------
    numpy.ndarray, shape (steps + 1, *s0.shape)
        Row k holds s_k; row 0 is s0.
    """
    s = np.asarray(s0, dtype=np.float64)
    out = np.empty((steps + 1,) + s.shape)
    out[0] = s
    for k in range(1, steps + 1):
        out[k] = scalar_map(out[k - 1], method)
    return out


# ---------------------------------------------------------------------------
# Matrix iterations
# ---------------------------------------------------------------------------
def _normalize(G, dtype, eps):
    """Cast to ``dtype``, make tall (m >= n), and scale to unit Frobenius norm.

    Returns
    -------
    X : numpy.ndarray
        Tall, normalised copy of G in ``dtype``.
    transposed : bool
        Whether G was wide and has been transposed.
    """
    X = np.array(G, dtype=dtype, copy=True)
    transposed = X.shape[0] < X.shape[1]
    if transposed:
        X = X.T.copy()
    X /= np.linalg.norm(X, "fro") + dtype(eps)
    return X, transposed


def newton_schulz_step(X, coeffs):
    """One odd-polynomial Newton--Schulz step  X <- X p(X^T X) / X.

    Concretely returns ``X @ (c0 I + c1 A + c2 A^2 + ...)`` with
    ``A = X.T @ X``, assembled by Horner's rule so that the cubic map costs
    two matrix products and the quintic three.

    Parameters
    ----------
    X : numpy.ndarray, shape (m, n), m >= n
        Current iterate (tall). All arithmetic is carried out in X.dtype.
    coeffs : tuple of float
        Polynomial coefficients (c0, c1, ...).

    Returns
    -------
    numpy.ndarray, shape (m, n)
        Next iterate, same dtype as X.
    """
    if len(coeffs) == 1:
        return X * X.dtype.type(coeffs[0])
    dt = X.dtype.type
    A = X.T @ X                         # n x n Gram matrix: 2 m n^2 flops
    diag = np.diag_indices_from(A)
    B = dt(coeffs[-1]) * A              # highest-order term
    B[diag] += dt(coeffs[-2])
    for c in reversed(coeffs[:-2]):     # Horner in A: 2 n^3 flops each
        B = B @ A
        B[diag] += dt(c)
    return X @ B                        # 2 m n^2 flops


def newton_schulz_iterates(G, steps, method="quintic", dtype=np.float64, eps=0.0):
    """Generate the Newton--Schulz iterates X_0, X_1, ..., X_steps.

    Parameters
    ----------
    G : array_like, shape (m, n)
        Input matrix (any orientation; wide matrices are handled by
        transposition, as in Muon).
    steps : int
        Number of iterations.
    method : str or sequence of float
        ``"cubic"``, ``"quintic"``, or explicit coefficients.
    dtype : numpy dtype, default float64
        Working precision of every operation (cast, normalisation, products).
    eps : float, default 0.0
        Added to the Frobenius norm during normalisation (Muon uses 1e-7).

    Yields
    ------
    k : int
        Iteration index, 0..steps.
    X : numpy.ndarray, shape (m, n)
        Iterate X_k in the orientation of G and in ``dtype``. Do not modify
        it in place; it may be a view of the internal working array.
    """
    coeffs = get_coeffs(method)
    dtype = np.dtype(dtype).type
    X, transposed = _normalize(G, dtype, eps)
    yield 0, (X.T if transposed else X)
    for k in range(1, steps + 1):
        X = newton_schulz_step(X, coeffs)
        yield k, (X.T if transposed else X)


def newton_schulz(G, steps, method="quintic", dtype=np.float64, eps=0.0):
    """Run ``steps`` Newton--Schulz iterations and return the final iterate.

    Parameters
    ----------
    G, steps, method, dtype, eps
        See ``newton_schulz_iterates``.

    Returns
    -------
    numpy.ndarray, shape of G
        Approximation X_steps to the orthogonal polar factor of G.
    """
    coeffs = get_coeffs(method)
    dtype = np.dtype(dtype).type
    X, transposed = _normalize(G, dtype, eps)
    for _ in range(steps):
        X = newton_schulz_step(X, coeffs)
    return X.T if transposed else X
