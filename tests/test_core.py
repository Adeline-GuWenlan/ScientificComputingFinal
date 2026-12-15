"""Sanity checks for the core routines.

Run from the repository root with either

    python -m pytest tests          (if pytest is installed)
    python tests/test_core.py       (no extra dependencies)
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from muon_ns import (  # noqa: E402
    make_test_matrix,
    newton_schulz,
    newton_schulz_iterates,
    orthogonality_defect,
    polar_error,
    polar_factor_svd,
    scalar_map,
    singular_value_profile,
    singular_values,
)


def test_scalar_maps():
    """p3 fixes 1; p5 has slope 3.4445 at 0 and p5(1) = 0.701."""
    assert np.isclose(scalar_map(1.0, "cubic"), 1.0)
    assert np.isclose(scalar_map(1e-8, "quintic") / 1e-8, 3.4445)
    assert np.isclose(scalar_map(1.0, "quintic"), 3.4445 - 4.7750 + 2.0315)


def test_profiles_and_generator():
    """Generated matrices have exactly the prescribed singular values."""
    rng = np.random.default_rng(0)
    for kind in ("flat", "geometric", "clustered"):
        s = singular_value_profile(kind, 20, 1e3)
        assert np.isclose(s.max(), 1.0) and np.isclose(s.min(), 1e-3)
        G, Q = make_test_matrix(30, 20, s, rng)
        assert np.allclose(singular_values(G), np.sort(s)[::-1])
        assert polar_error(polar_factor_svd(G), Q) < 1e-12


def test_step_acts_on_singular_values():
    """One matrix step maps each singular value through the scalar polynomial."""
    rng = np.random.default_rng(1)
    s = singular_value_profile("geometric", 16, 1e2)
    G, _ = make_test_matrix(24, 16, s, rng)
    for method in ("cubic", "quintic"):
        it = newton_schulz_iterates(G, 1, method)
        _, X0 = next(it)
        _, X1 = next(it)
        pred = np.sort(scalar_map(singular_values(X0), method))[::-1]
        assert np.allclose(singular_values(X1), pred, rtol=1e-10)


def test_cubic_converges():
    """Cubic iteration reaches the polar factor to near machine precision."""
    rng = np.random.default_rng(2)
    s = singular_value_profile("geometric", 32, 1e2)
    G, _ = make_test_matrix(32, 32, s, rng)
    X = newton_schulz(G, 40, "cubic")
    assert polar_error(X, polar_factor_svd(G)) < 1e-12
    assert orthogonality_defect(X) < 1e-12


def test_wide_input():
    """Wide inputs are handled by transposition and keep their shape."""
    rng = np.random.default_rng(3)
    s = singular_value_profile("flat", 8, 10.0)
    G, _ = make_test_matrix(20, 8, s, rng)
    X = newton_schulz(G.T, 40, "cubic")
    assert X.shape == G.T.shape
    assert polar_error(X, polar_factor_svd(G.T)) < 1e-12


def test_float32_dtype_preserved():
    """Iterating in float32 stays in float32."""
    rng = np.random.default_rng(4)
    G, _ = make_test_matrix(16, 16, singular_value_profile("flat", 16, 10.0), rng)
    assert newton_schulz(G, 5, "quintic", dtype=np.float32).dtype == np.float32


def test_backprop_matches_finite_differences():
    """Hand-written backpropagation agrees with central differences."""
    from muon_ns.network import init_params, loss_and_grads

    rng = np.random.default_rng(5)
    params = init_params((6, 5, 4, 3), rng)
    X = rng.standard_normal((7, 6))
    y = rng.integers(0, 3, 7)
    _, grads = loss_and_grads(params, X, y)
    h = 1e-6
    for p, g in zip(params, grads):
        for idx in [(0,) * p.ndim, tuple(s - 1 for s in p.shape)]:
            old = p[idx]
            p[idx] = old + h
            lp, _ = loss_and_grads(params, X, y)
            p[idx] = old - h
            lm, _ = loss_and_grads(params, X, y)
            p[idx] = old
            assert abs((lp - lm) / (2 * h) - g[idx]) < 1e-6


def test_muon_svd_update_is_orthogonal():
    """With orth="svd", Muon moves a square weight matrix by lr * (polar factor)."""
    from muon_ns.optimizers import Muon

    rng = np.random.default_rng(6)
    W = rng.standard_normal((8, 8))
    W0 = W.copy()
    G = rng.standard_normal((8, 8))
    Muon([W], orth="svd").step([W], [G], lr=0.1)
    step = (W0 - W) / 0.1
    assert np.allclose(step.T @ step, np.eye(8))
    assert np.allclose(step, polar_factor_svd(G))


def test_optimizers_reduce_loss():
    """Every optimizer lowers the training loss on a tiny problem."""
    from muon_ns.network import init_params, loss_and_grads
    from muon_ns.optimizers import SGD, Adam, Muon

    rng = np.random.default_rng(7)
    X = rng.standard_normal((32, 6))
    y = rng.integers(0, 3, 32)
    makers = [lambda p: SGD(p), lambda p: Adam(p),
              lambda p: Muon(p, orth="quintic"), lambda p: Muon(p, orth="svd")]
    lrs = [0.05, 0.01, 0.02, 0.02]
    for make, lr in zip(makers, lrs):
        params = init_params((6, 8, 3), np.random.default_rng(8))
        opt = make(params)
        loss0, _ = loss_and_grads(params, X, y)
        for _ in range(50):
            _, grads = loss_and_grads(params, X, y)
            opt.step(params, grads, lr)
        assert loss_and_grads(params, X, y)[0] < loss0


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(tests)} tests passed")
