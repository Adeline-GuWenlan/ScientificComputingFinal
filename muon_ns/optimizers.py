"""Optimizers implemented from scratch: SGD with momentum, Adam, and Muon.

Each optimizer keeps its own state and exposes

    step(params, grads, lr)

which updates the list ``params`` in place, given the gradients ``grads``
(same shapes) and the current learning rate ``lr``.
"""

import numpy as np

from .iterations import newton_schulz
from .metrics import polar_error, polar_factor_svd


class SGD:
    """Stochastic gradient descent with heavy-ball momentum.

        m <- beta * m + g,      p <- p - lr * m
    """

    def __init__(self, params, momentum=0.9):
        self.beta = momentum
        self.m = [np.zeros_like(p) for p in params]

    def step(self, params, grads, lr):
        """Apply one update to every parameter (in place)."""
        for p, g, m in zip(params, grads, self.m):
            m *= self.beta
            m += g
            p -= lr * m


class Adam:
    """Adam (Kingma and Ba, 2015) with bias correction.

        m <- b1 m + (1 - b1) g,     v <- b2 v + (1 - b2) g^2,
        p <- p - lr * m_hat / (sqrt(v_hat) + eps),

    where m_hat = m / (1 - b1^t) and v_hat = v / (1 - b2^t).
    """

    def __init__(self, params, beta1=0.9, beta2=0.999, eps=1e-8):
        self.b1, self.b2, self.eps = beta1, beta2, eps
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, params, grads, lr):
        """Apply one update to every parameter (in place)."""
        self.t += 1
        c1 = 1.0 - self.b1 ** self.t
        c2 = 1.0 - self.b2 ** self.t
        for p, g, m, v in zip(params, grads, self.m, self.v):
            m *= self.b1
            m += (1.0 - self.b1) * g
            v *= self.b2
            v += (1.0 - self.b2) * g * g
            p -= lr * (m / c1) / (np.sqrt(v / c2) + self.eps)


class Muon:
    """Muon (Jordan et al., 2024): orthogonalized momentum for weight matrices.

    For every weight matrix W (shape fan_out x fan_in) with gradient G:

        M <- beta * M + G,
        O  = approximate polar factor of M,
        W <- W - lr * sqrt(max(1, fan_out / fan_in)) * O.

    The factor sqrt(max(1, fan_out / fan_in)) is the shape scaling of the
    reference implementation. Vectors (biases) have no polar factor; they get
    the plain momentum update ``p <- p - lr * M``.

    Parameters
    ----------
    params : list of numpy.ndarray
    momentum : float
        beta; 0.95 as in Muon.
    orth : {"quintic", "cubic", "svd"}
        How the polar factor is computed: ``ns_steps`` steps of Muon's quintic
        or of the classical cubic Newton--Schulz iteration, or exactly by SVD.
    ns_steps : int
        Number of Newton--Schulz steps (5 in Muon).
    track_every : int
        If positive and ``orth`` is not "svd", every ``track_every`` steps
        record the relative polar error of O against the exact SVD polar factor
        of M, for every weight matrix. The values are appended to
        ``self.polar_errors``.
    """

    def __init__(self, params, momentum=0.95, orth="quintic", ns_steps=5,
                 track_every=0):
        self.beta = momentum
        self.orth = orth
        self.ns_steps = ns_steps
        self.track_every = track_every
        self.m = [np.zeros_like(p) for p in params]
        self.t = 0
        self.polar_errors = []

    def orthogonalize(self, M):
        """Approximate polar factor of M by the chosen method."""
        if self.orth == "svd":
            return polar_factor_svd(M)
        # Muon normalizes by ||M||_F + 1e-7 to avoid division by zero.
        return newton_schulz(M, self.ns_steps, self.orth, eps=1e-7)

    def step(self, params, grads, lr):
        """Apply one update to every parameter (in place)."""
        self.t += 1
        track = (self.track_every > 0 and self.orth != "svd"
                 and self.t % self.track_every == 0)
        for p, g, m in zip(params, grads, self.m):
            m *= self.beta
            m += g
            if p.ndim == 2:
                O = self.orthogonalize(m)
                if track:
                    self.polar_errors.append(polar_error(O, polar_factor_svd(m)))
                p -= lr * np.sqrt(max(1.0, p.shape[0] / p.shape[1])) * O
            else:
                p -= lr * m
