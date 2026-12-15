"""A small fully connected neural network, written from scratch in NumPy.

The network is a multilayer perceptron (MLP)

    x -> ReLU(W1 x + b1) -> ReLU(W2 h1 + b2) -> W3 h2 + b3 -> softmax,

trained with the cross-entropy loss. Gradients are computed by hand-written
backpropagation (checked against finite differences in tests/test_core.py).

Data: the scikit-learn "digits" data set (1797 grey-scale 8 x 8 images of
handwritten digits, 10 classes). It ships with scikit-learn, so nothing is
downloaded.

Parameters are stored as a flat list ``[W1, b1, W2, b2, W3, b3]``; weight
matrices have shape (fan_out, fan_in). The optimizers in ``optimizers.py``
treat 2-D entries as matrices and 1-D entries as vectors.
"""

import numpy as np


def load_digits_split(n_test, rng):
    """Load the digits data, scale pixels to [0, 1], and split it at random.

    Parameters
    ----------
    n_test : int
        Number of examples held out for testing.
    rng : numpy.random.Generator
        Seeded generator that decides the split.

    Returns
    -------
    X_train, y_train, X_test, y_test : numpy.ndarray
        Inputs of shape (N, 64) in float64 and integer labels 0..9.
    """
    from sklearn.datasets import load_digits

    X, y = load_digits(return_X_y=True)
    X = X / 16.0  # raw pixel values are integers 0..16
    perm = rng.permutation(len(y))
    test, train = perm[:n_test], perm[n_test:]
    return X[train], y[train], X[test], y[test]


def init_params(sizes, rng):
    """He-initialised weights and zero biases for an MLP with layer ``sizes``.

    Parameters
    ----------
    sizes : sequence of int
        Layer widths, e.g. (64, 128, 128, 10).
    rng : numpy.random.Generator

    Returns
    -------
    list of numpy.ndarray
        ``[W1, b1, W2, b2, ...]`` with ``W_l`` of shape (sizes[l], sizes[l-1]).
    """
    params = []
    for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
        params.append(rng.standard_normal((fan_out, fan_in)) * np.sqrt(2.0 / fan_in))
        params.append(np.zeros(fan_out))
    return params


def forward(params, X):
    """Forward pass.

    Parameters
    ----------
    params : list of numpy.ndarray
        ``[W1, b1, W2, b2, ...]``.
    X : numpy.ndarray, shape (N, d)
        A batch of inputs, one per row.

    Returns
    -------
    list of numpy.ndarray
        Layer outputs ``[X, h1, h2, ..., logits]`` (hidden layers after ReLU).
    """
    n_layers = len(params) // 2
    outs = [X]
    h = X
    for l in range(n_layers):
        W, b = params[2 * l], params[2 * l + 1]
        z = h @ W.T + b
        h = np.maximum(z, 0.0) if l < n_layers - 1 else z
        outs.append(h)
    return outs


def _log_softmax(z):
    """Numerically stable log-softmax of each row of ``z``."""
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def loss_and_grads(params, X, y):
    """Mean cross-entropy loss on a batch and its gradient (backpropagation).

    Parameters
    ----------
    params : list of numpy.ndarray
    X : numpy.ndarray, shape (N, d)
    y : numpy.ndarray of int, shape (N,)

    Returns
    -------
    loss : float
    grads : list of numpy.ndarray
        Gradients with the same shapes as ``params``.
    """
    outs = forward(params, X)
    logp = _log_softmax(outs[-1])
    N = len(y)
    loss = -logp[np.arange(N), y].mean()

    # d loss / d logits = softmax - one_hot, averaged over the batch.
    delta = np.exp(logp)
    delta[np.arange(N), y] -= 1.0
    delta /= N

    n_layers = len(params) // 2
    grads = [None] * len(params)
    for l in reversed(range(n_layers)):
        grads[2 * l] = delta.T @ outs[l]          # dW_l
        grads[2 * l + 1] = delta.sum(axis=0)      # db_l
        if l > 0:                                 # back through W_l and ReLU
            delta = (delta @ params[2 * l]) * (outs[l] > 0)
    return float(loss), grads


def evaluate(params, X, y):
    """Mean cross-entropy loss and classification accuracy on a data set.

    Returns
    -------
    loss : float
    accuracy : float
        Fraction of correctly classified examples.
    """
    logits = forward(params, X)[-1]
    logp = _log_softmax(logits)
    loss = -logp[np.arange(len(y)), y].mean()
    acc = np.mean(logits.argmax(axis=1) == y)
    return float(loss), float(acc)


def train(params, optimizer, data, lr, epochs, batch_size, rng):
    """Mini-batch training with a linearly decaying learning rate.

    The learning rate at step t (0-based) of T is ``lr * (1 - t / T)``,
    the schedule used for Muon by Jordan et al. (2024); every optimizer
    gets the same schedule.

    Parameters
    ----------
    params : list of numpy.ndarray
        Initial parameters; updated in place.
    optimizer : object with a method ``step(params, grads, lr)``
        See ``optimizers.py``.
    data : tuple
        ``(X_train, y_train, X_test, y_test)``.
    lr : float
        Peak learning rate.
    epochs, batch_size : int
    rng : numpy.random.Generator
        Used to shuffle the training set each epoch.

    Returns
    -------
    numpy.ndarray, shape (epochs + 1, 2)
        Row e holds (training loss, test accuracy) after e epochs;
        row 0 is the initial network.
    """
    X_tr, y_tr, X_te, y_te = data
    n = len(y_tr)
    steps_per_epoch = int(np.ceil(n / batch_size))
    total = epochs * steps_per_epoch

    history = np.empty((epochs + 1, 2))
    history[0] = evaluate(params, X_tr, y_tr)[0], evaluate(params, X_te, y_te)[1]
    t = 0
    for e in range(1, epochs + 1):
        perm = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            _, grads = loss_and_grads(params, X_tr[idx], y_tr[idx])
            optimizer.step(params, grads, lr * (1.0 - t / total))
            t += 1
        history[e] = evaluate(params, X_tr, y_tr)[0], evaluate(params, X_te, y_te)[1]
    return history
