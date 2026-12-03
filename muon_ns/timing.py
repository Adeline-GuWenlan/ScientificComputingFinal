"""Wall-clock timing helper."""

import time

import numpy as np


def median_runtime(fn, repeats=30, warmup=3):
    """Median wall-clock time of ``fn()`` over repeated calls.

    Parameters
    ----------
    fn : callable
        Zero-argument function to time. Its return value is discarded.
    repeats : int
        Number of timed calls.
    warmup : int
        Number of untimed calls made first (caches, lazy BLAS initialisation).

    Returns
    -------
    median : float
        Median time in seconds.
    times : numpy.ndarray, shape (repeats,)
        All individual timings in seconds.
    """
    for _ in range(warmup):
        fn()
    times = np.empty(repeats)
    for i in range(repeats):
        t0 = time.perf_counter()
        fn()
        times[i] = time.perf_counter() - t0
    return float(np.median(times)), times
