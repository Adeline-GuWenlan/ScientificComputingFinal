#!/usr/bin/env python3
"""Regenerate every figure and table of the report.

Run from the top level of the repository:

    python RUNME.py              # everything (full timing repeats)
    python RUNME.py --quick      # fewer timing repeats and training seeds
    python RUNME.py --only 1 2   # run selected experiments (1, 2, 3)

Outputs go to figures/ (vector PDFs), tables/ (CSV + LaTeX), and results/
(raw data and results/environment.txt describing the machine).

BLAS threading is fixed *before* NumPy is imported (default: 1 thread) so
that floating-point results and timings are reproducible; change it with
``--threads``.
"""

import argparse
import os
import sys
import time

EXPERIMENTS = {
    "1": "experiments.exp1_newton_schulz",   # accuracy of the iterations
    "2": "experiments.exp2_cost",            # runtime against the SVD
    "3": "experiments.exp3_training",        # training a small network
}


def parse_args():
    """Parse command-line options."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quick", action="store_true",
                   help="fewer timing repeats (exp. 2) and one training seed (exp. 3)")
    p.add_argument("--only", nargs="+", choices=sorted(EXPERIMENTS),
                   help="run only these experiments")
    p.add_argument("--threads", type=int, default=1,
                   help="number of BLAS threads (default: 1)")
    return p.parse_args()


def set_threads(n):
    """Pin BLAS/OpenMP thread counts; must run before NumPy is imported."""
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = str(n)


def write_environment(path, args):
    """Record software versions and hardware so results can be compared."""
    import io
    import platform
    from contextlib import redirect_stdout

    import matplotlib
    import numpy as np
    import scipy
    import sklearn

    buf = io.StringIO()
    with redirect_stdout(buf):
        np.show_config()
    lines = [
        f"python      : {sys.version.split()[0]}",
        f"numpy       : {np.__version__}",
        f"matplotlib  : {matplotlib.__version__}",
        f"scipy       : {scipy.__version__}",
        f"scikit-learn: {sklearn.__version__}",
        f"platform    : {platform.platform()}",
        f"machine     : {platform.machine()}",
        f"processor   : {platform.processor()}",
        f"blas threads: {args.threads}",
        f"quick mode  : {args.quick}",
        "",
        "numpy.show_config():",
        buf.getvalue(),
    ]
    path.write_text("\n".join(lines))
    print(f"wrote {path}")


def main():
    args = parse_args()
    set_threads(args.threads)

    # Import only after the thread environment variables are set.
    import importlib

    from muon_ns import config

    config.ensure_output_dirs()
    write_environment(config.RESULTS_DIR / "environment.txt", args)

    selected = args.only or sorted(EXPERIMENTS)
    t_start = time.perf_counter()
    for key in selected:
        t0 = time.perf_counter()
        importlib.import_module(EXPERIMENTS[key]).run(quick=args.quick)
        print(f"  ({time.perf_counter() - t0:.1f} s)\n")
    print(f"All done in {time.perf_counter() - t_start:.1f} s.")


if __name__ == "__main__":
    main()
