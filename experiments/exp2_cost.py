"""Experiment 2: runtime of the Newton--Schulz iterations against the SVD.

For square n x n matrices (n in config.EXP2_NS) with geometrically spaced
singular values and condition number config.EXP2_COND, time (median over
repeated calls after warm-up, float64, CPU)

* the (method, steps) combinations in config.EXP2_RUNS, and
* the SVD polar factor Q = U V^T,

and record the polar error each one reaches. The error is measured against
the exact U V^T used to build the matrix, so the SVD is not compared with
itself.

NOTE: timings depend on the machine, BLAS library and thread count, so they
differ slightly from run to run. The errors are deterministic. RUNME.py
records the environment in results/environment.txt.

Outputs
-------
figures/fig2_runtime.pdf          runtime vs n
tables/table2_runtime.csv / .tex  all runtimes and errors

Usage (from the repository root):  python -m experiments.exp2_cost [--quick]
"""

import sys

import numpy as np

from muon_ns import (
    config,
    make_test_matrix,
    newton_schulz,
    polar_error,
    polar_factor_svd,
    singular_value_profile,
)
from muon_ns.plotting import METHOD_STYLE, plt, savefig, setup_style
from muon_ns.tables import write_csv, write_latex
from muon_ns.timing import median_runtime


def run(quick=False):
    """Run experiment 2. ``quick`` reduces the number of timed repeats."""
    print("[exp2] runtime" + (" (quick)" if quick else ""))
    config.ensure_output_dirs()
    setup_style()
    rng = config.rng_for(2)
    repeats = config.EXP2_REPEATS_QUICK if quick else config.EXP2_REPEATS

    records = []  # (n, label, median seconds, error)
    for n in config.EXP2_NS:
        sigma = singular_value_profile(config.EXP2_PROFILE, n, config.EXP2_COND)
        G, Q = make_test_matrix(n, n, sigma, rng)  # Q = U V^T exactly
        for method, steps in config.EXP2_RUNS:
            fn = lambda: newton_schulz(G, steps, method)  # noqa: E731
            med, _ = median_runtime(fn, repeats, config.EXP2_WARMUP)
            records.append((n, f"{method} {steps}", med, polar_error(fn(), Q)))
        fn = lambda: polar_factor_svd(G)  # noqa: E731
        med, _ = median_runtime(fn, repeats, config.EXP2_WARMUP)
        records.append((n, "SVD", med, polar_error(fn(), Q)))
        print(f"  n={n:4d} done")

    # ---- Figure 2 --------------------------------------------------------
    styles = {
        "quintic 5": dict(color="tab:blue", marker="^",
                          linestyle=METHOD_STYLE["quintic"]["linestyle"],
                          label="Muon quintic, 5 steps"),
        "cubic 5": dict(color="tab:orange", marker="o",
                        linestyle=METHOD_STYLE["cubic"]["linestyle"],
                        label="cubic, 5 steps"),
        "cubic 30": dict(color="tab:green", marker="o",
                         linestyle=METHOD_STYLE["cubic"]["linestyle"],
                         label="cubic, 30 steps"),
        "SVD": dict(color="tab:red", marker="s", linestyle="-", label="SVD"),
    }
    ns = np.array(config.EXP2_NS)
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for key, st in styles.items():
        t = [r[2] for r in records if r[1] == key]
        ax.loglog(ns, t, markersize=3.5, **st)
    ax.set_xticks(ns, [str(v) for v in ns])
    ax.minorticks_off()
    ax.set_xlabel("matrix size $n$")
    ax.set_ylabel("median runtime [s]")
    ax.set_title("Runtime, float64, one CPU thread")
    ax.legend(loc="upper left")
    fig.tight_layout()
    savefig(fig, config.FIGURES_DIR / "fig2_runtime.pdf")

    # ---- Table 2 ---------------------------------------------------------
    header = ["n", "method", "median time [s]", "polar error"]
    rows = [[r[0], r[1], float(r[2]), float(r[3])] for r in records]
    write_csv(config.TABLES_DIR / "table2_runtime.csv", header, rows)
    write_latex(config.TABLES_DIR / "table2_runtime.tex", header, rows,
                caption=f"Median runtime over {repeats} calls and polar error (float64).",
                label="tab:runtime")


if __name__ == "__main__":
    run(quick="--quick" in sys.argv)
