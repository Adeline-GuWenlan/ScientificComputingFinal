"""Experiment 1: accuracy of the cubic and quintic Newton--Schulz iterations.

(a) The scalar maps p3 and p5 that each iteration applies to every singular
    value.
(b) For n x n test matrices (n = config.EXP1_N) with geometrically spaced
    singular values and condition numbers config.EXP1_CONDS, the relative
    polar-factor error ||X_k - Q*||_F / ||Q*||_F against the iteration count,
    in float64. The same runs are repeated in float32 for table 1.

The reference Q* is the float64 SVD polar factor of the input exactly as the
iteration sees it (i.e. after rounding to float32 for the float32 runs).

The script also iterates the scalar map p5 from many starting values and
records the interval its iterates settle into (results/exp1_quintic_band.txt).

Outputs
-------
figures/fig1_newton_schulz.pdf           panels (a) and (b)
tables/table1_newton_schulz.csv / .tex   error after 5 and 40 steps
results/exp1_quintic_band.txt            p5(1) and the long-run band of p5

Usage (from the repository root):  python -m experiments.exp1_newton_schulz
"""

import numpy as np

from muon_ns import (
    config,
    make_test_matrix,
    newton_schulz_iterates,
    polar_error,
    polar_factor_svd,
    scalar_map,
    scalar_map_iterates,
    singular_value_profile,
)
from muon_ns.plotting import METHOD_STYLE, cond_colors, plt, savefig, setup_style
from muon_ns.tables import write_csv, write_latex

METHODS = ("cubic", "quintic")


def error_history(G, steps, method, dtype):
    """Relative polar-factor error of X_0, ..., X_steps.

    Parameters
    ----------
    G : numpy.ndarray
        Input matrix in float64.
    steps : int
    method : {"cubic", "quintic"}
    dtype : numpy dtype
        Working precision of the iteration. G is rounded to it first, and the
        reference is the exact (float64 SVD) polar factor of the rounded G.

    Returns
    -------
    numpy.ndarray, shape (steps + 1,)
    """
    G_in = G.astype(dtype)
    Q = polar_factor_svd(G_in)
    err = np.empty(steps + 1)
    for k, X in newton_schulz_iterates(G_in, steps, method, dtype=dtype):
        err[k] = polar_error(X, Q)
    return err


def quintic_band(n_start=2000, burn_in=50, window=50):
    """Interval that the iterates of Muon's quintic map eventually occupy.

    Iterates p5 from ``n_start`` log-spaced starting values in [1e-6, 1],
    discards the first ``burn_in`` iterates and returns the smallest and
    largest value over the next ``window`` iterates.
    """
    s0 = np.logspace(-6, 0, n_start)
    tail = scalar_map_iterates(s0, burn_in + window, "quintic")[burn_in:]
    return float(tail.min()), float(tail.max())


def run(quick=False):
    """Run experiment 1. ``quick`` has no effect (already fast)."""
    print("[exp1] accuracy of the Newton-Schulz iterations")
    config.ensure_output_dirs()
    setup_style()
    rng = config.rng_for(1)
    n, steps = config.EXP1_N, config.EXP1_STEPS

    err = {}  # (cond, method, dtype name) -> error history
    for cond in config.EXP1_CONDS:
        sigma = singular_value_profile(config.EXP1_PROFILE, n, cond)
        G, _ = make_test_matrix(n, n, sigma, rng)
        for method in METHODS:
            for dt in (np.float64, np.float32):
                err[(cond, method, dt.__name__)] = error_history(G, steps, method, dt)

    # ---- Figure 1 --------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.6))

    s = np.linspace(0.0, 1.2, 600)
    for method in METHODS:
        st = METHOD_STYLE[method]
        ax1.plot(s, scalar_map(s, method), color="k",
                 linestyle=st["linestyle"], label=st["label"])
    ax1.plot(s, s, color="0.6", linewidth=0.8, label="$y = s$")
    ax1.axhline(1.0, color="tab:red", linewidth=0.8, label="target 1")
    ax1.set_xlim(0, 1.2)
    ax1.set_ylim(0, 1.3)
    ax1.set_xlabel("singular value $s$")
    ax1.set_ylabel("$p(s)$")
    ax1.set_title("(a) map applied to each singular value")
    ax1.legend(loc="lower right")

    k = np.arange(steps + 1)
    for c, cond in zip(cond_colors(len(config.EXP1_CONDS)), config.EXP1_CONDS):
        for method in METHODS:
            ax2.semilogy(k, np.maximum(err[(cond, method, "float64")], 1e-17),
                         color=c, linestyle=METHOD_STYLE[method]["linestyle"],
                         label=rf"$\kappa=10^{{{int(np.log10(cond))}}}$"
                         if method == "cubic" else None)
    ax2.set_xlabel("iteration $k$")
    ax2.set_ylabel(r"$\|X_k - Q_\star\|_F / \|Q_\star\|_F$")
    ax2.set_title(f"(b) polar error, $n={n}$, float64")
    ax2.legend(loc="lower left", title="solid: cubic\ndashed: quintic",
               title_fontsize=7)
    fig.tight_layout()
    savefig(fig, config.FIGURES_DIR / "fig1_newton_schulz.pdf")

    # ---- Table 1 ---------------------------------------------------------
    header = ["kappa", "method"]
    for s_ in config.EXP1_TABLE_STEPS:
        header.append(f"float64 k={s_}")
    header.append(f"float32 k={config.EXP1_TABLE_STEPS[-1]}")
    rows = []
    for cond in config.EXP1_CONDS:
        for method in METHODS:
            e64 = err[(cond, method, "float64")]
            e32 = err[(cond, method, "float32")]
            rows.append([f"{cond:.0e}", method]
                        + [float(e64[s_]) for s_ in config.EXP1_TABLE_STEPS]
                        + [float(e32[config.EXP1_TABLE_STEPS[-1]])])
    write_csv(config.TABLES_DIR / "table1_newton_schulz.csv", header, rows)
    write_latex(config.TABLES_DIR / "table1_newton_schulz.tex", header, rows,
                caption="Relative polar-factor error after $k$ iterations.",
                label="tab:ns")

    # ---- Scalar facts quoted in the report -------------------------------
    lo, hi = quintic_band()
    path = config.RESULTS_DIR / "exp1_quintic_band.txt"
    path.write_text(
        f"p5(1)                    = {float(scalar_map(1.0, 'quintic')):.4f}\n"
        f"p5'(0)                   = {3.4445:.4f}\n"
        f"long-run band of p5 iterates = [{lo:.4f}, {hi:.4f}]\n")
    print(f"  wrote {path}")


if __name__ == "__main__":
    run()
