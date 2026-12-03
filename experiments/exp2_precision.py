"""Experiment (ii): arithmetic precision.

Repeat selected cases of experiment (i) with the iteration carried out
entirely in float32 and in float64. For each precision the reference polar
factor is the float64 SVD of the *same rounded input*, i.e.
Q* = polar(fl_p(G)), so the reported error isolates the error of the
iteration from the error of rounding G itself.

Outputs
-------
figures/fig5_precision.pdf             error vs k, float32 vs float64
tables/table3_precision.csv / .tex     final and best-over-k errors

Usage (from the repository root):  python -m experiments.exp2_precision
"""

import numpy as np

from muon_ns import (
    config,
    make_test_matrix,
    polar_factor_svd,
    singular_value_profile,
)
from muon_ns.plotting import cond_colors, plt, savefig, setup_style
from muon_ns.tables import write_csv, write_latex

from .exp1_convergence import histories

METHODS = ("cubic", "quintic")
DTYPES = {"float32": np.float32, "float64": np.float64}
DTYPE_STYLE = {"float32": "--", "float64": "-"}


def run(quick=False):
    """Run experiment (ii). ``quick`` has no effect (already fast)."""
    print("[exp2] arithmetic precision")
    config.ensure_output_dirs()
    setup_style()
    rng = config.rng_for(2)
    n = config.EXP2_N
    steps = config.EXP2_STEPS
    conds = config.EXP2_CONDS

    errs = {}
    for cond in conds:
        sigma = singular_value_profile(config.EXP2_PROFILE, n, cond)
        G, _ = make_test_matrix(n, n, sigma, rng)
        for dname, dtype in DTYPES.items():
            G_rounded = G.astype(dtype)
            Q = polar_factor_svd(G_rounded)  # float64 SVD of the rounded input
            for method in METHODS:
                e, _ = histories(G_rounded, Q, steps, method, dtype=dtype)
                errs[(cond, dname, method)] = e

    # Figure: one panel per method.
    colors = cond_colors(len(conds))
    k = np.arange(steps + 1)
    fig, axes = plt.subplots(1, 2, sharey=True)
    for ax, method in zip(axes, METHODS):
        for c, cond in zip(colors, conds):
            for dname in DTYPES:
                ax.semilogy(k, np.maximum(errs[(cond, dname, method)], 1e-17),
                            color=c, linestyle=DTYPE_STYLE[dname],
                            label=rf"$\kappa=10^{{{int(np.log10(cond))}}}$"
                            if dname == "float64" else None)
        ax.axhline(np.finfo(np.float32).eps, color="0.5", linewidth=0.6, linestyle=":")
        ax.axhline(np.finfo(np.float64).eps, color="0.5", linewidth=0.6, linestyle=":")
        ax.set_title(method)
        ax.set_xlabel("iteration $k$")
    axes[0].set_ylabel(r"$\|X_k - Q_\star\|_F / \|Q_\star\|_F$")
    axes[1].legend(loc="lower left", title="solid: float64\ndashed: float32",
                   title_fontsize=7)
    fig.suptitle(f"Precision study, {config.EXP2_PROFILE} profile, $n={n}$ "
                 "(dotted: machine epsilon)", fontsize=9)
    fig.tight_layout()
    savefig(fig, config.FIGURES_DIR / "fig5_precision.pdf")

    # Table.
    header = ["kappa", "precision", "method", "final error", "min error", "argmin k"]
    rows = []
    for cond in conds:
        for dname in DTYPES:
            for method in METHODS:
                e = errs[(cond, dname, method)]
                rows.append([f"{cond:.0e}", dname, method, float(e[-1]),
                             float(e.min()), int(e.argmin())])
    write_csv(config.TABLES_DIR / "table3_precision.csv", header, rows)
    write_latex(config.TABLES_DIR / "table3_precision.tex", header, rows,
                caption=f"Attainable accuracy in float32 and float64 after {steps} steps.",
                label="tab:precision")


if __name__ == "__main__":
    run()
