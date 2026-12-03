"""Experiment (i): spectrum and convergence.

For n x n matrices (n = config.EXP1_N) with flat, geometric, and clustered
singular-value profiles and condition numbers config.EXP1_CONDS, run the cubic
and quintic iterations for config.EXP1_STEPS steps in float64 and record, at
every step,

    relative polar error   ||X_k - Q*||_F / ||Q*||_F
    orthogonality defect   ||X_k^T X_k - I||_F / sqrt(n)

Outputs
-------
figures/fig2_polar_error.pdf            error vs k, one panel per profile
figures/fig3_orthogonality_defect.pdf   defect vs k, one panel per profile
figures/fig4_singular_values.pdf        singular-value trajectories, one case
tables/table2_convergence.csv / .tex    error after 5, 10, 20, 40 steps
results/exp1_convergence.npz            raw error / defect histories

Usage (from the repository root):  python -m experiments.exp1_convergence
"""

import numpy as np

from muon_ns import (
    config,
    make_test_matrix,
    newton_schulz_iterates,
    orthogonality_defect,
    polar_error,
    polar_factor_svd,
    scalar_map_iterates,
    singular_value_profile,
    singular_values,
)
from muon_ns.plotting import METHOD_STYLE, cond_colors, plt, savefig, setup_style
from muon_ns.tables import write_csv, write_latex

METHODS = ("cubic", "quintic")
TABLE_STEPS = (5, 10, 20, 40)


def histories(G, Q, steps, method, dtype=np.float64):
    """Polar error and orthogonality defect for k = 0..steps.

    Parameters
    ----------
    G : numpy.ndarray
        Input matrix.
    Q : numpy.ndarray
        Reference polar factor (float64).
    steps : int
    method : str
    dtype : numpy dtype
        Working precision of the iteration.

    Returns
    -------
    err, defect : numpy.ndarray, shape (steps + 1,)
    """
    err = np.empty(steps + 1)
    defect = np.empty(steps + 1)
    for k, X in newton_schulz_iterates(G, steps, method, dtype=dtype):
        err[k] = polar_error(X, Q)
        defect[k] = orthogonality_defect(X)
    return err, defect


def _plot_grid(data, ylabel, title, path):
    """One panel per profile; colour = condition number, style = method."""
    profiles = config.EXP1_PROFILES
    conds = config.EXP1_CONDS
    colors = cond_colors(len(conds))
    k = np.arange(config.EXP1_STEPS + 1)
    fig, axes = plt.subplots(1, len(profiles), sharey=True,
                             figsize=(6.5, 2.6))
    for ax, prof in zip(axes, profiles):
        for c, cond in zip(colors, conds):
            for method in METHODS:
                y = np.maximum(data[(prof, cond, method)], 1e-17)
                ax.semilogy(k, y, color=c,
                            linestyle=METHOD_STYLE[method]["linestyle"],
                            label=rf"$\kappa=10^{{{int(np.log10(cond))}}}$"
                            if method == "cubic" else None)
        ax.set_title(prof)
        ax.set_xlabel("iteration $k$")
    axes[0].set_ylabel(ylabel)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout(rect=(0, 0, 0.84, 1))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="center right",
               title="solid: cubic\ndashed: quintic", title_fontsize=7)
    savefig(fig, path)


def _plot_singular_values(G, path):
    """Singular values of X_k vs k for one matrix, with scalar-map predictions.

    Lines: sigma_i(X_k) computed by SVD of the matrix iterate.
    Markers: p^(k)(sigma_i(X_0)) from the scalar recursion; agreement confirms
    that the iteration acts on singular values independently.
    """
    steps = config.EXP1_STEPS
    n = G.shape[1]
    idx = np.unique(np.linspace(0, n - 1, 6).astype(int))  # tracked indices
    colors = cond_colors(len(idx))
    k = np.arange(steps + 1)
    fig, axes = plt.subplots(1, 2, sharey=True)
    for ax, method in zip(axes, METHODS):
        sv = np.empty((steps + 1, n))
        for kk, X in newton_schulz_iterates(G, steps, method):
            sv[kk] = singular_values(X)
        pred = scalar_map_iterates(sv[0], steps, method)
        for c, i in zip(colors, idx):
            ax.semilogy(k, sv[:, i], color=c, label=rf"$i={i + 1}$")
            ax.semilogy(k[::4], pred[::4, i], "o", color=c, markersize=2.5,
                        markerfacecolor="none")
        ax.axhline(1.0, color="tab:red", linewidth=0.8)
        ax.set_title(METHOD_STYLE[method]["label"])
        ax.set_xlabel("iteration $k$")
    axes[0].set_ylabel(r"$\sigma_i(X_k)$")
    axes[1].legend(loc="lower right", ncol=2)
    fig.suptitle(
        rf"{config.EXP1_TRAJ_PROFILE} profile, "
        rf"$\kappa=10^{{{int(np.log10(config.EXP1_TRAJ_COND))}}}$, "
        rf"$n={n}$ (lines: SVD of $X_k$; circles: scalar map)",
        fontsize=9)
    fig.tight_layout()
    savefig(fig, path)


def run(quick=False):
    """Run experiment (i). ``quick`` has no effect (already fast)."""
    print("[exp1] spectrum and convergence")
    config.ensure_output_dirs()
    setup_style()
    rng = config.rng_for(1)
    n = config.EXP1_N
    steps = config.EXP1_STEPS

    errs, defects, mats = {}, {}, {}
    for prof in config.EXP1_PROFILES:
        for cond in config.EXP1_CONDS:
            sigma = singular_value_profile(prof, n, cond)
            G, _ = make_test_matrix(n, n, sigma, rng)
            Q = polar_factor_svd(G)
            mats[(prof, cond)] = G
            for method in METHODS:
                e, d = histories(G, Q, steps, method)
                errs[(prof, cond, method)] = e
                defects[(prof, cond, method)] = d

    _plot_grid(errs, r"$\|X_k - Q_\star\|_F / \|Q_\star\|_F$",
               f"Relative polar-factor error, $n={n}$, float64",
               config.FIGURES_DIR / "fig2_polar_error.pdf")
    _plot_grid(defects, r"$\|X_k^\top X_k - I\|_F / \sqrt{n}$",
               f"Orthogonality defect, $n={n}$, float64",
               config.FIGURES_DIR / "fig3_orthogonality_defect.pdf")
    _plot_singular_values(
        mats[(config.EXP1_TRAJ_PROFILE, config.EXP1_TRAJ_COND)],
        config.FIGURES_DIR / "fig4_singular_values.pdf")

    # Table: error after selected numbers of steps.
    header = ["profile", "kappa", "method"] + [f"k={s}" for s in TABLE_STEPS]
    rows = []
    for prof in config.EXP1_PROFILES:
        for cond in config.EXP1_CONDS:
            for method in METHODS:
                e = errs[(prof, cond, method)]
                rows.append([prof, f"{cond:.0e}", method]
                            + [float(e[s]) for s in TABLE_STEPS])
    write_csv(config.TABLES_DIR / "table2_convergence.csv", header, rows)
    write_latex(config.TABLES_DIR / "table2_convergence.tex", header, rows,
                caption="Relative polar-factor error after $k$ iterations (float64).",
                label="tab:convergence")

    # Raw data for later re-plotting.
    np.savez(
        config.RESULTS_DIR / "exp1_convergence.npz",
        **{f"err_{p}_{c:.0e}_{m}": v for (p, c, m), v in errs.items()},
        **{f"defect_{p}_{c:.0e}_{m}": v for (p, c, m), v in defects.items()},
    )
    print(f"  wrote {config.RESULTS_DIR / 'exp1_convergence.npz'}")


if __name__ == "__main__":
    run()
