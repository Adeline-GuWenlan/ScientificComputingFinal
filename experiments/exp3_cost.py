"""Experiment (iii): computational cost.

For n in config.EXP3_NS and m/n in config.EXP3_RATIOS, time (median over
repeated calls after warm-up)

* the cubic and quintic iterations with 5, 10, 20 steps, and
* the SVD baseline Q = U V^T,

all in float64 on the CPU, and record the polar error each achieves.

The error reference here is Q_exact = U V^T from the generator (the exact
polar factor of the unrounded G), *not* an SVD of G: otherwise the SVD
baseline would be compared against itself and report zero error.

NOTE: timings depend on the machine, BLAS library, and thread count, so the
runtime numbers will not be bit-for-bit identical between runs. The errors
are deterministic. RUNME.py records the environment in results/environment.txt.

Outputs
-------
figures/fig6_runtime.pdf            runtime vs n, one panel per m/n
figures/fig7_error_vs_runtime.pdf   error vs runtime at the largest n
tables/table4_cost.csv / .tex       all measurements
results/exp3_timings.npz            individual timings

Usage (from the repository root):  python -m experiments.exp3_cost [--quick]
"""

import sys

import numpy as np
from matplotlib.ticker import FuncFormatter, NullFormatter

from muon_ns import (
    config,
    make_test_matrix,
    newton_schulz,
    polar_error,
    polar_factor_svd,
    singular_value_profile,
)
from muon_ns.plotting import METHOD_STYLE, cond_colors, plt, savefig, setup_style
from muon_ns.tables import write_csv, write_latex
from muon_ns.timing import median_runtime

METHODS = ("cubic", "quintic")
DTYPE = np.float64


def _label_2_5(x, _pos):
    """Label only log-axis minor ticks with mantissa 2 or 5 (e.g. '2e-02')."""
    mant = x / 10 ** np.floor(np.log10(x))
    return f"{x:.0e}" if np.isclose(mant, 2) or np.isclose(mant, 5) else ""


def run(quick=False):
    """Run experiment (iii). ``quick`` reduces the number of timed repeats."""
    print("[exp3] computational cost" + (" (quick)" if quick else ""))
    config.ensure_output_dirs()
    setup_style()
    rng = config.rng_for(3)
    repeats = config.EXP3_REPEATS_QUICK if quick else config.EXP3_REPEATS

    records = []  # (ratio, n, method, steps, median_s, error)
    raw = {}
    for ratio in config.EXP3_RATIOS:
        for n in config.EXP3_NS:
            m = ratio * n
            sigma = singular_value_profile(config.EXP3_PROFILE, n, config.EXP3_COND)
            G, Q = make_test_matrix(m, n, sigma, rng)  # Q = U V^T exactly

            for method in METHODS:
                for steps in config.EXP3_STEPS:
                    fn = lambda: newton_schulz(G, steps, method, dtype=DTYPE)  # noqa: E731
                    med, times = median_runtime(fn, repeats, config.EXP3_WARMUP)
                    err = polar_error(fn(), Q)
                    records.append((ratio, n, method, steps, med, err))
                    raw[f"{method}_{steps}_m{m}_n{n}"] = times

            fn = lambda: polar_factor_svd(G)  # noqa: E731
            med, times = median_runtime(fn, repeats, config.EXP3_WARMUP)
            records.append((ratio, n, "svd", 0, med, polar_error(fn(), Q)))
            raw[f"svd_m{m}_n{n}"] = times
            print(f"  m={m:4d} n={n:4d} done")

    # Figure 6: runtime vs n.
    step_colors = dict(zip(config.EXP3_STEPS, cond_colors(len(config.EXP3_STEPS))))
    ns = np.array(config.EXP3_NS)
    fig, axes = plt.subplots(1, len(config.EXP3_RATIOS), sharey=True)
    for ax, ratio in zip(np.atleast_1d(axes), config.EXP3_RATIOS):
        for method in METHODS:
            for steps in config.EXP3_STEPS:
                t = [r[4] for r in records
                     if r[0] == ratio and r[2] == method and r[3] == steps]
                ax.loglog(ns, t, marker="o", markersize=3, color=step_colors[steps],
                          linestyle=METHOD_STYLE[method]["linestyle"],
                          label=f"{steps} steps" if method == "cubic" else None)
        t = [r[4] for r in records if r[0] == ratio and r[2] == "svd"]
        ax.loglog(ns, t, marker="s", markersize=3, color="tab:red", label="SVD")
        ax.set_title(f"$m/n = {ratio}$")
        ax.set_xlabel("$n$")
        ax.set_xticks(ns, [str(v) for v in ns])
        ax.xaxis.set_minor_formatter(NullFormatter())
    np.atleast_1d(axes)[0].set_ylabel("median runtime [s]")
    np.atleast_1d(axes)[-1].legend(loc="upper left",
                                   title="solid: cubic\ndashed: quintic",
                                   title_fontsize=7)
    fig.suptitle("Runtime, float64, CPU", fontsize=9)
    fig.tight_layout()
    savefig(fig, config.FIGURES_DIR / "fig6_runtime.pdf")

    # Figure 7: error vs runtime at the largest n.
    n_big = max(config.EXP3_NS)
    fig, axes = plt.subplots(1, len(config.EXP3_RATIOS), sharey=True)
    for ax, ratio in zip(np.atleast_1d(axes), config.EXP3_RATIOS):
        for method, marker in zip(METHODS, ("o", "^")):
            pts = [(r[4], r[5], r[3]) for r in records
                   if r[0] == ratio and r[1] == n_big and r[2] == method]
            ax.loglog([p[0] for p in pts], [max(p[1], 1e-17) for p in pts],
                      marker=marker, linestyle=METHOD_STYLE[method]["linestyle"],
                      color="k", markersize=4, label=METHOD_STYLE[method]["label"])
            for t, e, s in pts:
                ax.annotate(str(s), (t, max(e, 1e-17)), fontsize=6,
                            textcoords="offset points", xytext=(3, 3))
        svd = [r for r in records if r[0] == ratio and r[1] == n_big and r[2] == "svd"][0]
        ax.loglog([svd[4]], [max(svd[5], 1e-17)], "s", color="tab:red", label="SVD")
        ax.set_title(f"$m={ratio * n_big}$, $n={n_big}$")
        ax.set_xlabel("median runtime [s]")
        ax.xaxis.set_minor_formatter(FuncFormatter(_label_2_5))
    np.atleast_1d(axes)[0].set_ylabel(r"$\|X - Q_\star\|_F / \|Q_\star\|_F$")
    np.atleast_1d(axes)[-1].legend(loc="center right")
    fig.suptitle(rf"Error vs runtime ({config.EXP3_PROFILE}, "
                 rf"$\kappa=10^{{{int(np.log10(config.EXP3_COND))}}}$; labels = steps)",
                 fontsize=9)
    fig.tight_layout()
    savefig(fig, config.FIGURES_DIR / "fig7_error_vs_runtime.pdf")

    # Table.
    header = ["m/n", "n", "method", "steps", "median time [s]", "error"]
    rows = [[r[0], r[1], r[2], r[3], float(r[4]), float(r[5])] for r in records]
    write_csv(config.TABLES_DIR / "table4_cost.csv", header, rows)
    write_latex(config.TABLES_DIR / "table4_cost.tex", header, rows,
                caption=f"Median runtime over {repeats} calls and polar error (float64).",
                label="tab:cost")
    np.savez(config.RESULTS_DIR / "exp3_timings.npz", **raw)
    print(f"  wrote {config.RESULTS_DIR / 'exp3_timings.npz'}")


if __name__ == "__main__":
    run(quick="--quick" in sys.argv)
