"""Background figure: the scalar maps p3, p5 and what iterating them does.

Because an odd-polynomial Newton--Schulz step acts on each singular value
independently, the scalar dynamics s_{k+1} = p(s_k) explain the matrix
behaviour. This script produces

* figures/fig1_scalar_maps.pdf
    (a) p3 and p5 on [0, 1.2] against the target value 1;
    (b) |1 - p^(k)(s0)| versus k for several starting values s0.
* tables/table1_quintic_band.csv / .tex
    The band [min, max] that the quintic iterates settle into, estimated
    numerically from a dense grid of starting values.

Usage (from the repository root):  python -m experiments.exp0_scalar_maps
"""

import numpy as np

from muon_ns import config, scalar_map, scalar_map_iterates
from muon_ns.plotting import METHOD_STYLE, cond_colors, plt, savefig, setup_style
from muon_ns.tables import write_csv, write_latex


def quintic_band(n_start=2000, burn_in=50, window=50):
    """Estimate the interval the Muon quintic iterates eventually occupy.

    Parameters
    ----------
    n_start : int
        Number of log-spaced starting values in [1e-6, 1].
    burn_in : int
        Iterations discarded before measuring.
    window : int
        Iterations over which min/max are recorded.

    Returns
    -------
    (float, float)
        Smallest and largest iterate value observed after burn-in.
    """
    s0 = np.logspace(-6, 0, n_start)
    traj = scalar_map_iterates(s0, burn_in + window, "quintic")
    tail = traj[burn_in:]
    return float(tail.min()), float(tail.max())


def run(quick=False):
    """Generate fig1 and table1. ``quick`` has no effect (already fast)."""
    print("[exp0] scalar maps")
    config.ensure_output_dirs()
    setup_style()

    fig, (ax1, ax2) = plt.subplots(1, 2)

    # (a) The maps themselves.
    s = np.linspace(0.0, 1.2, 600)
    for method in ("cubic", "quintic"):
        st = METHOD_STYLE[method]
        ax1.plot(s, scalar_map(s, method), color="k", linestyle=st["linestyle"],
                 label=st["label"])
    ax1.plot(s, s, color="0.6", linewidth=0.8, label=r"$s$")
    ax1.axhline(1.0, color="tab:red", linewidth=0.8, label="target 1")
    ax1.set_xlabel(r"input singular value $s$")
    ax1.set_ylabel(r"$p(s)$")
    ax1.set_title("(a) scalar maps")
    ax1.set_xlim(0, 1.2)
    ax1.legend(loc="lower right")

    # (b) Distance to 1 along scalar trajectories.
    steps = 40
    s0_list = (1e-4, 1e-3, 1e-2, 1e-1)
    colors = cond_colors(len(s0_list))
    k = np.arange(steps + 1)
    for c, s0 in zip(colors, s0_list):
        for method in ("cubic", "quintic"):
            traj = scalar_map_iterates(s0, steps, method)
            err = np.maximum(np.abs(1.0 - traj), 1e-17)  # keep log scale finite
            ax2.semilogy(k, err, color=c, linestyle=METHOD_STYLE[method]["linestyle"],
                         label=rf"$s_0=10^{{{int(np.log10(s0))}}}$" if method == "cubic" else None)
    ax2.set_xlabel("iteration $k$")
    ax2.set_ylabel(r"$|1 - p^{(k)}(s_0)|$")
    ax2.set_title("(b) scalar iterates (solid: cubic, dashed: quintic)")
    ax2.set_ylim(1e-17, 10)
    ax2.legend(loc="lower left")
    fig.tight_layout()
    savefig(fig, config.FIGURES_DIR / "fig1_scalar_maps.pdf")

    # Table: the quintic band.
    lo, hi = quintic_band()
    header = ["quantity", "value"]
    rows = [
        ["p5'(0)", f"{float(scalar_map(1e-12, 'quintic')) / 1e-12:.4f}"],
        ["p5(1)", f"{float(scalar_map(1.0, 'quintic')):.4f}"],
        ["band min", f"{lo:.4f}"],
        ["band max", f"{hi:.4f}"],
    ]
    write_csv(config.TABLES_DIR / "table1_quintic_band.csv", header, rows)
    write_latex(config.TABLES_DIR / "table1_quintic_band.tex", header, rows,
                caption="Long-run band of the Muon quintic scalar iteration.",
                label="tab:quintic-band")


if __name__ == "__main__":
    run()
