"""Shared Matplotlib style and vector-PDF export."""

import matplotlib

matplotlib.use("Agg")  # headless backend: no display needed

import matplotlib.pyplot as plt  # noqa: E402

#: Line style per method, used consistently across all figures.
METHOD_STYLE = {
    "cubic": {"linestyle": "-", "label": r"cubic $p_3$"},
    "quintic": {"linestyle": "--", "label": r"Muon quintic $p_5$"},
}


def setup_style():
    """Apply a uniform, print-friendly Matplotlib style."""
    plt.rcParams.update(
        {
            "figure.figsize": (6.5, 3.0),
            "font.size": 9,
            "axes.titlesize": 9,
            "axes.labelsize": 9,
            "legend.fontsize": 7,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "lines.linewidth": 1.2,
            "pdf.fonttype": 42,  # embed TrueType fonts
            "savefig.bbox": "tight",
        }
    )


def cond_colors(n):
    """Return ``n`` colours from a sequential colormap (one per condition number)."""
    cmap = plt.get_cmap("viridis")
    return [cmap(0.9 * i / max(n - 1, 1)) for i in range(n)]


def savefig(fig, path):
    """Save ``fig`` as a vector PDF with deterministic metadata and close it.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
    path : pathlib.Path or str
        Output path; should end in ``.pdf``.
    """
    fig.savefig(path, format="pdf", metadata={"CreationDate": None})
    plt.close(fig)
    print(f"  wrote {path}")
