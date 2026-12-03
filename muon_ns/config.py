"""Global configuration: random seed, output directories, experiment grids.

Every experiment reads its parameters from here so that the full set of
choices behind the report's figures is visible in one place.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
#: Master seed. Each experiment derives its own generator from this seed and
#: a fixed per-experiment offset (see ``rng_for``), so experiments are
#: independent of the order in which they are run.
SEED = 2043

# ---------------------------------------------------------------------------
# Paths (relative to the repository root)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
FIGURES_DIR = ROOT / "figures"
TABLES_DIR = ROOT / "tables"
RESULTS_DIR = ROOT / "results"

# ---------------------------------------------------------------------------
# Experiment (i): spectrum and convergence
# ---------------------------------------------------------------------------
EXP1_N = 128
EXP1_PROFILES = ("flat", "geometric", "clustered")
EXP1_CONDS = (1e0, 1e1, 1e2, 1e3, 1e4)
EXP1_STEPS = 40
#: Case used for the singular-value trajectory figure.
EXP1_TRAJ_PROFILE = "geometric"
EXP1_TRAJ_COND = 1e3

# ---------------------------------------------------------------------------
# Experiment (ii): arithmetic precision
# ---------------------------------------------------------------------------
EXP2_N = 128
EXP2_PROFILE = "geometric"
EXP2_CONDS = (1e1, 1e2, 1e3, 1e4)
EXP2_STEPS = 40

# ---------------------------------------------------------------------------
# Experiment (iii): computational cost
# ---------------------------------------------------------------------------
EXP3_NS = (32, 64, 128, 256)
EXP3_RATIOS = (1, 4)  # m / n
EXP3_STEPS = (5, 10, 20)
EXP3_PROFILE = "geometric"
EXP3_COND = 1e3
EXP3_REPEATS = 30
EXP3_REPEATS_QUICK = 5
EXP3_WARMUP = 3


def rng_for(offset):
    """Return a NumPy Generator seeded deterministically for one experiment.

    Parameters
    ----------
    offset : int
        Experiment-specific integer added to ``SEED``.

    Returns
    -------
    numpy.random.Generator
    """
    import numpy as np

    return np.random.default_rng(SEED + offset)


def ensure_output_dirs():
    """Create the figures/, tables/, and results/ directories if missing."""
    for d in (FIGURES_DIR, TABLES_DIR, RESULTS_DIR):
        d.mkdir(parents=True, exist_ok=True)
