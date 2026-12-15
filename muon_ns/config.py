"""Global configuration: random seed, output directories, experiment settings.

Every experiment reads its parameters from here so that all the choices behind
the report's figures and tables are visible in one place.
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
# Experiment 1: accuracy of the Newton--Schulz iterations
# ---------------------------------------------------------------------------
EXP1_N = 128                      # matrix size n x n
EXP1_PROFILE = "geometric"        # singular values spread evenly on a log scale
EXP1_CONDS = (1e0, 1e2, 1e4)      # condition numbers kappa
EXP1_STEPS = 40                   # iterations
EXP1_TABLE_STEPS = (5, 40)        # columns of table 1

# ---------------------------------------------------------------------------
# Experiment 2: runtime against the SVD
# ---------------------------------------------------------------------------
EXP2_NS = (64, 128, 256, 512)     # square n x n matrices
EXP2_PROFILE = "geometric"
EXP2_COND = 1e3
#: (method, number of steps) pairs that are timed, besides the SVD.
EXP2_RUNS = (("quintic", 5), ("cubic", 5), ("cubic", 30))
EXP2_REPEATS = 20
EXP2_REPEATS_QUICK = 5
EXP2_WARMUP = 2

# ---------------------------------------------------------------------------
# Experiment 3: training a small neural network
# ---------------------------------------------------------------------------
EXP3_SIZES = (64, 128, 128, 10)   # MLP layer widths
EXP3_N_TEST = 500                 # held-out digits (1297 remain for training)
EXP3_EPOCHS = 30
EXP3_BATCH = 64
EXP3_SEEDS = (1, 2, 3)            # network initialisations / batch orders
EXP3_SEEDS_QUICK = (1,)
#: Learning rates tried for each optimizer (factor ~3 apart).
EXP3_LRS = {
    "SGD": (0.01, 0.03, 0.1, 0.3, 1.0),
    "Adam": (3e-4, 1e-3, 3e-3, 1e-2, 3e-2),
    "Muon (quintic)": (1e-3, 3e-3, 1e-2, 3e-2, 1e-1),
    "Muon (cubic)": (1e-3, 3e-3, 1e-2, 3e-2, 1e-1),
    "Muon (SVD)": (1e-3, 3e-3, 1e-2, 3e-2, 1e-1),
}
#: How often (in steps) Muon records the polar error of its update.
EXP3_TRACK_EVERY = 10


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
