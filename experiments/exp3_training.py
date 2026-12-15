"""Experiment 3: training a small neural network with different optimizers.

A multilayer perceptron with layer widths config.EXP3_SIZES is trained on the
scikit-learn digits data (see muon_ns/network.py) with

* SGD with momentum 0.9,
* Adam,
* Muon with 5 steps of its quintic Newton--Schulz iteration (as in Muon),
* Muon with 5 steps of the classical cubic Newton--Schulz iteration,
* Muon with the exact polar factor from an SVD.

Every optimizer is run for each learning rate in config.EXP3_LRS and each seed
in config.EXP3_SEEDS (the seed fixes the initial network and the batch order,
and is shared by all optimizers). Each optimizer's learning rate is scored by
the geometric mean, over the epochs, of its training loss (averaged over the
seeds); a low score means the loss fell early and far. The "best" learning
rate is the one with the lowest score.

Outputs
-------
figures/fig3_training.pdf             (a) loss curves at the best learning
                                      rate, (b) score vs learning rate
tables/table3_training.csv / .tex     results at the best learning rate
results/exp3_training.npz             all training histories

Usage (from the repository root):  python -m experiments.exp3_training [--quick]
"""

import sys

import numpy as np

from muon_ns import config
from muon_ns.network import init_params, load_digits_split, train
from muon_ns.optimizers import SGD, Adam, Muon
from muon_ns.plotting import plt, savefig, setup_style
from muon_ns.tables import write_csv, write_latex

#: Plot colour of each optimizer.
COLORS = {
    "SGD": "0.45",
    "Adam": "tab:purple",
    "Muon (quintic)": "tab:blue",
    "Muon (cubic)": "tab:orange",
    "Muon (SVD)": "tab:red",
}


def make_optimizer(name, params):
    """Create the optimizer called ``name`` for the parameter list ``params``."""
    if name == "SGD":
        return SGD(params, momentum=0.9)
    if name == "Adam":
        return Adam(params)
    orth = {"Muon (quintic)": "quintic", "Muon (cubic)": "cubic",
            "Muon (SVD)": "svd"}[name]
    return Muon(params, orth=orth, ns_steps=5,
                track_every=config.EXP3_TRACK_EVERY)


def score_run(h):
    """Geometric mean over epochs 1..E of the seed-averaged training loss.

    Parameters
    ----------
    h : numpy.ndarray, shape (n_seeds, epochs + 1, 2)
        Training histories from ``network.train`` for one learning rate.

    Returns
    -------
    float
    """
    loss = h[:, 1:, 0].mean(axis=0)
    return float(np.exp(np.mean(np.log(loss))))


def run(quick=False):
    """Run experiment 3. ``quick`` uses a single seed instead of three."""
    print("[exp3] training a small network" + (" (quick)" if quick else ""))
    config.ensure_output_dirs()
    setup_style()
    seeds = config.EXP3_SEEDS_QUICK if quick else config.EXP3_SEEDS
    data = load_digits_split(config.EXP3_N_TEST, config.rng_for(3))

    hist = {}    # (name, lr) -> array (n_seeds, epochs + 1, 2)
    perr = {}    # (name, lr) -> mean polar error of the Muon update
    for name, lrs in config.EXP3_LRS.items():
        for lr in lrs:
            runs, errs = [], []
            for seed in seeds:
                params = init_params(config.EXP3_SIZES, config.rng_for(100 + seed))
                opt = make_optimizer(name, params)
                runs.append(train(params, opt, data, lr, config.EXP3_EPOCHS,
                                  config.EXP3_BATCH, config.rng_for(200 + seed)))
                errs += getattr(opt, "polar_errors", [])
            hist[(name, lr)] = np.array(runs)
            perr[(name, lr)] = float(np.mean(errs)) if errs else float("nan")
        print(f"  {name} done")

    final_loss = {key: float(h[:, -1, 0].mean()) for key, h in hist.items()}
    score = {key: score_run(h) for key, h in hist.items()}
    best = {name: min(lrs, key=lambda lr: score[(name, lr)])
            for name, lrs in config.EXP3_LRS.items()}

    # ---- Figure 3 --------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.6))
    epochs = np.arange(config.EXP3_EPOCHS + 1)
    for name, lr in best.items():
        ax1.semilogy(epochs, hist[(name, lr)][:, :, 0].mean(axis=0),
                     color=COLORS[name], label=f"{name}, lr={lr:g}")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("training loss")
    ax1.set_title("(a) training loss at the best learning rate")
    ax1.legend(loc="lower left")

    for name, lrs in config.EXP3_LRS.items():
        ax2.loglog(lrs, [score[(name, lr)] for lr in lrs], marker="o",
                   markersize=3, color=COLORS[name], label=name)
    ax2.set_xlabel("peak learning rate")
    ax2.set_ylabel("training loss, geometric mean\nover epochs")
    ax2.set_title("(b) sensitivity to the learning rate")
    ax2.legend(loc="lower left")
    fig.tight_layout()
    savefig(fig, config.FIGURES_DIR / "fig3_training.pdf")

    # ---- Table 3 ---------------------------------------------------------
    header = ["optimizer", "best lr", "score", "final training loss",
              "test accuracy [%]", "polar error of update"]
    rows = []
    for name, lr in best.items():
        h = hist[(name, lr)]
        rows.append([name, lr, score[(name, lr)], final_loss[(name, lr)],
                     round(100 * float(h[:, -1, 1].mean()), 1),
                     perr[(name, lr)]])
    write_csv(config.TABLES_DIR / "table3_training.csv", header, rows)
    write_latex(config.TABLES_DIR / "table3_training.tex", header, rows,
                caption=f"Results at the best learning rate, mean over "
                        f"{len(seeds)} seeds.",
                label="tab:training")

    np.savez(config.RESULTS_DIR / "exp3_training.npz",
             **{f"{name}_lr{lr:g}": h for (name, lr), h in hist.items()})
    print(f"  wrote {config.RESULTS_DIR / 'exp3_training.npz'}")


if __name__ == "__main__":
    run(quick="--quick" in sys.argv)
