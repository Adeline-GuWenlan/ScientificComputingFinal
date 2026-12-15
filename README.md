Numerical Accuracy and Cost of Newton–Schulz Orthogonalization in Muon
=======================================================================

Code, data, and results for the final project of MATH-GA.2043
*Scientific Computing* (NYU, Fall 2026).

The Muon optimizer updates each weight matrix of a neural network in the
direction of the orthogonal polar factor $Q_\star = UV^\top$ of its momentum
matrix $G = U\Sigma V^\top$. Instead of an SVD, it approximates $Q_\star$ with
five steps of a Newton–Schulz iteration. This package

1. compares the classical **cubic** Newton–Schulz iteration,
   $p_3(s) = \tfrac32 s - \tfrac12 s^3$, with Muon's **quintic** iteration,
   $p_5(s) = 3.4445\,s - 4.7750\,s^3 + 2.0315\,s^5$, and with the SVD, in terms
   of accuracy (float64 and float32) and CPU runtime, and
2. trains a small neural network on handwritten digits with SGD, Adam, and
   Muon (using the quintic iteration, the cubic iteration, or an exact SVD).

Everything (the iterations, the network with its backpropagation, and the
optimizers) is implemented from scratch in NumPy. Library QR is used only to
generate test matrices and library SVD only as the reference and in
"Muon (SVD)".


## Dependencies and Installation

Results in the report were computed on a MacBook Pro with an Apple M3 Pro
processor running macOS 26.6.2, with

* Python 3.12.7
* NumPy 1.26.4 (OpenBLAS 0.3.23)
* Matplotlib 3.9.2
* scikit-learn 1.7.2 (only to load the digits data set), with SciPy 1.13.1

The exact package versions are pinned in `requirements.txt`. To set up a
clean environment:

```bash
git clone https://github.com/Adeline-GuWenlan/ScientificComputingFinal.git
cd ScientificComputingFinal
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

All computations run on a CPU; no GPU is required.


## Getting Started

From the top level of the repository run

```bash
python RUNME.py
```

This regenerates **every figure and table** in the report. It takes about
1.5 minutes on the machine above (most of it is training the network 75
times in experiment 3). Options:

| command                        | effect                                                     |
|--------------------------------|------------------------------------------------------------|
| `python RUNME.py --quick`      | 5 timing repeats instead of 20, 1 training seed instead of 3 (≈ 30 s; numbers differ slightly from the report) |
| `python RUNME.py --only 1 2`   | run only the listed experiments (1, 2, 3)                  |
| `python RUNME.py --threads 4`  | number of BLAS threads (default 1, see below)              |

Each experiment can also be run on its own, e.g.
`python -m experiments.exp1_newton_schulz`. The sanity checks run with
`python tests/test_core.py`.

### Outputs

Existing outputs are overwritten.

| file                                    | content                                                         | experiment |
|-----------------------------------------|-----------------------------------------------------------------|------------|
| `figures/fig1_newton_schulz.pdf`        | (a) scalar maps $p_3$, $p_5$; (b) polar error vs. iteration      | 1          |
| `figures/fig2_runtime.pdf`              | runtime vs. matrix size, iterations and SVD                      | 2          |
| `figures/fig3_training.pdf`             | (a) training loss vs. epoch; (b) loss vs. learning rate          | 3          |
| `tables/table1_newton_schulz.{csv,tex}` | Table I: polar error after 5 and 40 steps, float64 and float32   | 1          |
| `tables/table2_runtime.{csv,tex}`       | runtimes and errors behind Fig. 2                                | 2          |
| `tables/table3_training.{csv,tex}`      | Table II: results at the best learning rate                      | 3          |
| `results/exp1_quintic_band.txt`         | $p_5(1)$ and the band $[0.682, 1.134]$ of the quintic iterates   | 1          |
| `results/exp3_training.npz`             | all training histories                                           | 3          |
| `results/environment.txt`               | Python/package versions and platform of the last run             | –          |

### Reproducibility notes

* All random numbers come from `numpy.random.default_rng` seeded from
  `muon_ns/config.SEED`; every experiment has its own fixed seed offset, so
  experiments can be run in any order.
* `RUNME.py` pins the BLAS thread count (default 1) before importing NumPy, so
  floating-point results are identical from run to run on the same machine.
* **Runtimes** (Fig. 2, `table2_runtime.csv`) depend on hardware, BLAS, and
  load, and differ slightly between runs and machines; all **errors** and
  **training results** are deterministic.

### Data

Experiments 1 and 2 use synthetic matrices only. Experiment 3 uses the
"digits" data set that ships with scikit-learn (`sklearn.datasets.load_digits`:
1797 8×8 images of handwritten digits, a copy of the test set of the UCI
*Optical Recognition of Handwritten Digits* data set). Nothing is downloaded.


## Repository layout

```
RUNME.py                 entry point: regenerates all figures and tables
requirements.txt         pinned Python dependencies
muon_ns/                 library code
  iterations.py          cubic / quintic Newton–Schulz iterations, scalar maps
  matrices.py            test matrices with prescribed singular values
  metrics.py             SVD reference polar factor, error measures
  network.py             small MLP: forward pass, backpropagation, training loop
  optimizers.py          SGD with momentum, Adam, Muon
  timing.py              median wall-clock timing
  plotting.py, tables.py figure style / PDF export, CSV + LaTeX tables
  config.py              seed, output paths, all experiment parameters
experiments/
  exp1_newton_schulz.py  1: accuracy of the iterations (float64 / float32)
  exp2_cost.py           2: runtime against the SVD
  exp3_training.py       3: training a small network with five optimizers
tests/test_core.py       sanity checks (python tests/test_core.py)
report/                  LaTeX source of the report
figures/ tables/ results/  generated outputs
```


## Code provenance

All code in this repository was written for this project.


## Author

Wenlan Gu
* affiliation: New York University (USA)


## References

* K. Jordan, Y. Jin, V. Boza, J. You, F. Cesista, L. Newhouse, and
  J. Bernstein, "Muon: An optimizer for hidden layers in neural networks,"
  2024. <https://kellerjordan.github.io/posts/muon/>
* N. J. Higham, "Computing the polar decomposition—with applications,"
  *SIAM J. Sci. Stat. Comput.* 7(4) (1986) 1160–1174.
  [doi:10.1137/0907079](https://doi.org/10.1137/0907079)
* N. J. Higham, *Functions of Matrices: Theory and Computation*, SIAM, 2008
  (Chapter 8).
* D. P. Kingma and J. Ba, "Adam: A method for stochastic optimization,"
  ICLR 2015. [arXiv:1412.6980](https://arxiv.org/abs/1412.6980)
