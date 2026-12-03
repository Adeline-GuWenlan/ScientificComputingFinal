Numerical Accuracy and Cost of Newton–Schulz Orthogonalization in Muon
=======================================================================

Code, data, and results for the final project of MATH-GA.2043
*Scientific Computing* (NYU, Fall 2026).

The Muon optimizer replaces each matrix-valued momentum update $G$ by an
approximation of its orthogonal polar factor $Q_\star = UV^\top$ (from the
thin SVD $G = U\Sigma V^\top$), computed with a few steps of a Newton–Schulz
iteration. This package compares

* the classical **cubic** Newton–Schulz iteration,
  $p_3(s) = \tfrac32 s - \tfrac12 s^3$, and
* Muon's **quintic** iteration,
  $p_5(s) = 3.4445\,s - 4.7750\,s^3 + 2.0315\,s^5$,

against an SVD reference, in terms of accuracy (relative polar-factor error
and orthogonality defect), behaviour in float32 vs float64, and CPU runtime.
Both iterations are implemented from scratch in NumPy; library QR is used only
to generate test matrices and library SVD only as the reference / baseline.


## Dependencies and Installation

Results in the report were computed on a MacBook Pro with an Apple M3 Pro
processor running macOS 26.6.2, with

* Python 3.12.7
* NumPy 1.26.4 (OpenBLAS 0.3.23)
* Matplotlib 3.9.2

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

This regenerates **every figure and table** in the report (about 20 seconds
on the machine above; almost all of it is the timing experiment). Options:

| command                        | effect                                             |
|--------------------------------|----------------------------------------------------|
| `python RUNME.py --quick`      | 5 instead of 30 timing repeats (≈ 7 s)             |
| `python RUNME.py --only 1 2`   | run only the listed experiments (0, 1, 2, 3)       |
| `python RUNME.py --threads 4`  | number of BLAS threads (default 1, see below)      |

Each experiment can also be run on its own, e.g.
`python -m experiments.exp1_convergence`.

### Outputs

Existing outputs are overwritten.

| file                                   | content                                                        | experiment |
|----------------------------------------|----------------------------------------------------------------|------------|
| `figures/fig1_scalar_maps.pdf`         | scalar maps $p_3, p_5$ and their iterates                      | 0          |
| `figures/fig2_polar_error.pdf`         | polar error vs. iteration, 3 spectra × 5 condition numbers     | (i)        |
| `figures/fig3_orthogonality_defect.pdf`| orthogonality defect vs. iteration                             | (i)        |
| `figures/fig4_singular_values.pdf`     | singular-value trajectories vs. scalar-map prediction          | (i)        |
| `figures/fig5_precision.pdf`           | float32 vs. float64 error curves                               | (ii)       |
| `figures/fig6_runtime.pdf`             | median runtime vs. $n$ for $m/n \in \{1, 4\}$                  | (iii)      |
| `figures/fig7_error_vs_runtime.pdf`    | error vs. runtime at $n = 256$                                 | (iii)      |
| `tables/table1_quintic_band.{csv,tex}` | long-run band of the quintic scalar iteration                  | 0          |
| `tables/table2_convergence.{csv,tex}`  | error after 5, 10, 20, 40 steps                                | (i)        |
| `tables/table3_precision.{csv,tex}`    | final / best error per precision                               | (ii)       |
| `tables/table4_cost.{csv,tex}`         | runtimes and errors                                            | (iii)      |
| `results/environment.txt`              | Python/NumPy/BLAS versions and platform of the last run         | –          |
| `results/*.npz`                        | raw error histories and individual timings                     | (i), (iii) |

### Reproducibility notes

* All random matrices come from `numpy.random.default_rng` seeded from
  `muon_ns/config.SEED`; every experiment has its own fixed seed offset, so
  experiments can be run in any order.
* `RUNME.py` pins the BLAS thread count (default 1) before importing NumPy, so
  floating-point results are identical from run to run on the same machine.
* **Runtimes** (fig. 6, fig. 7 x-axis, table 4) depend on hardware, BLAS, and
  load, and will differ slightly between runs and machines; all **errors**
  are deterministic.
* No external data is required: all test matrices are synthetic.


## Repository layout

```
RUNME.py                 entry point: regenerates all figures and tables
requirements.txt         pinned Python dependencies
muon_ns/                 library code
  iterations.py          cubic / quintic Newton–Schulz iterations, scalar maps
  matrices.py            test matrices with prescribed singular values
  metrics.py             SVD reference polar factor, error measures
  timing.py              median wall-clock timing
  plotting.py, tables.py figure style / PDF export, CSV + LaTeX tables
  config.py              seed, output paths, all experiment parameters
experiments/
  exp0_scalar_maps.py    background: scalar dynamics of p3 and p5
  exp1_convergence.py    (i)   spectrum and convergence
  exp2_precision.py      (ii)  float32 vs float64
  exp3_cost.py           (iii) runtime and error vs runtime
tests/test_core.py       sanity checks (python tests/test_core.py)
report/                  LaTeX source of the report
figures/ tables/ results/  generated outputs
```


## Code provenance

All code in this repository was written for this project.
<!-- TODO: if code is adapted from the MACE/Muon research code base, list the
files and their origin here. -->


## Author

Wenlan Gu
* affiliation: New York University (USA)


## References

* N. J. Higham, "Computing the polar decomposition—with applications,"
  *SIAM J. Sci. Stat. Comput.* 7(4) (1986) 1160–1174.
  [doi:10.1137/0907079](https://doi.org/10.1137/0907079)
* K. Jordan, Y. Jin, V. Boza, J. You, F. Cesista, L. Newhouse, and
  J. Bernstein, "Muon: An optimizer for hidden layers in neural networks,"
  2024. <https://kellerjordan.github.io/posts/muon/>
