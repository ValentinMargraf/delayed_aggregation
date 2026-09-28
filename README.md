# Deferred Aggregation in Hierarchical Bayesian Optimization

Official code for the NeurIPS 2026 paper

> **Deferred Aggregation in Hierarchical Bayesian Optimization**

Hierarchical Bayesian optimization fits an ensemble of $M$ surrogate models (e.g., GPs whose
hyperparameters are drawn from a hyperprior). The ensemble can be aggregated at three stages:

| Level | Aggregates... | Methods in this repo |
|---|---|---|
| **Model level** | the predictive distributions | F.B. mean, F.B. median |
| **Acquisition level** | the acquisition function values | mean $\mathcal{Q}$, median $\mathcal{Q}$, UCB $\mathcal{Q}$ |
| **Decision level** (ours) | the $M$ maximizers of the per-model acquisition functions | medoid $\mathcal{X}$ |

Everything is implemented in [BoTorch](https://botorch.org/). All hierarchical methods use $M = 16$ models.

---

## Installation

Python >= 3.10.

```bash
pip install -r requirements.txt
# LassoBench (only needed for the real-world Lasso benchmarks)
pip install git+https://github.com/ksehic/LassoBench.git
```

---

## Repository structure

```
experiments/
├── run_bbob.py                 # the BO loop (run_bo) with every method
├── acquisition_functions.py    # AF-level and decision-level aggregation
├── gaussian_process_models.py  # hyperpriors (BoTorch RBF, SAASBO), NUTS sampling, GP ensembles
├── test_functions.py           # synthetic benchmark functions
├── hpo/                        # real-world benchmarks (LassoBench, robot pushing, rover)
├── synth_func_experimenter.py          # low-dimensional synthetic benchmarks
├── high_dim_synth_func_experimenter.py # high-dimensional synthetic benchmarks
├── hpo_func_experimenter.py            # real-world benchmarks
├── gp_experimenter.py                  # toy example (GP samples)
├── operator_ablation.py        # decision-level operator ablation (self-contained, CSV output)
├── significance.py             # Wilcoxon + Holm tests, average ranks, Friedman test
├── configs/                    # py_experimenter configurations
└── eval_*.ipynb                # notebooks that produce the paper figures
```

### Method names in the code vs. the paper

| Code (`method=`) | Paper |
|---|---|
| `SD Median` | **medoid $\mathcal{X}$** (decision level, ours) |
| `Fully bayesian` | F.B. mean |
| `Fully bayesian median` | F.B. median |
| `SAASBO` | mean $\mathcal{Q}$ |
| `Aggregation median` | median $\mathcal{Q}$ |
| `Aggregation UCB` | UCB $\mathcal{Q}$ |
| `Expected Improvement`, `Standard UCB`, `Standard UCB (beta=2)` | single GP (EI, UCB with $\beta \in \{1, 2\}$) |
| `ABL medoid` / `ABL geomedian` / `ABL xmedian` / `ABL trimmed` | decision-level operators in the ablation |

The acquisition function (`acq_func`) is `UCB` or `EI`. Hyperpriors (`hyperprior`) are
`default_botorch_rbf` (low-dimensional synthetic benchmarks) and `saasbo` (high-dimensional and real-world benchmarks).

---

## Reproducing the experiments

All commands are run from inside `experiments/`, because the config paths are relative:

```bash
cd experiments
```

### Main benchmarks (py_experimenter + MySQL)

The benchmark runners store their results in a MySQL database via
[py_experimenter](https://tornede.github.io/py_experimenter/). Put your database credentials into
`configs/db_conf.yml`. Each runner is used in two steps:

```bash
python synth_func_experimenter.py setup     # 1) fill the experiment table (the paper's grid)
python synth_func_experimenter.py 0 0       # 2) execute open experiments (<job_id> <task_id>)
```

Step 2 can be started many times in parallel (e.g., as a SLURM array). Every worker picks up open experiments from the table.

Every configuration is run with **30 random seeds** (seeds 0–29). The seed sets the Sobol initial design and the torch RNG.

| Paper section | Runner | Benchmarks |
|---|---|---|
| Toy example | `gp_experimenter.py` | 1D GP samples with misspecified lengthscales |
| Synthetic test functions (+ appendix) | `synth_func_experimenter.py` | Levy3, Rosenbrock4, Ackley6 (main); Branin, Hartmann, Ackley, Levy, Rastrigin, Griewank (appendix) |
| High-dimensional synthetic functions | `high_dim_synth_func_experimenter.py` | Levy32, Ackley50, Griewank50 |
| Real-world benchmarks (+ appendix) | `hpo_func_experimenter.py` | Lasso Breast Cancer, robot pushing (14D), rover (60D) (main); Lasso Diabetes, Lasso synthetic (appendix) |

The paper's figures come from the notebooks `eval_gp.ipynb` (toy example), `eval_botorch.ipynb`
(low-dimensional), `eval_high_dim_botorch.ipynb` (high-dimensional) and `eval_hpo.ipynb` (real-world).

### Decision-level operator ablation (no database needed)

`operator_ablation.py` compares decision-level aggregation operators: medoid, geometric median,
coordinate-wise median and trimmed mean. It writes one CSV per run to `results/data/ablation/`
and skips runs that are already there, so it can be resumed.

```bash
python operator_ablation.py --smoke                                   # quick check: 1 seed, few iterations
python operator_ablation.py --benchmarks ackley6 --acqs EI,UCB --seeds 0-9
python operator_ablation.py --msweep --seeds 0-9                      # ensemble-size sweep over M
python operator_ablation.py --total                                   # print number of tasks in the full grid
python operator_ablation.py --task-id 17                              # run one task (e.g., SLURM array index)
```

Run `python operator_ablation.py --help` for all options.

### Statistical tests

```bash
python significance.py --acq UCB                  # paired Wilcoxon + Holm, avg. ranks, Friedman
python significance.py --acq UCB --with-fixed-ei  # also include the EI runs from operator_ablation.py
```

Raw results are not included in this repository. `significance.py` expects the result logs exported from the
database as `dataframes/{bbob,high_dim,hpo}/merged_results.csv` and the ablation CSVs in `results/data/ablation/`.
