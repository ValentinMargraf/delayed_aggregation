"""
Decision-level aggregation operator ablation.

Compares decision-level aggregation operators over the candidate maximizers:
  - medoid           (true medoid: argmin_x in X* of sum_j ||x - x_j||)
  - geometric_median (Weiszfeld consensus, snapped to nearest candidate)
  - coordinate_median(X-median = the paper's plotted "SD Median", snapped)
  - trimmed_mean     (25% trimmed centroid, snapped)

All operators correctly thread the acquisition function (EI or UCB), fixing the
bug where decision-level methods always used UCB internally.

Benchmarks: Ackley6 (BoTorch RBF), Ackley50 / Levy32 (SAASBO), Rover60 (SAASBO).
Also an M-sweep block: Ackley6 under UCB with the paper's coordinate-median
operator at M=32, paired against the M=16 runs from the main grid.

Self-contained + resumable: writes one tidy CSV per run to
results/data/ablation/, skips runs whose CSV already exists.

Usage examples:
  python operator_ablation.py --smoke               # 1 seed, 6 iters, ackley6 only
  python operator_ablation.py --benchmarks ackley6 --acqs EI --seeds 0-29
  python operator_ablation.py --msweep --seeds 0-29 # M-sweep block
  python operator_ablation.py                       # full grid (heavy!)
"""
import argparse
import math
import os
import time

import numpy as np
import pandas as pd
import torch
from botorch.utils.sampling import draw_sobol_samples

from test_functions import (ackley, levy, griewank, rosenbrock4, hartmann3,
                            hartmann6, branin2, rastrigin, rescale)
from run_bbob import run_bo
import acquisition_functions as AF

HERE = os.path.dirname(os.path.abspath(__file__))
# ABLATION_OUTDIR redirects results elsewhere -- used by the cluster timing probe
# so that truncated runs cannot be mistaken for finished ones by the resume logic.
OUTDIR = os.environ.get("ABLATION_OUTDIR",
                        os.path.join(HERE, "results", "data", "ablation"))
dtype = torch.float64

OPERATORS = {
    # AF-level mean aggregation -- not a decision-level operator, but dispatchable
    # here so the EI-vs-LogEI ablation can run both arms through one runner. It is
    # the only method whose target genuinely changes under LogEI (mean does not
    # commute with a monotone transform; median/min/max do).
    "meanq": "SAASBO",
    "medoid": "ABL medoid",
    "geomedian": "ABL geomedian",
    "xmedian": "ABL xmedian",
    "trimmed": "ABL trimmed",
    "fbmean": "Fully bayesian",
    "fbmedian": "Fully bayesian median",
    "medianaf": "Aggregation median",
    # single-GP baselines -- run_bo's early branch on these method names ignores
    # num_gp_samples/hyperprior entirely, so M/hyperprior are passed but unused
    "ucb1": "Standard UCB",              # beta=1
    "ucb2": "Standard UCB (beta=2)",
    "eisingle": "Expected Improvement",
}

# methods where "op" IS the acqfunc (no UCB/EI crossing -- the method name
# already fixes it); everything else in OPERATORS is crossed with acqfunc
SINGLE_GP_OPS = ["ucb1", "ucb2", "eisingle"]
ENSEMBLE_OPS = ["fbmean", "fbmedian", "meanq", "medianaf", "medoid", "trimmed", "xmedian"]


def n_iter_for(dim):
    return math.ceil(20 + 40 * math.sqrt(dim))


def n_init_for(dim):
    return math.floor(0.2 * n_iter_for(dim))


# ---- benchmark builders: name -> dict(func, dim, fmin, bounds, hyperprior) ----
def build_ackley(dim, prior):
    b = 32.768
    func = (lambda X: ackley(rescale(X, torch.tensor([[-b] * dim, [b] * dim])),
                             dim=dim, noise_std=1e-3))
    return dict(func=func, dim=dim, fmin=0.0,
                bounds=torch.stack([torch.zeros(dim), torch.ones(dim)]),
                hyperprior=prior)


def build_levy(dim, prior, opt_at=0.55):
    """Levy on a box of width 20. Its optimum sits at the raw point (1,...,1);
    `opt_at` is where that lands in the [0,1]^d search space the BO loop sees.

    The default 0.55 reproduces the paper's [-10, 10] box, i.e. an optimum
    essentially at the centre of the search space. Passing a larger value
    slides the box to move the optimum off-centre, which is the control for the
    meta-review's point that a medoid of randomly sampled candidates lands near
    the centre anyway and so is flattered by centred test problems.
    """
    width = 20.0
    lo = 1.0 - opt_at * width          # so that (1 - lo) / width == opt_at
    func = (lambda X: levy(rescale(X, torch.tensor([[lo] * dim, [lo + width] * dim])),
                           dim=dim, noise_std=1e-3))
    return dict(func=func, dim=dim, fmin=0.0,
                bounds=torch.stack([torch.zeros(dim), torch.ones(dim)]),
                hyperprior=prior)


def build_hartmann6(prior):
    # native domain is already [0,1]^6 -- no rescale -- and its optimum is
    # genuinely off-centre (||x* - centre|| = 0.57), unlike Ackley/Griewank/Levy.
    return dict(func=lambda X: hartmann6(X, noise_std=1e-3), dim=6, fmin=-3.32237,
                bounds=torch.stack([torch.zeros(6), torch.ones(6)]),
                hyperprior=prior)


def build_hartmann3(prior):
    # native domain [0,1]^3; box, noise and fmin copied from synth_func_experimenter
    return dict(func=lambda X: hartmann3(X, noise_std=1e-3), dim=3, fmin=-3.86278,
                bounds=torch.stack([torch.zeros(3), torch.ones(3)]),
                hyperprior=prior)


def build_branin2(prior):
    b = torch.tensor([[-5., 0.], [10., 15.]])
    return dict(func=lambda X: branin2(rescale(X, b), noise_std=1e-3), dim=2,
                fmin=0.397887,
                bounds=torch.stack([torch.zeros(2), torch.ones(2)]),
                hyperprior=prior)


def build_griewank(dim, prior):
    b = 600.0
    func = (lambda X: griewank(rescale(X, torch.tensor([[-b] * dim, [b] * dim])),
                               dim=dim, noise_std=1e-3))
    return dict(func=func, dim=dim, fmin=0.0,
                bounds=torch.stack([torch.zeros(dim), torch.ones(dim)]),
                hyperprior=prior)


def build_rastrigin(dim, prior):
    b = 5.12                       # matches synth_func_experimenter's box exactly
    func = (lambda X: rastrigin(rescale(X, torch.tensor([[-b] * dim, [b] * dim])),
                                dim=dim, noise_std=1e-3))
    return dict(func=func, dim=dim, fmin=0.0,
                bounds=torch.stack([torch.zeros(dim), torch.ones(dim)]),
                hyperprior=prior)


def build_rosenbrock4(prior):
    b = 5.0
    func = (lambda X: rosenbrock4(rescale(X, torch.tensor([[-b] * 4, [b] * 4])),
                                  noise_std=1e-3))
    return dict(func=func, dim=4, fmin=0.0,
                bounds=torch.stack([torch.zeros(4), torch.ones(4)]),
                hyperprior=prior)


# ---- real-world benchmarks: boxes copied verbatim from hpo_func_experimenter ----
def build_robot(prior):
    from hpo.robot_push import PushReward
    push = PushReward()
    lo = torch.tensor([-5., -5., -10., -10., 2., 0., -5., -5., -10., -10., 2., 0., -5., -5.])
    hi = torch.tensor([5., 5., 10., 10., 30., 2*torch.pi, 5., 5., 10., 10., 30., 2*torch.pi, 5., 5.])
    return dict(func=lambda X: push(rescale(X, torch.stack([lo, hi]))), dim=14, fmin=0.0,
                bounds=torch.stack([torch.zeros(14), torch.ones(14)]), hyperprior=prior)


def build_lasso_breast_cancer(prior):
    # needs breast-cancer_scale_data.npy / breast-cancer_target.npy in the CWD
    from hpo.lassobench_funcs import lasso_breast_cancer
    b = torch.stack([-1.0 * torch.ones(10), 1.0 * torch.ones(10)])
    return dict(func=lambda X: lasso_breast_cancer(rescale(X, b)), dim=10, fmin=0.0,
                bounds=torch.stack([torch.zeros(10), torch.ones(10)]), hyperprior=prior)


def build_rover():
    # heavy imports; only pulled in when rover is actually requested
    from hpo.rover import RoverReward, l2cost, create_large_domain
    domain = create_large_domain(force_start=False, force_goal=False,
                                 start_miss_cost=l2cost, goal_miss_cost=l2cost)
    rover_reward_func = RoverReward(
        cost_fn=domain.cost_fn, start=domain.start, goal=domain.goal,
        traj=domain.traj, s_range=domain.s_range,
        start_miss_cost=l2cost, goal_miss_cost=l2cost,
        force_start=False, force_goal=False)
    func = (lambda X: rover_reward_func(rescale(X, torch.tensor([[0] * 60, [1] * 60]))))
    return dict(func=func, dim=60, fmin=0.0,
                bounds=torch.stack([torch.zeros(60), torch.ones(60)]),
                hyperprior="saasbo")


def build_svm_ctscan():
    from hpo.svm_ctscan import svm_ctscan
    dim = 20
    func = (lambda X: svm_ctscan(X))    # X already in [0,1]^20, no rescale needed
    return dict(func=func, dim=dim, fmin=0.0,
                bounds=torch.stack([torch.zeros(dim), torch.ones(dim)]),
                hyperprior="saasbo")


def build_swimmer():
    from hpo.mujoco_policy import swimmer
    dim = 16
    func = (lambda X: swimmer(X))
    return dict(func=func, dim=dim, fmin=0.0,
                bounds=torch.stack([torch.zeros(dim), torch.ones(dim)]),
                hyperprior="saasbo")


def build_hopper():
    from hpo.mujoco_policy import hopper
    dim = 33
    func = (lambda X: hopper(X))
    return dict(func=func, dim=dim, fmin=0.0,
                bounds=torch.stack([torch.zeros(dim), torch.ones(dim)]),
                hyperprior="saasbo")


def build_rover_small():
    # same RoverReward/simulator as build_rover, smaller trajectory preset
    # (n_points=10 -> dim=20 vs. the large domain's n_points=30 -> dim=60) --
    # a moderate real-world dimension between breast_cancer/robot (10/14) and
    # the existing rover (60).
    from hpo.rover import RoverReward, l2cost, create_small_domain
    domain = create_small_domain()
    rover_reward_func = RoverReward(
        cost_fn=domain.cost_fn, start=domain.start, goal=domain.goal,
        traj=domain.traj, s_range=domain.s_range,
        start_miss_cost=l2cost, goal_miss_cost=l2cost,
        force_start=False, force_goal=False)
    dim = domain.traj.param_size
    func = (lambda X: rover_reward_func(rescale(X, torch.tensor([[0] * dim, [1] * dim]))))
    return dict(func=func, dim=dim, fmin=0.0,
                bounds=torch.stack([torch.zeros(dim), torch.ones(dim)]),
                hyperprior="saasbo")


BENCHMARKS = {
    # low-dimensional, BoTorch RBF hyperprior
    "levy3":       lambda: build_levy(3, "default_botorch_rbf"),
    "rosenbrock4": lambda: build_rosenbrock4("default_botorch_rbf"),
    "ackley6":     lambda: build_ackley(6, "default_botorch_rbf"),
    # high-dimensional, SAASBO hyperprior
    "levy32":      lambda: build_levy(32, "saasbo"),
    "griewank50":  lambda: build_griewank(50, "saasbo"),
    "ackley50":    lambda: build_ackley(50, "saasbo"),
    "rover":       build_rover,
    # --- off-centre controls for the meta-review's centrality point ---
    # hartmann6: ||x* - centre|| = 0.57 vs 0.47 for a medoid of 16 uniform
    # candidates. levy32_off: same function/dim as levy32 but the box is slid so
    # the optimum sits at 0.8 per coordinate -> ||x* - centre|| = 1.70 vs 1.43.
    # Both put the optimum outside the radius the medoid gravitates to.
    "hartmann6":   lambda: build_hartmann6("default_botorch_rbf"),
    "levy32_off":  lambda: build_levy(32, "saasbo", opt_at=0.8),
    # --- appendix benchmarks, both hyperpriors, for the corrected-EI sweep ---
    # Boxes and noise copied from synth_func_experimenter so these runs are
    # directly comparable with the logged baselines: ackley [-32.768]^d,
    # rastrigin [-5.12]^d, levy [-10, 10]^d, noise_std 1e-3 throughout.
    "ackley3":         lambda: build_ackley(3, "default_botorch_rbf"),
    "ackley3_saas":    lambda: build_ackley(3, "saasbo"),
    "rastrigin4":      lambda: build_rastrigin(4, "default_botorch_rbf"),
    "rastrigin4_saas": lambda: build_rastrigin(4, "saasbo"),
    "levy6":           lambda: build_levy(6, "default_botorch_rbf"),
    "levy6_saas":      lambda: build_levy(6, "saasbo"),
    # real-world (SAASBO only, as in the paper)
    "robot":               lambda: build_robot("saasbo"),
    "lasso_breast_cancer": lambda: build_lasso_breast_cancer("saasbo"),
    "rover_small":         build_rover_small,
    "svm_ctscan":          build_svm_ctscan,
    "swimmer":             build_swimmer,
    "hopper":              build_hopper,
    "branin2":         lambda: build_branin2("default_botorch_rbf"),
    "branin2_saas":    lambda: build_branin2("saasbo"),
    "hartmann3":       lambda: build_hartmann3("default_botorch_rbf"),
    "hartmann3_saas":  lambda: build_hartmann3("saasbo"),
    "hartmann6_saas":  lambda: build_hartmann6("saasbo"),
}


def csv_path(bench, acq, op, M, seed):
    return os.path.join(OUTDIR, f"{bench}__{acq}__{op}__M{M}__seed{seed}.csv")


def ckpt_path(bench, acq, op, M, seed):
    """Per-iteration state; lets an interrupted run continue where it stopped."""
    return os.path.join(OUTDIR, f"{bench}__{acq}__{op}__M{M}__seed{seed}__ckpt.npz")


def final_path(bench, acq, op, M, seed):
    """Final dataset + posterior hyperparameter draws of the fitted ensemble."""
    return os.path.join(OUTDIR, f"{bench}__{acq}__{op}__M{M}__seed{seed}__final.npz")


def diag_path(bench, acq, op, M, seed):
    return os.path.join(OUTDIR, f"{bench}__{acq}__{op}__M{M}__seed{seed}__diag.npz")


def _write_diag(records, out):
    """Dump the raw per-iteration ensemble geometry for offline analysis.

    Deliberately stores the maximizers themselves rather than pre-computed
    summary statistics, so the clustering analysis (which cluster structure,
    which linkage, which good-model threshold) can be chosen after the fact
    without re-running any BO.
    """
    if not records:
        return
    X = np.stack([r["candidates"] for r in records])          # (T, M, d)
    M = X.shape[1]
    loglik = np.full((len(records), M), np.nan)
    for t, r in enumerate(records):
        if r["loglik"] is not None:
            loglik[t] = np.asarray(r["loglik"], dtype=float)
    np.savez_compressed(
        out,
        candidates=X.astype(np.float32),                      # per-model maximizers
        x_next=np.stack([r["x_next"] for r in records]).astype(np.float32),
        loglik=loglik.astype(np.float32),                     # NaN where not scored
        n_train=np.array([r["n_train"] for r in records]),
        call=np.array([r["call"] for r in records]),
        operator=np.array([r["operator"] for r in records]),
        acqfunc=np.array([r["acqfunc"] for r in records]),
    )


def run_one(bench, acq, op, M, seed, n_iter_cap=None, diag=False):
    out = csv_path(bench, acq, op, M, seed)
    spec = BENCHMARKS[bench]()
    dim = spec["dim"]
    n_iter = n_iter_for(dim)
    if n_iter_cap is not None:
        n_iter = min(n_iter, n_iter_cap)
    n_init = n_init_for(dim)

    # A finished run is one whose CSV already reaches the requested budget. A run
    # stopped early (wall clock) or capped by a previous --n-iter-cap has a shorter
    # CSV and is CONTINUED from its checkpoint rather than skipped or restarted.
    # With --diag a finished run still needs redoing if its diagnostics are absent.
    if os.path.exists(out) and (not diag or os.path.exists(diag_path(bench, acq, op, M, seed))):
        try:
            have = len(pd.read_csv(out))
        except Exception:
            have = 0
        if have >= n_iter + 1:
            return "skip", 0.0
        print(f"[ablation] {bench} {acq} {op} seed{seed}: csv has {have} points, "
              f"target {n_iter + 1} -- continuing")

    torch.manual_seed(seed)
    X_init = draw_sobol_samples(bounds=spec["bounds"].to(dtype=dtype),
                                n=n_init, q=1, seed=seed).squeeze(1)
    Y_init = spec["func"](X_init).unsqueeze(-1)

    # ---- resume from a checkpoint if this run was interrupted ----
    # The checkpoint holds the accumulated (X, Y), the best-value history and the
    # torch RNG state. Handing (X, Y) back in as the initial design restores the
    # loop exactly: Y is re-standardised from the current data every iteration, so
    # nothing else carries over. `done` iterations are already in best_prefix.
    ck = ckpt_path(bench, acq, op, M, seed)
    best_prefix, done = [], 0
    if os.path.exists(ck):
        # Stage into temporaries and commit only once every step has succeeded.
        # A PARTIAL resume is worse than none: torch.set_rng_state is the step
        # most likely to fail when a checkpoint is carried between machines with
        # different torch builds, and if X_init/Y_init had already been
        # overwritten the run would continue from the checkpoint's data while
        # believing done == 0, silently writing a CSV of the wrong length.
        try:
            z = np.load(ck)
            done_ = int(z["iteration"])
            if done_ >= n_iter:
                return "skip", 0.0
            X_ck = torch.tensor(z["X"], dtype=dtype)
            Y_ck = torch.tensor(z["Y"], dtype=dtype)
            prefix_ = [float(v) for v in z["best_vals"]]
            torch.set_rng_state(torch.tensor(z["rng_state"], dtype=torch.uint8))
        except Exception as e:
            print(f"[ablation] WARNING: checkpoint unusable ({e}); restarting "
                  f"{bench} {acq} {op} seed{seed} from scratch")
        else:
            X_init, Y_init, best_prefix, done = X_ck, Y_ck, prefix_, done_
            print(f"[ablation] resuming {bench} {acq} {op} seed{seed} "
                  f"at iteration {done}/{n_iter}")

    AF.AGG_DIAG_SINK = [] if diag else None
    t0 = time.time()
    try:
        best_values = run_bo(spec["func"], X_init, Y_init, spec["bounds"],
                             n_iter=n_iter - done, num_gp_samples=M, method=OPERATORS[op],
                             acqfunc=acq, alpha_cut=0, hyperprior=spec["hyperprior"],
                             risk_aware_lam=1, checkpoint_path=ck,
                             final_state_path=final_path(bench, acq, op, M, seed),
                             iter_offset=done, best_prefix=best_prefix)
    finally:
        records, AF.AGG_DIAG_SINK = AF.AGG_DIAG_SINK, None
    elapsed = time.time() - t0
    if best_prefix:
        # run_bo restarts its history with the current best; drop that duplicate
        best_values = best_prefix + list(best_values)[1:]
    if diag:
        try:
            _write_diag(records, diag_path(bench, acq, op, M, seed))
        except Exception as e:
            print(f"[ablation] WARNING: diagnostics not written: {e}")

    best = [float(v) for v in best_values]
    regret = [float(v - spec["fmin"]) for v in best]
    df = pd.DataFrame({
        "benchmark": bench, "acq": acq, "operator": op, "M": M, "seed": seed,
        "iteration": list(range(len(best))), "best_value": best, "regret": regret,
    })
    os.makedirs(OUTDIR, exist_ok=True)
    df.to_csv(out, index=False)
    return "done", elapsed


def parse_seeds(s):
    if "-" in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


# ---------------------------------------------------------------------------
# Grid definitions. Python owns the grid so a SLURM array can decode a single
# integer task-id into one (benchmark, acq, operator, M, seed) run -- no bash/
# python drift. Ordering is fixed (row-major, seed fastest) so task-ids are
# stable across resubmissions.
# ---------------------------------------------------------------------------
# Operator comparison: three low-dim benchmarks plus one
# high-dim. All four are proven to complete inside the 23:59 wall clock.
# griewank50/ackley50 (d=50) are excluded -- 60 dispatched jobs produced no
# output, cause not yet diagnosed. hartmann6 and levy32_off remain available in
# BENCHMARKS via --benchmarks; they are the off-centre controls for the
# meta-review's centrality point and are not part of this array.
MAIN_BENCHMARKS = ["levy3", "rosenbrock4", "ackley6",       # low-dim (RBF prior)
                   "levy32_off"]                            # high-dim, off-centre optimum
# NOTE: "rover" is excluded from this grid -- it needs the editable `carps`
# package, which conda-pack cannot bundle. Deploy carps on the cluster
# separately, then re-add "rover" here (array 0-209) to fill those runs.
# UCB first: it is the AF the paper's headline numbers were actually generated
# with (the pre-fix decision-level path always used UCB regardless of the label),
# so the operator ablation under UCB is the relevant one.
# EI second, to quantify the decision-level EI degradation.
MAIN_ACQS = ["UCB", "EI"]
MAIN_OPS = ["xmedian", "trimmed", "geomedian"]  # the paper's operator + 2 alternatives
MAIN_SEEDS = list(range(10))
# M-sweep: ackley6 under UCB with the operator the paper actually plots
# (coordinate-wise median). M=16 already comes from the main UCB array, so only
# M=32 is run here and the pair forms the comparison. Two things ride on it:
# the M-vs-accuracy half of the iso-compute question, and the meta-review's
# centrality point -- a medoid concentrates more tightly at the centre as the
# candidate pool grows, so an edge that *widens* from M=16 to M=32 on a centred
# problem like ackley6 is evidence for that mechanism rather than against it.
MSWEEP_BENCH = "ackley6"
MSWEEP_ACQ = "UCB"
MSWEEP_OP = "xmedian"
MSWEEP_M = [32]
MSWEEP_SEEDS = list(range(10))


# ---------------------------------------------------------------------------
# EI-completion grid: the decision-level EI cells that have NO post-AF-fix runs.
# levy3 / rosenbrock4 / ackley6 / levy32 are already done; what is missing are the
# d>=50 benchmarks, which are exactly the cells the high-dimensional claim rests
# on. Ordering is OPERATOR-MAJOR so that the paper's plotted operator (xmedian =
# the corrected "SD Median") occupies indices 0-29 and completes first even if
# the rest of the grid is cut short by the wall clock.
# Extended 2026-08-03 from 10 -> 30 seeds; rover moved to REALWORLD_BENCHMARKS
# (it's real-world, not high-dim-synthetic) and levy32 added so all three
# high-dim-synthetic benchmarks (ackley50/griewank50/levy32) share one grid.
EI_BENCHMARKS = ["ackley50", "griewank50", "levy32"]
EI_OPS = ["xmedian", "trimmed", "geomedian"]
EI_SEEDS = list(range(30))


def build_ei_grid():
    grid = []
    for op in EI_OPS:
        for bench in EI_BENCHMARKS:
            for seed in EI_SEEDS:
                grid.append((bench, "EI", op, 16, seed))
    return grid


# ---------------------------------------------------------------------------
# UCB high-dim-synthetic seed extension (2026-08-03): bring ackley50/griewank50/
# levy32 UCB from 10 -> 30 seeds to match the corrected-EI target above.
# xmedian seeds 0-9 already exist in dataframes/high_dim (method="SD Median",
# pre-fix UCB was never miscoded, and the setup was verified byte-identical to
# this pipeline) -- so only 10-29 are new there. trimmed/geomedian never had ANY
# UCB runs for these benchmarks, so they need the full 0-29.
HIGHDIM_UCB_BENCHMARKS = ["ackley50", "griewank50", "levy32"]


def build_highdim_ucb_grid():
    grid = []
    for bench in HIGHDIM_UCB_BENCHMARKS:
        for seed in range(10, 30):
            grid.append((bench, "UCB", "xmedian", 16, seed))
        for op in ["trimmed", "geomedian"]:
            for seed in range(30):
                grid.append((bench, "UCB", op, 16, seed))
    return grid


# ---------------------------------------------------------------------------
# Operator ablation, broadened to every benchmark (2026-08-03): the "trimmed"
# operator (25%-trimmed-mean of candidates, snapped to nearest -- see
# _consensus_candidate in acquisition_functions.py) is the only alternative to
# the paper's xmedian that has NOT been run across the full suite. 10 seeds,
# both AFs, all benchmarks in BENCHMARKS -- fully resumable, so this mostly
# just fills gaps in benchmarks where a handful of trimmed seeds already exist
# (e.g. levy3/rosenbrock4/ackley6/levy32_off UCB have 5/10).
TRIMMED_ALL_BENCHMARKS = list(BENCHMARKS.keys())
TRIMMED_ALL_SEEDS = list(range(10))


def build_trimmed_all_grid():
    grid = []
    for bench in TRIMMED_ALL_BENCHMARKS:
        for acq in ["UCB", "EI"]:
            for seed in TRIMMED_ALL_SEEDS:
                grid.append((bench, acq, "trimmed", 16, seed))
    return grid


# ---------------------------------------------------------------------------
# New real-world benchmarks (2026-08-12): svm_ctscan (d=20, real UCI CT-scan
# data), swimmer (d=16, real MuJoCo physics), hopper (d=33, real MuJoCo
# physics). Full baseline suite: 3 single-GP configs (own AF, not crossed) +
# 7 ensemble methods x {UCB, EI} = 17 configs/benchmark. 5 seeds first (fast
# validity check, matches the stage2a/3 precedent) before committing to more.
NEW_REALWORLD_BENCHMARKS = ["svm_ctscan", "swimmer", "hopper"]
NEW_REALWORLD_SEEDS = list(range(5))


def build_new_realworld_grid():
    grid = []
    for bench in NEW_REALWORLD_BENCHMARKS:
        for seed in NEW_REALWORLD_SEEDS:
            for op in SINGLE_GP_OPS:
                grid.append((bench, "UCB", op, 16, seed))
            for op in ENSEMBLE_OPS:
                for acq in ["UCB", "EI"]:
                    grid.append((bench, acq, op, 16, seed))
    return grid


# ---------------------------------------------------------------------------
# LogEI ablation: is the EI story about EI's flatness?
# log is strictly monotone, so for the DECISION level the candidate set is
# unchanged in exact arithmetic -- any difference between the EI and LogEI arms is
# purely the optimizer coping better with flat regions, i.e. the flatness effect
# isolated. For AF-level MEAN aggregation the target genuinely changes (mean does
# not commute with log; mean-of-logEI is a geometric/log pool). Those two arms
# therefore separate "EI is numerically flat" from "linear pooling of EI values is
# structurally harmed".
# EI counterparts need no new runs: mean Q under EI exists in the logged results,
# and medoid under EI comes from the EI grid above.
# the low-dimensional appendix cells with no post-fix EI runs at all
# real-world corrected-EI grid: the three main-text panels with no post-fix runs.
# rover is d=60 (330 iterations) and by far the most expensive; lasso and robot are
# d=10/14 and comparable to the appendix cells.
# Extended 2026-08-03 from 10 -> 30 seeds: real-world UCB already has 22-30 seeds
# (dataframes/hpo, logged pre-fix -- UCB was never miscoded), so the corrected-EI
# arm should reach the same seed count for a fair paired comparison. All-resumable:
# reruns just skip whatever already exists under results/data/ablation/.
REALWORLD_BENCHMARKS = ["lasso_breast_cancer", "robot", "rover"]
REALWORLD_SEEDS = list(range(30))


def build_realworld_grid():
    return [(b, "EI", "xmedian", 16, s) for b in REALWORLD_BENCHMARKS
            for s in REALWORLD_SEEDS]


LOWDIM_BENCHMARKS = ["branin2", "branin2_saas", "hartmann3", "hartmann3_saas",
                     "hartmann6", "hartmann6_saas"]
LOWDIM_SEEDS = list(range(10))


def build_lowdim_grid():
    """Corrected-EI runs for branin2 / hartmann3 / hartmann6, both hyperpriors."""
    return [(b, "EI", "xmedian", 16, s) for b in LOWDIM_BENCHMARKS
            for s in LOWDIM_SEEDS]


LOGEI_BENCHMARKS = ["griewank50"]
LOGEI_OPS = ["xmedian", "meanq"]
LOGEI_SEEDS = list(range(5))


APPENDIX_BENCHMARKS = ["ackley3", "ackley3_saas", "rastrigin4", "rastrigin4_saas",
                       "levy6", "levy6_saas"]
APPENDIX_SEEDS = list(range(10))


def build_appendix_grid():
    """Corrected-EI runs for appendix benchmarks, both hyperpriors.

    Broadens the post-fix EI evidence beyond the four cells re-run so far, which
    is what lets the EI claim rest on the benchmark suite rather than on whichever
    cells were cheapest to repeat. All low-dimensional: ~1 h per run.
    """
    return [(b, "EI", "xmedian", 16, s) for b in APPENDIX_BENCHMARKS
            for s in APPENDIX_SEEDS]


def build_logei_grid():
    grid = []
    for op in LOGEI_OPS:
        for bench in LOGEI_BENCHMARKS:
            for seed in LOGEI_SEEDS:
                grid.append((bench, "LogEI", op, 16, seed))
    return grid


def build_main_grid():
    grid = []
    for bench in MAIN_BENCHMARKS:
        for acq in MAIN_ACQS:
            for op in MAIN_OPS:
                for seed in MAIN_SEEDS:
                    grid.append((bench, acq, op, 16, seed))
    return grid


def build_msweep_grid():
    return [(MSWEEP_BENCH, MSWEEP_ACQ, MSWEEP_OP, M, seed)
            for M in MSWEEP_M for seed in MSWEEP_SEEDS]


def main():
    ap = argparse.ArgumentParser()
    # --- SLURM array entrypoints (decode one integer into one run) ---
    ap.add_argument("--task-id", type=int, default=None,
                    help="run one job from the main grid by index")
    ap.add_argument("--msweep-task-id", type=int, default=None,
                    help="run one job from the M-sweep grid by index")
    ap.add_argument("--ei-task-id", type=int, default=None,
                    help="run one job from the EI-completion grid by index "
                         "(d>=50 benchmarks, post-AF-fix decision-level EI)")
    ap.add_argument("--ei-total", action="store_true",
                    help="print EI-completion-grid size and exit")
    ap.add_argument("--logei-task-id", type=int, default=None,
                    help="run one job from the LogEI ablation grid by index")
    ap.add_argument("--logei-total", action="store_true",
                    help="print LogEI-ablation-grid size and exit")
    ap.add_argument("--appendix-task-id", type=int, default=None,
                    help="run one job from the appendix corrected-EI grid by index")
    ap.add_argument("--appendix-total", action="store_true",
                    help="print appendix-grid size and exit")
    ap.add_argument("--lowdim-task-id", type=int, default=None,
                    help="run one job from the low-dim EI grid (branin2/hartmann3/"
                         "hartmann6, both priors) by index")
    ap.add_argument("--lowdim-total", action="store_true",
                    help="print low-dim-grid size and exit")
    ap.add_argument("--realworld-task-id", type=int, default=None,
                    help="run one job from the real-world EI grid by index")
    ap.add_argument("--realworld-total", action="store_true",
                    help="print real-world-grid size and exit")
    ap.add_argument("--highdim-ucb-task-id", type=int, default=None,
                    help="run one job from the high-dim-synthetic UCB seed-"
                         "extension grid by index")
    ap.add_argument("--highdim-ucb-total", action="store_true",
                    help="print high-dim-UCB-extension-grid size and exit")
    ap.add_argument("--trimmed-all-task-id", type=int, default=None,
                    help="run one job from the all-benchmarks trimmed-operator "
                         "grid by index")
    ap.add_argument("--trimmed-all-total", action="store_true",
                    help="print trimmed-all-grid size and exit")
    ap.add_argument("--newreal-task-id", type=int, default=None,
                    help="run one job from the svm_ctscan/swimmer/hopper full-"
                         "baseline grid by index")
    ap.add_argument("--newreal-total", action="store_true",
                    help="print svm_ctscan/swimmer/hopper grid size and exit")
    ap.add_argument("--total", action="store_true",
                    help="print main-grid size and exit (for array sizing)")
    ap.add_argument("--msweep-total", action="store_true",
                    help="print M-sweep-grid size and exit")
    # --- manual/explicit selection ---
    ap.add_argument("--benchmarks", default="ackley6,ackley50,levy32,rover")
    ap.add_argument("--acqs", default="EI,UCB")
    ap.add_argument("--ops", default="medoid,geomedian,xmedian,trimmed")
    ap.add_argument("--seeds", default="0-29")
    ap.add_argument("--M", type=int, default=16)
    ap.add_argument("--msweep", action="store_true")
    ap.add_argument("--smoke", action="store_true",
                    help="quick check: 1 seed, 6 iters, ackley6, all ops, EI")
    ap.add_argument("--n-iter-cap", type=int, default=None)
    ap.add_argument("--diag", action="store_true",
                    help="log per-model acquisition maximizers (+ periodic marginal "
                         "log-likelihoods) to a sidecar .npz for the Assumption 1 check")
    ap.add_argument("--diag-loglik-every", type=int, default=5,
                    help="score model quality every k-th iteration (maximizers are "
                         "always logged; only the log-likelihood costs anything)")
    args = ap.parse_args()
    AF.AGG_DIAG_LOGLIK_EVERY = max(1, args.diag_loglik_every)

    if args.total:
        print(len(build_main_grid())); return
    if args.msweep_total:
        print(len(build_msweep_grid())); return
    if args.ei_total:
        print(len(build_ei_grid())); return
    if args.logei_total:
        print(len(build_logei_grid())); return
    if args.appendix_total:
        print(len(build_appendix_grid())); return
    if args.lowdim_total:
        print(len(build_lowdim_grid())); return
    if args.realworld_total:
        print(len(build_realworld_grid())); return
    if args.highdim_ucb_total:
        print(len(build_highdim_ucb_grid())); return
    if args.trimmed_all_total:
        print(len(build_trimmed_all_grid())); return
    if args.newreal_total:
        print(len(build_new_realworld_grid())); return

    # single-job (SLURM array / task-farm rank) modes ---------------------
    if (args.task_id is not None or args.msweep_task_id is not None
            or args.ei_task_id is not None or args.logei_task_id is not None
            or args.appendix_task_id is not None or args.lowdim_task_id is not None
            or args.realworld_task_id is not None or args.highdim_ucb_task_id is not None
            or args.trimmed_all_task_id is not None or args.newreal_task_id is not None):
        if args.task_id is not None:
            grid, idx = build_main_grid(), args.task_id
        elif args.msweep_task_id is not None:
            grid, idx = build_msweep_grid(), args.msweep_task_id
        elif args.ei_task_id is not None:
            grid, idx = build_ei_grid(), args.ei_task_id
        elif args.logei_task_id is not None:
            grid, idx = build_logei_grid(), args.logei_task_id
        elif args.appendix_task_id is not None:
            grid, idx = build_appendix_grid(), args.appendix_task_id
        elif args.lowdim_task_id is not None:
            grid, idx = build_lowdim_grid(), args.lowdim_task_id
        elif args.realworld_task_id is not None:
            grid, idx = build_realworld_grid(), args.realworld_task_id
        elif args.highdim_ucb_task_id is not None:
            grid, idx = build_highdim_ucb_grid(), args.highdim_ucb_task_id
        elif args.trimmed_all_task_id is not None:
            grid, idx = build_trimmed_all_grid(), args.trimmed_all_task_id
        else:
            grid, idx = build_new_realworld_grid(), args.newreal_task_id
        if idx < 0 or idx >= len(grid):
            print(f"[ablation] task-id {idx} >= grid size {len(grid)}: no-op"); return
        bench, acq, op, M, seed = grid[idx]
        status, el = run_one(bench, acq, op, M, seed, n_iter_cap=args.n_iter_cap,
                             diag=args.diag)
        print(f"[ablation] task {idx}: {bench} {acq} {op} M{M} seed{seed} -> "
              f"{status} ({el:.1f}s)")
        return

    # batch modes (local) ------------------------------------------------
    jobs = []
    if args.smoke:
        for op in ["medoid", "geomedian", "xmedian", "trimmed"]:
            jobs.append(("ackley6", "EI", op, 16, 0, 6))
    elif args.msweep:
        for bench, acq, op, M, seed in build_msweep_grid():
            jobs.append((bench, acq, op, M, seed, args.n_iter_cap))
    else:
        for bench in args.benchmarks.split(","):
            for acq in args.acqs.split(","):
                for op in args.ops.split(","):
                    for seed in parse_seeds(args.seeds):
                        jobs.append((bench, acq, op, args.M, seed, args.n_iter_cap))

    print(f"[ablation] {len(jobs)} runs queued -> {OUTDIR}")
    t_start = time.time()
    done = skipped = 0
    for i, (bench, acq, op, M, seed, cap) in enumerate(jobs):
        status, el = run_one(bench, acq, op, M, seed, n_iter_cap=cap, diag=args.diag)
        if status == "skip":
            skipped += 1
        else:
            done += 1
            print(f"[{i+1}/{len(jobs)}] {bench} {acq} {op} M{M} seed{seed}: "
                  f"{el:.1f}s  (cum {(time.time()-t_start)/60:.1f} min)")
    print(f"[ablation] finished: {done} run, {skipped} skipped, "
          f"{(time.time()-t_start)/60:.1f} min total")


if __name__ == "__main__":
    main()
