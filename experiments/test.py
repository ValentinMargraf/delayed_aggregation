from __future__ import annotations
import os
import sys
import torch
import pandas as pd

from py_experimenter.experimenter import PyExperimenter
from py_experimenter.result_processor import ResultProcessor

from experiments.hpo.lassobench_funcs import lasso_synthetic_simple, lasso_breast_cancer, lasso_diabetes
from run_bbob import run_bo
from test_functions import rosenbrock4, hartmann3, hartmann6, branin2, rescale, ackley
from hpo.rover import RoverReward, l2cost, create_large_domain
from hpo.robot_push import PushReward

from botorch.utils.sampling import draw_sobol_samples

device = torch.device("cpu")
dtype = torch.float64

rover_bounds = torch.stack([torch.full((60,), -0.1), torch.full((60,), 1.1)])  # shape (2, 60)


push_reward_func = PushReward()  # create an instance once

# 1. Create the domain
domain = create_large_domain(
    force_start=False,
    force_goal=False,
    start_miss_cost=l2cost,
    goal_miss_cost=l2cost
)

# 2. Extract required components
cost_fn = domain.cost_fn
start = domain.start
goal = domain.goal
traj = domain.traj
s_range = domain.s_range    # shape (2, d)

rover_reward_func = RoverReward(
    cost_fn=cost_fn,
    start=start,
    goal=goal,
    traj=traj,
    s_range=s_range,
    start_miss_cost=l2cost,
    goal_miss_cost=l2cost,
    force_start=False,
    force_goal=False
)
objective = {"branin2": {
            "func": lambda X: branin2(rescale(X, torch.tensor([[-5., 0.],
                                                               [10., 15.]])),
                                      noise_std=0.5),
            "dim": 2,
            "fmin": 0.397887,
            "bounds": torch.stack([torch.zeros(2), torch.ones(2)])
        },
        "robot": {
            "func": lambda X: push_reward_func(rescale(X, torch.tensor([[-5., -5., -10., -10., 2., 0., -5., -5., -10., -10., 2., 0., -5., -5.],
                                           [5.,  5.,  10., 10., 30., 2*torch.pi, 5., 5., 10., 10., 30., 2*torch.pi, 5., 5.]]))),
            "dim": 14,  # matches the 14 parameters of PushRewardObjective,
            "fmin": 0,
            "bounds": torch.stack([torch.zeros(14), torch.ones(14)])
        },
        "rover": {
            "func": lambda X: rover_reward_func(rescale(X, torch.tensor([[0] * 60,
                                                               [1] * 60]))),
            "dim": 60,
            "fmin": 0,
            "bounds": torch.stack([torch.zeros(60), torch.ones(60)])
        },
        "ackley50": {
            "func": lambda X: ackley(rescale(X, torch.tensor([[-32.768] * 50,
                                                               [32.768] * 50])),
                                      dim=50,
                                      noise_std=1e-3),
            "dim": 50,
            "fmin": 0.0,
            "bounds": torch.stack([torch.zeros(50), torch.ones(50)])
        },
"rosenbrock4": {
            "func": lambda X: rosenbrock4(rescale(X, torch.tensor([[-5., -5., -5., -5.],
                                                                   [5., 5., 5., 5.]])),
                                          noise_std=1e-3),
            "dim": 4,
            "fmin": 0.0,
            "bounds": torch.stack([torch.zeros(4), torch.ones(4)])
        },
"lasso_synthetic_simple": {
    "func": lambda X: lasso_synthetic_simple(
        rescale(
            X,
            torch.stack([
                -1.0 * torch.ones(60),
                 1.0 * torch.ones(60)
            ])
        )
    ),
    "dim": 60,   # typically bench_dim = LassoBench.SyntheticBenchmark(...).n_features
    "fmin": 0.0,         # LassoBench returns a positive regression loss
    "bounds": torch.stack([torch.zeros(60), torch.ones(60)])
},
"lasso_breast_cancer": {
    "func": lambda X: lasso_breast_cancer(
        rescale(
            X,
            torch.stack([
                -1.0 * torch.ones(10),
                 1.0 * torch.ones(10)
            ])
        )
    ),
    "dim": 10,
    "fmin": None,
    "bounds": torch.stack([torch.zeros(10), torch.ones(10)])
},

"lasso_diabetes": {
    "func": lambda X: lasso_diabetes(
        rescale(
            X,
            torch.stack([
                -1.0 * torch.ones(8),
                 1.0 * torch.ones(8)
            ])
        )
    ),
    "dim": 8,
    "fmin": None,
    "bounds": torch.stack([torch.zeros(8), torch.ones(8)])
},
}

obj_info = objective["lasso_diabetes"]
obj_info = objective["branin2"]

func, dim, fmin, bounds = obj_info["func"], obj_info["dim"], obj_info["fmin"], obj_info["bounds"]

# BO loop settings
n_iters = {1: 50, 2: 77, 3: 88, 4: 100, 14: 170, 6: 134, 8: 140, 10: 160, 50:303, 60:330}
initial_samples = {dim: int(0.2 * n_iters[dim]) for dim in n_iters}
n_iter = n_iters[dim]
n_init = initial_samples[dim]
num_gp_samples = 16
print("NINIIIIIIIIIIIT ," , n_init)


# Draw Sobol samples
X_init = draw_sobol_samples(
    bounds=bounds.to(dtype=dtype, device=device),
    n=n_init,  # number of initial points
    q=1,  # one point at a time
    seed=2
).squeeze(1)  # shape [n_init, dim]

# Evaluate the objective at Sobol points
Y_init = func(X_init).unsqueeze(-1)

# Run BO
for method in  [
              #  "Expected Improvement",
               # "Standard UCB",
    "Pick median AF"
               # "Standard UCB (beta=2)",
               # "Fully bayesian",
               # "Fully bayesian median",
               # "Aggregation UCB",
               # "Aggregation min",
                #"Aggregation max",
                #"SAASBO",
               # "Aggregation median",
                #"SD lowest variance",
                #"SD Median",
              #  "SD G Median",
               # "SD best mean",
              #  "SD Mean"
                ]:
    print("METHOD ", method)
    best_values = run_bo(func, X_init, Y_init, bounds, n_iter=100, num_gp_samples=num_gp_samples, method=method, acqfunc="UCB", alpha_cut=0.0, hyperprior="saasbo")
    print("best", best_values)
    print("min ", min(best_values))
