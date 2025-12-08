from __future__ import annotations
import os
import sys
import torch
import pandas as pd

from py_experimenter.experimenter import PyExperimenter
from py_experimenter.result_processor import ResultProcessor

from run_bbob import run_bo
from test_functions import rosenbrock4, hartmann3, hartmann6, branin2, rescale, ackley6, rastrigin8, griewank10, \
    griewank3, rastrigin4#, rover_function
from botorch.utils.sampling import draw_sobol_samples

device = torch.device("cpu")
dtype = torch.float64

rover_bounds = torch.stack([torch.full((60,), -0.1), torch.full((60,), 1.1)])  # shape (2, 60)

objective = {"branin2": {
            "func": lambda X: branin2(rescale(X, torch.tensor([[-5., 0.],
                                                               [10., 15.]])),
                                      noise_std=0.5),
            "dim": 2,
            "fmin": 0.397887,
            "bounds": torch.stack([torch.zeros(2), torch.ones(2)])
        },

    "rover60": {
        "func": lambda X: rover_function(rescale(X, rover_bounds),
                                         noise_std=0),
        "dim": 60,
        "fmin": -5,
        "bounds": torch.stack([torch.zeros(60), torch.ones(60)])
    },
}

obj_info = objective["branin2"]
func, dim, fmin, bounds = obj_info["func"], obj_info["dim"], obj_info["fmin"], obj_info["bounds"]

# BO loop settings
n_iters = {1: 50, 2: 77, 3: 88, 4: 100, 6: 134, 8: 140, 10: 160, 60:50}
initial_samples = {dim: int(0.2 * n_iters[dim]) for dim in n_iters}
n_iter = n_iters[dim]
n_init = initial_samples[dim]
num_gp_samples = 16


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
             #   "Expected Improvement",
              #  "Standard UCB",
               # "Standard UCB (beta=2)",
               # "Fully bayesian",
                "Fully bayesian median",
                "Aggregation UCB",
                "Aggregation min",
                "Aggregation max",
                "SAASBO",
                "Aggregation median",
                "SD lowest variance",
                "SD Median",
                "SD G Median",
                "SD best mean",
                "SD Mean"
                ]:
    best_values = run_bo(func, X_init, Y_init, bounds, n_iter=1, num_gp_samples=num_gp_samples, method=method, acqfunc="EI", alpha_cut=0.0, hyperprior="saasbo")
    print("best", best_values)
