from __future__ import annotations
import os
import sys
import torch
import pandas as pd

from py_experimenter.experimenter import PyExperimenter
from py_experimenter.result_processor import ResultProcessor

from hpo.lassobench_funcs import lasso_synthetic_simple, lasso_breast_cancer, lasso_diabetes, lasso_synthetic_medium, \
    lasso_dna
from test_functions import  rescale, ackley
from hpo.rover import RoverReward, l2cost, create_large_domain
from hpo.robot_push import PushReward


from run_bbob import run_bo
from botorch.utils.sampling import draw_sobol_samples

device = torch.device("cpu")
dtype = torch.float64


rover_bounds = torch.stack([torch.full((60,), -0.1), torch.full((60,), 1.1)])  # shape (2, 60)





def run_config(config: dict, result_processor: ResultProcessor, custom_config: dict):
    """
    Runs a single Bayesian Optimization experiment given a configuration.
    """
    seed = int(config["seed"])
    func = config["testfunction"]

    acq_func = config["acq_func"]
    method = config["method"]

    alpha_cut = float(config["alpha_cut"])
    hyperprior =  config["hyperprior"]
    risk_aware_lam = float(config["risk_aware_lam"])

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
    s_range = domain.s_range  # shape (2, d)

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
    objectives = {
        #####################################
        ## HIGH DIM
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
            "dim": 60,  # typically bench_dim = LassoBench.SyntheticBenchmark(...).n_features
            "fmin": 0.0,  # LassoBench returns a positive regression loss
            "bounds": torch.stack([torch.zeros(60), torch.ones(60)])
        },

        "lasso_synthetic_medium": {
            "func": lambda X: lasso_synthetic_medium(
                rescale(
                    X,
                    torch.stack([
                        -1.0 * torch.ones(100),
                        1.0 * torch.ones(100)
                    ])
                )
            ),
            "dim": 100,  # typically bench_dim = LassoBench.SyntheticBenchmark(...).n_features
            "fmin": 0.0,  # LassoBench returns a positive regression loss
            "bounds": torch.stack([torch.zeros(100), torch.ones(100)])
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
        "lasso_dna": {
            "func": lambda X: lasso_dna(
                rescale(
                    X,
                    torch.stack([
                        -1.0 * torch.ones(180),
                        1.0 * torch.ones(180)
                    ])
                )
            ),
            "dim": 180,
            "fmin": None,
            "bounds": torch.stack([torch.zeros(180), torch.ones(180)])
        },
    }



    n_iters = {
        1: 60,
        2: 77,
        3: 90,
        4: 100,
        5: 110,
        6: 118,
        7: 126,
        8: 134,
        9: 140,
        10: 147,
        11: 153,
        12: 159,
        13: 165,
        14: 170,
        15: 175,
        16: 180,
        17: 185,
        18: 190,
        19: 195,
        20: 199,
        32: 247,
        50: 303,
        100: 420,
        60: 330,
        180: 557
    }
    initial_samples = {
        1: 12,
        2: 15,
        3: 18,
        4: 20,
        5: 22,
        6: 23,
        7: 25,
        8: 26,
        9: 28,
        10: 29,
        11: 30,
        12: 31,
        13: 33,
        14: 34,
        15: 35,
        16: 36,
        17: 37,
        18: 38,
        19: 39,
        20: 39,
        32: 49,
        50: 60,
        100: 84,
        180: 111,
        60: 66,
    }


    # Set random seed
    torch.manual_seed(seed)

    # Informative log
    print(f"[INFO] Running method '{method}' on test func'{func}' with seed {seed} "
          f"| Acquisition: {acq_func} | Alpha-cut: {alpha_cut} | hyperpriors: {hyperprior}")
    # Map config index to method name

    # Select objective
    obj_info = objectives[func]
    func, dim, bounds = obj_info["func"], obj_info["dim"], obj_info["bounds"]




    # BO loop settings
    n_iter = n_iters[dim]
    n_init = initial_samples[dim]
    num_gp_samples = 16



    # Draw Sobol samples
    X_init = draw_sobol_samples(
        bounds=bounds.to(dtype=dtype, device=device),
        n=n_init,  # number of initial points
        q=1,  # one point at a time
        seed=seed
    ).squeeze(1)  # shape [n_init, dim]

    # Evaluate the objective at Sobol points
    Y_init = func(X_init).unsqueeze(-1)

    # Run BO
    best_values = run_bo(func, X_init, Y_init, bounds, n_iter=n_iter, num_gp_samples=num_gp_samples, method=method, acqfunc=acq_func, alpha_cut=alpha_cut, hyperprior=hyperprior, risk_aware_lam=risk_aware_lam)

    best_values_list = [float(val) for val in best_values]

    #records = [{"best_value": val, "regret": r} for val, r in zip(best_values_list, regrets)]
    #result_processor.process_logs({"results": records})
    result_processor.process_logs({
        'results': {
            'best_value': str(best_values_list),
        }
    })



def run_parallel(variable: str, run_setup=False, reset_experiments=False):
    experimenter = PyExperimenter(
        experiment_configuration_file_path="configs/exp_hpo.yml",  # update path if needed
        database_credential_file_path="configs/db_conf.yml",
        name=variable,
        use_codecarbon=False
    )


    if run_setup:
        if reset_experiments:
            experimenter.reset_experiments( 'error' ,'running')
        else:

            # main paper: lasso_breast_cancer, robot, rover; appendix: the rest
            functions = ["lasso_breast_cancer", "robot", "rover",
                         "lasso_diabetes", "lasso_synthetic_simple", "lasso_synthetic_medium"]
            hyperpriors = [ "saasbo"] #"default_botorch_rbf" , "saasbo", "scorebo"] #, "scorebo" , "saasbo"] #, "botorch_default", "multimodal"]
            acq_funcs = [    "EI", "UCB" ] #,  "EI"] #"UCB", "EI"]
            methods = [
                "Expected Improvement",   # single GP, EI
                "Standard UCB",           # single GP, UCB (beta=1)
                "Standard UCB (beta=2)",  # single GP, UCB (beta=2)
                "Fully bayesian",         # model level: F.B. mean
                "Fully bayesian median",  # model level: F.B. median
                "SAASBO",                 # AF level: mean Q
                "Aggregation median",     # AF level: median Q
                "Aggregation UCB",        # AF level: UCB Q
                "SD Median",              # decision level: medoid X (ours)
            ]

            rows = []
            import numpy as np
            seeds = list(range(30))

            for seed in seeds: #[20,21]: #seeds:
                for fct in functions:
                    for method in methods:
                        for acq in acq_funcs:
                            for hyperprior in hyperpriors:
                                for alpha_cut in [0]: #,0.05]:
                                    # ----- FORBIDDEN COMBINATION -----
                                    if method in ["Expected Improvement", "Standard UCB", "Standard UCB (beta=2)"] and alpha_cut != 0:
                                        continue  # skip
                                    if method == "Expected Improvement" and acq == "UCB":
                                        continue
                                    if method in ["Standard UCB",
                                                  "Standard UCB (beta=2)"] and acq == "EI":
                                        continue
                                    if alpha_cut != 0 and method not in ["SAASBO", "SD Mean", "Fully bayesian"]:
                                        continue

                                    rows.append({
                                        "seed": seed,
                                        "testfunction": fct,
                                        "method": method,
                                        "acq_func": acq,
                                        "alpha_cut": alpha_cut,
                                        "hyperprior": hyperprior,
                                        "risk_aware_lam": 1
                                    })
            experimenter.fill_table_with_rows(rows=rows)

    else:
        experimenter.execute(run_config, max_experiments=-1)



if __name__ == "__main__":
    # python <script>.py setup               -> fill the experiment table
    # python <script>.py <job_id> <task_id>  -> execute open experiments
    if len(sys.argv) > 1 and sys.argv[1] == "setup":
        run_parallel("setup", run_setup=True, reset_experiments=False)
    else:
        variable = f"{sys.argv[1]}_{sys.argv[2]}" if len(sys.argv) > 2 else "local"
        run_parallel(variable, run_setup=False, reset_experiments=False)
