from __future__ import annotations
import os
import sys
import torch
import pandas as pd

from py_experimenter.experimenter import PyExperimenter
from py_experimenter.result_processor import ResultProcessor

from run_bbob import run_bo
from test_functions import rosenbrock4, hartmann3, hartmann6, branin2, rescale, ackley, rastrigin, griewank, levy
from botorch.utils.sampling import draw_sobol_samples

device = torch.device("cpu")
dtype = torch.float64




device = torch.device("cpu")
dtype = torch.float64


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

    # -------------------------
    # Objectives (all in [0,1]^d)
    # -------------------------
    noise_levels = {
        "branin2": 1e-3,
        "rosenbrock4": 1e-3,
        "hartmann3": 1e-3,
        "hartmann6": 1e-3,
        "ackley6": 1e-3,
        "ackley3": 1e-3,
        "rastrigin8": 1e-3,
        "griewank6": 1e-3,
        "griewank10": 1e-3,
        "rastrigin4": 1e-3,
        "griewank3": 1e-3,
        "griewank16": 1e-3,
        "levy3": 1e-3,
        "levy6": 1e-3,


    }
    noise_levels_score_bo = {
        "branin2": 0.5,
        "rosenbrock4": 2.5,
        "hartmann3": 0.5,
        "hartmann6": 0.5,
        "ackley6": 0.5,
        "rastrigin8": 0.5,
        "griewank10": 0.5,
        "rastrigin4": 0.5,
        "griewank3": 0.5,
    }

    objectives = {

        "hartmann3": {
            "func": lambda X: hartmann3(X, noise_std=nl["hartmann3"]),
            "dim": 3,
            "fmin": -3.86278,
            "bounds": torch.stack([torch.zeros(3), torch.ones(3)])
        },
        "hartmann6": {
            "func": lambda X: hartmann6(X, noise_std=nl["hartmann6"]),
            "dim": 6,
            "fmin": -3.32237,
            "bounds": torch.stack([torch.zeros(6), torch.ones(6)])
        },
        "rosenbrock4": {
            "func": lambda X: rosenbrock4(rescale(X, torch.tensor([[-5., -5., -5., -5.],
                                                                   [5., 5., 5., 5.]])),
                                          noise_std=nl["rosenbrock4"]),
            "dim": 4,
            "fmin": 0.0,
            "bounds": torch.stack([torch.zeros(4), torch.ones(4)])
        },
        "branin2": {
            "func": lambda X: branin2(rescale(X, torch.tensor([[-5., 0.],
                                                               [10., 15.]])),
                                      noise_std=nl["branin2"]),
            "dim": 2,
            "fmin": 0.397887,
            "bounds": torch.stack([torch.zeros(2), torch.ones(2)])
        },
        "ackley3": {
            "func": lambda X: ackley(rescale(X, torch.tensor([[-32.768] * 3,
                                                              [32.768] * 3])),
                                     dim=3,
                                     noise_std=nl["ackley3"]),
            "dim": 3,
            "fmin": 0.0,
            "bounds": torch.stack([torch.zeros(3), torch.ones(3)])
        },
        "ackley6": {
            "func": lambda X: ackley(rescale(X, torch.tensor([[-32.768] * 6,
                                                                  [32.768] * 6])),
                                      dim=6,
                                      noise_std=nl["ackley6"]),
            "dim": 6,
            "fmin": 0.0,
            "bounds": torch.stack([torch.zeros(6), torch.ones(6)])
        },
        "rastrigin4": {
            "func": lambda X: rastrigin(rescale(X, torch.tensor([[-5.12] * 4,
                                                                  [5.12] * 4])),
                                        dim =4,
                                         noise_std=nl["rastrigin4"]),
            "dim": 4,
            "fmin": 0.0,
            "bounds": torch.stack([torch.zeros(4), torch.ones(4)])
        },
        "rastrigin8": {
            "func": lambda X: rastrigin(rescale(X, torch.tensor([[-5.12] * 8,
                                                                 [5.12] * 8])),
                                        dim=8,
                                        noise_std=nl["rastrigin8"]),
            "dim": 8,
            "fmin": 0.0,
            "bounds": torch.stack([torch.zeros(8), torch.ones(8)])
        },
        "griewank3": {
            "func": lambda X: griewank(rescale(X, torch.tensor([[-600.] * 3,
                                                                 [600.] * 3])),
                                        dim=3,
                                        noise_std=nl["griewank3"]),
            "dim": 3,
            "fmin": 0.0,
            "bounds": torch.stack([torch.zeros(3), torch.ones(3)])
        },
        "griewank6": {
            "func": lambda X: griewank(rescale(X, torch.tensor([[-600.] * 6,
                                                                [600.] * 6])),
                                       dim=6,
                                       noise_std=nl["griewank6"]),
            "dim": 6,
            "fmin": 0.0,
            "bounds": torch.stack([torch.zeros(6), torch.ones(6)])
        },
        "levy3": {
            "func": lambda X: levy(rescale(X, torch.tensor([[-10.] * 3,
                                                                [10.] * 3])),
                                       dim=3,
                                       noise_std=nl["levy3"]),
            "dim": 3,
            "fmin": 0.0,
            "bounds": torch.stack([torch.zeros(3), torch.ones(3)])
        },
        "levy6": {
            "func": lambda X: levy(rescale(X, torch.tensor([[-10.] * 6,
                                                            [10.] * 6])),
                                   dim=6,
                                   noise_std=nl["levy6"]),
            "dim": 6,
            "fmin": 0.0,
            "bounds": torch.stack([torch.zeros(6), torch.ones(6)])
        },

        #####################################
        ## HIGH DIM
        "griewank100": {
            "func": lambda X: griewank(rescale(X, torch.tensor([[-600.] * 100,
                                                                  [600.] * 100])),
                                         dim= 100,
                                         noise_std=1e-3),
            "dim": 100,
            "fmin": 0.0,
            "bounds": torch.stack([torch.zeros(100), torch.ones(100)])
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
        "levy32": {
            "func": lambda X: levy(rescale(X, torch.tensor([[-10.] * 32,
                                                            [10.] * 32])),
                                   dim=32,
                                   noise_std=1e-3),
            "dim": 32,
            "fmin": 0.0,
            "bounds": torch.stack([torch.zeros(32), torch.ones(32)])
        },
        "rastrigin20": {
            "func": lambda X: rastrigin(rescale(X, torch.tensor([[-5.12] * 20,
                                                                 [5.12] * 20])),
                                        dim=20,
                                        noise_std=1e-3),
            "dim": 20,
            "fmin": 0.0,
            "bounds": torch.stack([torch.zeros(20), torch.ones(20)])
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
        60: 330,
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
        60: 66,
    }

    if hyperprior == "scorebo":
        nl = noise_levels_score_bo
    else:
        nl = noise_levels


    # Set random seed
    torch.manual_seed(seed)

    # Informative log
    print(f"[INFO] Running method '{method}' on test func'{func}' with seed {seed} "
          f"| Acquisition: {acq_func} | Alpha-cut: {alpha_cut} | hyperpriors: {hyperprior}")
    # Map config index to method name

    # Select objective
    obj_info = objectives[func]
    func, dim, fmin, bounds = obj_info["func"], obj_info["dim"], obj_info["fmin"], obj_info["bounds"]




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
    print("X INT ", X_init.dtype)
    # Evaluate the objective at Sobol points
    Y_init = func(X_init).unsqueeze(-1)

    # Run BO
    best_values = run_bo(func, X_init, Y_init, bounds, n_iter=n_iter, num_gp_samples=num_gp_samples, method=method, acqfunc=acq_func, alpha_cut=alpha_cut, hyperprior=hyperprior, risk_aware_lam=risk_aware_lam)

    best_values_list = [float(val) for val in best_values]
    regrets = [float(val - fmin) for val in best_values]

    #records = [{"best_value": val, "regret": r} for val, r in zip(best_values_list, regrets)]
    #result_processor.process_logs({"results": records})
    result_processor.process_logs({
        'results': {
            'best_value': str(best_values_list),
            'regret': str(regrets),
            'fmin': float(fmin),
        }
    })



def run_parallel(variable: str, run_setup=False, reset_experiments=False):
    experimenter = PyExperimenter(
        experiment_configuration_file_path="configs/exp_bbob_fb_prior.yml",  # update path if needed
        database_credential_file_path="configs/db_conf.yml",
        name=variable,
        use_codecarbon=False
    )


    if run_setup:
        if reset_experiments:
            experimenter.reset_experiments( 'error', 'running')
        else:

            functions = [
                "hartmann3",
               "hartmann6",
                "rosenbrock4",
                "branin2",
                "ackley6",
                "ackley3",
                "rastrigin4",
                "rastrigin8",
                "griewank3",
                "griewank6",
                "levy3",
                "levy6",


            ]
            # """   todo:
            #'sixhumpcamel2', 'threehumpcamel2',
            #'styblinskitang2',  # 'styblinskitang3', 'styblinskitang4',
            #'styblinskitang6',  # 'styblinskitang8',
            #'styblinskitang16','shekel4',
            #    'cosine88',
            #    'dixonprice2',                  #'dixonprice3', 'dixonprice4',
            #    'dixonprice6',                  #'dixonprice8',
            #    'dixonprice16',
            #    'dropwave2',
            #    'eggholder2',
            #]
            #"""
            high_dim_functions = []

            hyperpriors = [ "default_botorch_rbf" , "saasbo"] #, "scorebo"] #, "scorebo" , "saasbo"] #, "botorch_default", "multimodal"]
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
                                for alpha_cut in [0,0.05]:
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
