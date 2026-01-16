from __future__ import annotations
import os
import sys
import torch
import pandas as pd

from py_experimenter.experimenter import PyExperimenter
from py_experimenter.result_processor import ResultProcessor

from test_functions import GPSampler
from run_synthetic import run_bo
from botorch.utils.sampling import draw_sobol_samples

device = torch.device("cpu")
dtype = torch.float64




# dim: config1: [lenthscales], config2: [lenthscales]
ls_dict = {1 :
{
0: [0.0188, 0.0192, 0.0185, 0.0198, 0.02, 0.0205, 0.0210, 0.0201, 0.0213],
1: [5.2, 0.0192, 0.0185, 0.0198, 0.02, 0.0205, 0.0210, 0.0201, 0.0213],
2: [5.2, 5.8, 0.0192, 0.0185, 0.0198, 0.02, 0.0205, 0.0210, 0.0201 ],
3: [5.2, 5.8, 6.2, 0.0185, 0.0198, 0.02, 0.0205, 0.0210, 0.0201 ],
4: [5.2, 5.8, 6.2, 5.4, 0.0185, 0.0198, 0.02, 0.0205, 0.0210],
},
2: {
        # config 0: all correct (~[0.02, 1])
        0: [
            [0.016, 1.00], [0.017, 1.01], [0.018, 1.05],
            [0.019, 0.99], [0.020, 0.98], [0.021, 1.00],
            [0.022, 1.03], [0.023, 0.97], [0.024, 1.001],
        ],

        # config 1: 1 badly misspecified
        1: [
            [2.5, 0.5],  # wrong
            [0.017, 1.01], [0.018, 1.05], [0.019, 0.99],
            [0.020, 0.98], [0.021, 1.00], [0.022, 1.03],
            [0.023, 0.97], [0.024, 1.001],
        ],

        # config 2: 2 badly misspecified
        2: [
            [2.5, 0.5], [5,0.01], # wrong
            [0.018, 1.05], [0.019, 0.99], [0.020, 0.98],
            [0.021, 1.00], [0.022, 1.03], [0.023, 0.97],
            [0.024, 1.001],
        ],

        # config 3: 3 badly misspecified
        3: [
            [2.5, 0.5], [5,0.01], [3,3],# wrong
            [0.019, 0.99], [0.020, 0.98], [0.021, 1.00],
            [0.022, 1.03], [0.023, 0.97], [0.024, 1.001],
        ],

        # config 4: 4 badly misspecified
        4: [
            [2.5, 0.5], [5,0.01], [3,3], [0.05,0.03],# wrong
            [0.020, 0.98], [0.021, 1.00], [0.022, 1.03],
            [0.023, 0.97], [0.024, 1.001],
        ],
    },

4: { # gt [0.02, 1, 1, 0.05]
        # config 0: all correct (~GT)
        0: [
            [0.018, 0.98, 1.02, 0.045],
            [0.019, 1.01, 0.99, 0.048],
            [0.020, 1.00, 1.00, 0.050],
            [0.021, 1.03, 1.01, 0.052],
            [0.022, 0.97, 0.98, 0.047],
            [0.023, 1.02, 1.04, 0.049],
            [0.024, 0.99, 1.01, 0.051],
            [0.019, 1.00, 0.97, 0.046],
            [0.021, 1.01, 1.02, 0.050],
        ],

        # config 1: 1 badly misspecified
        1: [
            [2.0, 0.99, 0.01, 5.0],
            [0.019, 1.01, 0.99, 0.048],
            [0.020, 1.00, 1.00, 0.050],
            [0.021, 1.03, 1.01, 0.052],
            [0.022, 0.97, 0.98, 0.047],
            [0.023, 1.02, 1.04, 0.049],
            [0.024, 0.99, 1.01, 0.051],
            [0.019, 1.00, 0.97, 0.046],
            [0.021, 1.01, 1.02, 0.050],
        ],

        # config 2: 2 badly misspecified
        2: [
            [2.0, 0.99, 0.01, 5.0],
            [0.1, 5, 0.01, 3.0],
            [0.020, 1.00, 1.00, 0.050],
            [0.021, 1.03, 1.01, 0.052],
            [0.022, 0.97, 0.98, 0.047],
            [0.023, 1.02, 1.04, 0.049],
            [0.024, 0.99, 1.01, 0.051],
            [0.019, 1.00, 0.97, 0.046],
            [0.021, 1.01, 1.02, 0.050],
        ],

        # config 3: 3 badly misspecified
        3: [
            [2.0, 0.99, 0.01, 5.0],
            [0.1, 5, 0.01, 3.0],
            [5.2, 0.095, 0.01, 0.53],
            [0.021, 1.03, 1.01, 0.052],
            [0.022, 0.97, 0.98, 0.047],
            [0.023, 1.02, 1.04, 0.049],
            [0.024, 0.99, 1.01, 0.051],
            [0.019, 1.00, 0.97, 0.046],
            [0.021, 1.01, 1.02, 0.050],
        ],

        # config 4: 4 badly misspecified
        4: [
            [2.0, 0.99, 0.01, 5.0],
            [0.1, 5, 0.01, 3.0],
            [5.2, 0.095, 0.01, 0.53],
            [2.5, 1.03, 1.04, 5.6],
            [0.022, 0.97, 0.98, 0.047],
            [0.023, 1.02, 1.04, 0.049],
            [0.024, 0.99, 1.01, 0.051],
            [0.019, 1.00, 0.97, 0.046],
            [0.021, 1.01, 1.02, 0.050],
        ],
    },

}



def run_config(config: dict, result_processor: ResultProcessor, custom_config: dict):
    """
    Runs a single Bayesian Optimization experiment given a configuration.
    """
    seed = int(config["seed"])
    func = config["testfunction"]

    acq_func = config["acq_func"]
    method = config["method"]

    alpha_cut = float(config["alpha_cut"])
    lengthscale_key = int(config["lengthscales"])
    risk_aware_lam = float(config["risk_aware_lam"])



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



    # Set random seed
    torch.manual_seed(seed)

    # Informative log
    print(f"[INFO] Running method '{method}' on test func'{func}' with seed {seed} "
          f"| Acquisition: {acq_func} | Alpha-cut: {alpha_cut}")
    # Map config index to method name

    gp_1d = GPSampler(dim=1, seed=19768, noise_std=1e-3)
    gp_2d = GPSampler(dim=2, seed=19768, noise_std=1e-3)
    gp_4d = GPSampler(dim=4, seed=19768, noise_std=1e-3)

    import numpy as np
    from scipy.interpolate import interp1d

    # RBF kernel
    def rbf(x1, x2, lengthscale, outputscale=1.0):
        dist = torch.cdist(x1, x2)
        sqrt3 = torch.sqrt(torch.tensor(3.0, dtype=dtype))
        return outputscale * (1 + sqrt3 * dist / lengthscale) * torch.exp(-sqrt3 * dist / lengthscale)

    # Sample 1D GP
    def sample_gp(lengthscale, n_points=50, n_grid=300, noise_std=1e-3, seed=None):
        if seed: torch.manual_seed(seed)
        X_sparse = torch.linspace(0, 1, n_points, dtype=dtype).unsqueeze(-1)
        K = rbf(X_sparse, X_sparse, lengthscale)
        L = torch.linalg.cholesky(K + 1e-6 * torch.eye(n_points, dtype=dtype))
        f_sparse = L @ torch.randn(n_points, dtype=dtype)
        y_sparse = f_sparse + noise_std * torch.randn_like(f_sparse)

        X_grid = torch.linspace(0, 1, n_grid, dtype=dtype).unsqueeze(-1)
        interp_fn = interp1d(X_sparse.squeeze().numpy(), y_sparse.numpy(), kind="cubic", fill_value="extrapolate")
        y_grid = interp_fn(X_grid.squeeze())

        return X_sparse, y_sparse, X_grid, y_grid, interp_fn

    gt_l = 0.02
    # Example usage
    X_sparse, y_sparse, X_grid, y_true, interpol_f = sample_gp(gt_l, seed=4)

    def one_d_gp(X, noise_std=1e-6):
        y = interpol_f(X.squeeze().cpu().numpy())
        y = y + noise_std * np.random.randn(len(X))
        return torch.tensor(y, dtype=X.dtype, device=X.device)

    objectives = {
        "d11": {
            "func": lambda X: one_d_gp(X),
            "dim": 1,
            "fmin": None,
            "bounds": torch.stack([torch.zeros(1), torch.ones(1)])
        },
         "4d": {
            "func": lambda X: gp_4d(X),
            "dim": 4,
            "fmin": None,
            "bounds": torch.stack([torch.zeros(4), torch.ones(4)])
         },
        "2d": {
            "func": lambda X: gp_2d(X),
            "dim": 2,
            "fmin": None,
            "bounds": torch.stack([torch.zeros(2), torch.ones(2)])
        },
    }

    # Select objective
    obj_info = objectives[func]
    func, dim, fmin, bounds = obj_info["func"], obj_info["dim"], obj_info["fmin"], obj_info["bounds"]

    lengthscales = ls_dict[dim][lengthscale_key]


    # BO loop settings
    n_iter = n_iters[dim]
    n_init = initial_samples[dim]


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
    best_values = run_bo(func, X_init, Y_init, bounds, n_iter=n_iter, method=method, acqfunc=acq_func, alpha_cut=alpha_cut, lengthscales=lengthscales, risk_aware_lam=risk_aware_lam)

    best_values_list = [float(val) for val in best_values]

    #records = [{"best_value": val, "regret": r} for val, r in zip(best_values_list, regrets)]
    #result_processor.process_logs({"results": records})
    result_processor.process_logs({
        'results': {
            'best_value': str(best_values_list)
        }
    })



def run_parallel(variable: str, run_setup=False, reset_experiments=False):
    experimenter = PyExperimenter(
        experiment_configuration_file_path="configs/exp_gp_sample.yml",  # update path if needed
        database_credential_file_path="configs/db_conf.yml",
        name=variable,
        use_codecarbon=False
    )


    if run_setup:
        if reset_experiments:
            experimenter.reset_experiments( 'error', 'running')
        else:

            functions = [
               "d11",
               # "1d",
              #  "2d",
              #  "4d",

            ]

            high_dim_functions = []

            lengthscale_keys = [0,1,2,3,4] #,5,6,7,8,9]
            acq_funcs = [     "UCB" ] #,  "EI"] #"UCB", "EI"]
            methods = [

                "SAASBO",
                "Aggregation median",
                "SD Median",
                "Fully bayesian",
                "Fully bayesian median",
                "SD G Median",

                # "Aggregation UCB",
               # "Aggregation min",
               # "Aggregation max",
                # "SD lowest variance",




               # "SD best mean",
               # "SD Mean",
                ]


            rows = []
            import numpy as np
            seeds = list(np.arange(100)) #[0,1,2,3,4,5,6,7,8,9] #[73833, 29017, 78764, 19768, 67914]

            for seed in seeds: #[20,21]: #seeds:
                for fct in functions:
                    for method in methods:
                        for acq in acq_funcs:
                            for ls in lengthscale_keys:
                                for alpha_cut in [0]:
                                    rows.append({
                                        "seed": seed,
                                        "testfunction": fct,
                                        "method": method,
                                        "acq_func": acq,
                                        "alpha_cut": alpha_cut,
                                        "lengthscales": ls,
                                        "risk_aware_lam": 1
                                    })
            experimenter.fill_table_with_rows(rows=rows)

    else:
        experimenter.execute(run_config, max_experiments=-1)



if __name__ == "__main__":
    variable_job_id = str(sys.argv[1])
    variable_task_id = str(sys.argv[2])
    variable = f"{variable_job_id}_{variable_task_id}"
    run_parallel(variable, run_setup=False, reset_experiments=False)
