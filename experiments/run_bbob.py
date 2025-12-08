import torch
from botorch.models.fully_bayesian import FullyBayesianSingleTaskGP
from torch import Tensor
import matplotlib.pyplot as plt
from botorch.models import SingleTaskGP, SaasFullyBayesianSingleTaskGP
from botorch.acquisition import (
    AcquisitionFunction,
    UpperConfidenceBound,
    ExpectedImprovement,
)
from botorch.optim import optimize_acqf
from botorch.optim.fit import fit_gpytorch_mll_torch
from gpytorch.means import ConstantMean
from gpytorch.kernels import ScaleKernel, RBFKernel, MaternKernel
from gpytorch.likelihoods import GaussianLikelihood
from botorch.fit import fit_gpytorch_mll, fit_fully_bayesian_model_nuts
from gpytorch.mlls import ExactMarginalLogLikelihood
import pandas as pd
import pyro
import pyro.distributions as dist
from pyro.infer import MCMC, NUTS
from test_functions import rosenbrock4, hartmann3, hartmann6, branin2, rescale, ackley6, rastrigin8, griewank10, \
    griewank3, rastrigin4
from soft_revision import filter_models_by_alpha, compute_model_log_posteriors
from gaussian_process_models import pyro_gp_model, run_mcmc, build_gp_from_posterior, mixture_predict, get_mcmc
from acquisition_functions import MixtureUCB, sd_acqf_optimize, RiskAwareUCB, sd_acqf_optimize_median, RiskAwareEI, \
    MixtureEI
#from own_functions import OneDimSine
from gaussian_process_models import (
    pyro_gp_model,
    run_mcmc,
    build_gp_from_posterior,
    mixture_predict,
)
from acquisition_functions import (
    MixtureUCB,
    sd_acqf_optimize,
    RiskAwareUCB,
    sd_acqf_optimize_median,
)
from botorch.models.utils.gpytorch_modules import get_covar_module_with_dim_scaled_prior


device = torch.device("cpu")
dtype = torch.float64






# -------------------------
# BO loop (now generic)
# -------------------------
def run_bo(
    obj_func, X_init, Y_init, bounds, n_iter=5, num_gp_samples=16, method="Standard UCB", acqfunc="UCB", alpha_cut=0,
hyperprior="saasbo" ,  risk_aware_lam=1
):
    X_train_scaled, Y_train = X_init.clone(), Y_init.clone()
    best_vals = [Y_train.min().item()]
    dim = X_train_scaled.shape[1]
    #print("X_train_scaled", X_train_scaled)
    Y_mean = Y_train.mean()
    Y_std = Y_train.std(unbiased=True)
    print("Best val", Y_train.min())

    Y_train_scaled = (Y_train - Y_mean) / Y_std


    bounds = bounds



    if hyperprior in ["saasbo", "scorebo"]:
        print("saasbo")
        covar_module = ScaleKernel(
            MaternKernel(
                nu=2.5,
                ard_num_dims=dim,
            ))
    elif hyperprior == "default_botorch_rbf":
        covar_module = ScaleKernel(
            RBFKernel(
                ard_num_dims=dim,
            ))

        #covar_module = get_covar_module_with_dim_scaled_prior(
        #    ard_num_dims=X_train_scaled.shape[-1],
        #    use_rbf_kernel=True)

    for it in range(n_iter):
        if method in ["Standard UCB", "Standard UCB (beta=2)", "Expected Improvement"]:
            gp = SingleTaskGP(
                train_X=X_train_scaled,
                train_Y=Y_train_scaled,
                covar_module=covar_module,
                input_transform=None,  # input and output is handled manually
                outcome_transform=None,
            )
            mll = ExactMarginalLogLikelihood(gp.likelihood, gp)
            try:
                fit_gpytorch_mll(mll)
            except Exception:
                fit_gpytorch_mll(mll, optimizer=fit_gpytorch_mll_torch)

        if method == "Standard UCB":

            acq = UpperConfidenceBound(gp, beta=1.0, maximize=False)
            X_next, _ = optimize_acqf(acq, bounds=bounds, q=1, num_restarts=20, raw_samples=512)



        elif method == "Standard UCB (beta=2)":
            acq = UpperConfidenceBound(gp, beta=2.0, maximize=False)
            X_next, _ = optimize_acqf(acq, bounds=bounds, q=1, num_restarts=20, raw_samples=512)

        elif method == "Expected Improvement":
            acq = ExpectedImprovement(gp, best_f=Y_train_scaled.min().item(), maximize=False)
            X_next, _ = optimize_acqf(acq, bounds=bounds, q=1, num_restarts=20, raw_samples=512)

        else:
            if hyperprior == "saasbo":
                # Step 1: Fit the SaasFullyBayesianSingleTaskGP
                saas_gp = SaasFullyBayesianSingleTaskGP(
                    train_X=X_train_scaled,
                    train_Y=Y_train_scaled,
                    input_transform=None,  # already normalized
                    outcome_transform=None,
                )

                fit_fully_bayesian_model_nuts(
                    saas_gp,
                    warmup_steps=512,
                    num_samples=256,
                    thinning=16,
                    disable_progbar=True,
                )

                mcmc_samples = get_mcmc(saas_gp)
                num_gp_samples = mcmc_samples["mean0"].shape[0]  # number of posterior samples
                # Step 3: Build GP models manually from posterior samples
                gp_models = [
                    build_gp_from_posterior(
                        X_train_scaled,
                        Y_train_scaled,
                        {k: v[i] for k, v in mcmc_samples.items()},  # select the i-th sample
                        kernel = "matern52"
                    )
                    for i in range(num_gp_samples)
                ]
                #for each gp model compute marginal likelihood --> filter out
            else: # singletaskgp_priors:
                print("no saasbo priors")
                # 1. Run MCMC on scaled data
                posterior_samples = run_mcmc(X_train_scaled, Y_train_scaled, num_samples=256, thinning=16,
                                             warmup_steps=512, hyperprior=hyperprior)
                gp_models = [build_gp_from_posterior(X_train_scaled, Y_train_scaled, {k: v[i] for k, v in posterior_samples.items()}, kernel = "matern52" if hyperprior == "scorebo" else "rbf")
                             for i in range(num_gp_samples)]

            if alpha_cut != 0:
                log_post, details = compute_model_log_posteriors(
                    gp_models,
                    X_train_scaled,
                    Y_train_scaled,
                    extract_theta_fn=None,  # set if you want to include prior
                    log_prior_fn=None,  # set if available
                    use_prior=False  # set True if you provide log_prior_fn + extract_theta_fn
                )
                print("Log post", log_post)
                filtered_models, rels, keep_idx = filter_models_by_alpha(gp_models, log_post, alpha=alpha_cut)

                print(f"Kept {len(filtered_models)} / {len(gp_models)} models (alpha={alpha_cut})")
                gp_models = filtered_models

            # FB BASELINES
            if method == "Fully bayesian":
                acq = MixtureUCB(gp_models, beta=1.0, maximize=False) if acqfunc == "UCB" else MixtureEI(gp_models, best_f=Y_train_scaled.min().item(), maximize=False)
                X_next, _ = optimize_acqf(acq, bounds=bounds, q=1, num_restarts=20, raw_samples=512)
            # MODEL AGGREGATION
            elif method == "Fully bayesian median":
                acq = MixtureUCB(gp_models, beta=1.0, maximize=False, median=True) if acqfunc == "UCB" \
                    else MixtureEI(gp_models, best_f=Y_train_scaled.min().item(), maximize=False, median=True)
                X_next, _ = optimize_acqf(acq, bounds=bounds, q=1, num_restarts=20, raw_samples=512)

            # AF AGGREGATION
            elif method == "Aggregation UCB":
                acq = RiskAwareUCB(gp_models, beta=1, lam=1.0, maximize=False, select_ucb=True) if acqfunc == "UCB" \
                    else RiskAwareEI(gp_models, best_f=Y_train_scaled.min().item(), lam=1.0, maximize=False, select_ucb=True)
                X_next, _ = optimize_acqf(acq, bounds=bounds, q=1, num_restarts=20, raw_samples=512)
            elif method == "Aggregation min":
                acq = RiskAwareUCB(gp_models, beta=1, lam=1.0, maximize=False, select_min=True) if acqfunc == "UCB" \
                    else RiskAwareEI(gp_models, best_f=Y_train_scaled.min().item(), lam=1.0, maximize=False, select_min=True)
                X_next, _ = optimize_acqf(acq, bounds=bounds, q=1, num_restarts=20, raw_samples=512)
            elif method == "Aggregation max":
                acq = RiskAwareUCB(gp_models, beta=1, lam=1.0, maximize=False, select_max=True) if acqfunc == "UCB" \
                    else RiskAwareEI(gp_models, best_f=Y_train_scaled.min().item(), lam=1.0, maximize=False, select_max=True)
                X_next, _ = optimize_acqf(acq, bounds=bounds, q=1, num_restarts=20, raw_samples=512)
            # SAASBO is mean at AF level
            elif method == "SAASBO":
                acq = RiskAwareUCB(gp_models, beta=1, lam=0.0, maximize=False, select_ucb=True) if acqfunc == "UCB" \
                    else RiskAwareEI(gp_models, best_f=Y_train_scaled.min().item(), lam=0.0, maximize=False, select_ucb=True)
                X_next, _ = optimize_acqf(acq, bounds=bounds, q=1, num_restarts=20, raw_samples=512)
            elif method == "Aggregation median":
                acq = RiskAwareUCB(gp_models, beta=1, lam=1.0, maximize=False, select_median=True) if acqfunc == "UCB" \
                    else RiskAwareEI(gp_models, best_f=Y_train_scaled.min().item(), lam=1.0, maximize=False, select_median=True)
                X_next, _ = optimize_acqf(acq, bounds=bounds, q=1, num_restarts=20, raw_samples=512)

            # DECISION AGGREGATION
            elif method == "SD lowest variance":
                X_next = sd_acqf_optimize(gp_models, bounds, maximize=False, beta=1.0, num_restarts=20, raw_samples=512,select_lowest_variance=True)
            elif method == "SD best mean":
                X_next = sd_acqf_optimize(gp_models, bounds, maximize=False, beta=1.0, num_restarts=20, raw_samples=512,
                                          select_lowest_variance=False)
            elif method == "SD Median":
                X_next = sd_acqf_optimize_median(gp_models, bounds, maximize=False, beta=1.0, num_restarts=20, raw_samples=512,best_f=Y_train_scaled.min().item(), cwise_median=True)
                #print("XNEXT", X_next.dtype)
            elif method == "SD G Median":
                X_next = sd_acqf_optimize_median(gp_models, bounds, maximize=False, beta=1.0, num_restarts=20, raw_samples=512,best_f=Y_train_scaled.min().item(), geometric=True)
            elif method == "SD Mean":
                X_next = sd_acqf_optimize_median(gp_models, bounds, maximize=False, beta=1.0, num_restarts=20, raw_samples=512,best_f=Y_train_scaled.min().item(), mean=True)

        # Evaluate next point in original units
        y_next = obj_func(X_next).view(-1, 1)

        print("ynext", y_next.item())
        # Append to original Y (for metrics)
        Y_train = torch.cat([Y_train, y_next], dim=0)

        # Standardize for GP fitting
        Y_train_scaled = (Y_train - Y_train.mean()) / Y_train.std(unbiased=True)


        # Append new X
        X_train_scaled = torch.cat([X_train_scaled, X_next], dim=0)

        # Track best observed value in original units
        best_vals.append(Y_train.min().item())

        best_val = Y_train.min().item()
        print("Best val", Y_train.min())


    return best_vals


import pandas as pd
import os
import sys

# -------------------------
# Main experiment
# -------------------------
if __name__ == "__main__":
    n_iters = {1: 50, 2: 77, 3: 88, 4: 100, 6: 134, 8: 140, 10: 160}
    initial_samples = {dim: int(0.2 * n_iters[dim]) for dim in n_iters}

    num_objectives = len(objectives.items())
    print("num_objectives", num_objectives)
    singletaskgp_priors = False
    saasbo_priors = True

    num_gp_samples = 16
    n_configs = 13
    n_seeds = 13

    job_index = int(sys.argv[1])  # SLURM_ARRAY_TASK_ID
    acqfunc = "UCB"
    # acqfunc = "EI"


    alpha_cut = True


    # Compute seed, config, and objective based on job_index
    seed = job_index % n_seeds
    config = 10 #(job_index // n_seeds) % n_configs
    objective_idx = (job_index // (n_seeds * n_configs)) % num_objectives

    print("objective_idx", objective_idx)
    print("config, ", config)
    print("seed, ", seed)
    torch.manual_seed(seed)

    configs_dict = {
        0: "Expected Improvement",
        1: "Standard UCB",
        2: "Standard UCB (beta=2)",
        3: "Fully bayesian UCB",
        4: "Aggregation UCB",
        5: "Aggregation min",
        6: "Aggregation max",
        7: "Aggregation mean",
        8: "Aggregation median",
        9: "SD lowest variance",
        10: "SD Median",
        11: "SD best mean",
        12: "FB sanity",
    }

    # Get objective name and info
    obj_name = "rastrigin4" #list(objectives.keys())[objective_idx]
    obj_info = objectives[obj_name]
    func, dim, fmin, bounds = obj_info["func"], obj_info["dim"], obj_info["fmin"], obj_info["bounds"]
    method = configs_dict[config]

    if saasbo_priors:
        results_file = f"dataframes/fb_prior/bo_{obj_name}_{method}_{seed}"
    else:
        results_file = f"dataframes/bo_{obj_name}_{method}_{seed}"
    if alpha_cut:
        results_file += "_alpha_cut"
    else:
        results_file += ".csv"

    # Set n_init and n_iter dynamically
    n_iter = n_iters[dim]
    n_init = initial_samples[dim]

    # Load existing results if available
    if os.path.exists(results_file):
        results_df = pd.read_csv(results_file)
        done = set(zip(results_df["method"], results_df["seed"]))
    else:
        results_df, done = pd.DataFrame(), set()


    # Skip if this combination is already done
    if (method, seed) in done:
        print(f"Skipping {obj_name}, {method}, seed={seed}")
    else:
        print(f"Running {obj_name}, {method}, seed={seed}")
        # --- run BO here ---


    # initial design in [0,1]^d
    X_init = torch.rand(n_init, dim, dtype=dtype, device=device)
    Y_init = func(X_init).unsqueeze(-1)

    best_values = run_bo(func, X_init, Y_init, bounds, n_iter, num_gp_samples, method="Standard UCB", acqfunc=acqfunc)

    # record results
    df_records = []
    for t, val in enumerate(best_values):
        df_records.append({
            "function": obj_name,
            "method": method,
            "seed": seed,
            "iteration": t,
            "best_value": val,
            "regret": val - fmin,
        })

    new_df = pd.DataFrame(df_records)
    results_df = pd.concat([results_df, new_df], ignore_index=True)
    results_df.to_csv(results_file, index=False)
