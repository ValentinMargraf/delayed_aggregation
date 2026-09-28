import os

import numpy as np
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
from botorch.acquisition.analytic import LogExpectedImprovement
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
from soft_revision import filter_models_by_alpha, compute_model_log_posteriors
from gaussian_process_models import pyro_gp_model, run_mcmc, build_gp_from_posterior, mixture_predict, get_mcmc
from acquisition_functions import MixtureUCB, sd_acqf_optimize, RiskAwareUCB, sd_acqf_optimize_median, RiskAwareEI, \
    MixtureEI, sd_acqf_optimize_agg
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



# Median selection
def make_reference_grid(bounds, n_grid=256):
    d = bounds.shape[1]
    sobol = torch.quasirandom.SobolEngine(d, scramble=True)
    X = sobol.draw(n_grid).to(bounds)
    return bounds[0] + (bounds[1] - bounds[0]) * X



# NUTS chain length (post-warmup) shared by both hyperprior paths. The ensemble
# size M is obtained by thinning this chain, so MCMC cost is independent of M and
# only the number of GPs -- and hence the number of acquisition optimisations --
# changes with M. M = 16 gives thinning 16, i.e. exactly the original setting.
MCMC_NUM_SAMPLES = 256

# Acquisition-optimizer budget. 20/512 is the setting every logged run used and
# stays the default; the environment variables exist so the restart sweep can run
# the same protocol with a deliberately under-converged optimizer.
NUM_RESTARTS = int(os.environ.get("IABO_NUM_RESTARTS", 20))
RAW_SAMPLES = int(os.environ.get("IABO_RAW_SAMPLES", 512))


def thinning_for(num_gp_samples):
    """Thinning that turns MCMC_NUM_SAMPLES draws into `num_gp_samples` models."""
    return max(1, MCMC_NUM_SAMPLES // max(1, int(num_gp_samples)))


# -------------------------
# BO loop (now generic)
# -------------------------
def run_bo(
    obj_func, X_init, Y_init, bounds, n_iter=5, num_gp_samples=16, method="Standard UCB", acqfunc="UCB", alpha_cut=0,
hyperprior="saasbo" ,  risk_aware_lam=1, checkpoint_path=None, final_state_path=None,
iter_offset=0, best_prefix=None
):
    # acqfunc in {"UCB", "EI", "LogEI"}: LogEI swaps the improvement class
    # everywhere EI is used, and makes the AF-level aggregators pool log-EI values.
    EI_CLS = LogExpectedImprovement if acqfunc == "LogEI" else ExpectedImprovement
    USE_LOG = (acqfunc == "LogEI")
    X_train_scaled, Y_train = X_init.clone(), Y_init.clone()
    best_vals = [Y_train.min().item()]
    last_samples = None      # posterior hyperparameter draws of the final ensemble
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
                if dim >= 10:
                    fit_gpytorch_mll(mll, max_attempts=10,
                    pick_best_of_all_attempts=True,)
                else:
                    fit_gpytorch_mll(mll)
            except Exception:
                fit_gpytorch_mll(mll, optimizer=fit_gpytorch_mll_torch)

            DEBUG = False
            if DEBUG:
                print("NOISE" , gp.likelihood.noise.detach().cpu().item())
                print("l" , gp.covar_module.base_kernel.lengthscale.detach().cpu().flatten())
                print("o", gp.covar_module.outputscale.detach().cpu().item())


        if method == "Standard UCB":

            acq = UpperConfidenceBound(gp, beta=1.0, maximize=False)
            X_next, _ = optimize_acqf(acq, bounds=bounds, q=1, num_restarts=NUM_RESTARTS, raw_samples=RAW_SAMPLES)

        elif method == "Standard UCB (beta=2)":
            acq = UpperConfidenceBound(gp, beta=2.0, maximize=False)
            X_next, _ = optimize_acqf(acq, bounds=bounds, q=1, num_restarts=NUM_RESTARTS, raw_samples=RAW_SAMPLES)

        elif method == "Expected Improvement":
            acq = EI_CLS(gp, best_f=Y_train_scaled.min().item(), maximize=False)
            """
            # Suppose bounds is (2, dim), with bounds[0] = lb, bounds[1] = ub
            dim = bounds.shape[1]
            n_grid = 100  # number of random points

            # Sample random points in [0,1]^dim
            X_grid_unit = torch.rand(n_grid, 1, dim, dtype=bounds.dtype, device=bounds.device)

            # Scale to original bounds if needed (here raw AF expects unit cube)
            X_grid = bounds[0] + (bounds[1] - bounds[0]) * X_grid_unit  # shape (n_grid, dim)

            # Evaluate acquisition function on the grid
            af_values = acq(X_grid)  # shape (n_grid, 1)

            # Find best point according to AF
            best_idx = torch.argmax(af_values)
            X_next = X_grid[best_idx].unsqueeze(0)

            #print("AF values on grid:", af_values.flatten())
            #print("Best X according to AF:", af_values.max())
            """
            X_next, _ = optimize_acqf(acq, bounds=bounds, q=1, num_restarts=NUM_RESTARTS, raw_samples=RAW_SAMPLES)

        else:
            if hyperprior == "saasbo":
                # Step 1: Fit the SaasFullyBayesianSingleTaskGP
                saas_gp = SaasFullyBayesianSingleTaskGP(
                    train_X=X_train_scaled,
                    train_Y=Y_train_scaled,
                    input_transform=None,  # already normalized
                    outcome_transform=None,
                )

                # keep the chain length fixed and thin down to the requested
                # ensemble size, so num_gp_samples (M) is honoured instead of
                # being silently overwritten by 256/16 = 16.
                fit_fully_bayesian_model_nuts(
                    saas_gp,
                    warmup_steps=512,
                    num_samples=MCMC_NUM_SAMPLES,
                    thinning=thinning_for(num_gp_samples),
                    disable_progbar=True,
                )

                mcmc_samples = get_mcmc(saas_gp)
                last_samples = mcmc_samples
                # available draws; equals num_gp_samples unless M does not divide
                # the chain length
                num_gp_samples = mcmc_samples["mean0"].shape[0]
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
                # 1. Run MCMC on scaled data
                posterior_samples = run_mcmc(X_train_scaled, Y_train_scaled,
                                             num_samples=MCMC_NUM_SAMPLES,
                                             thinning=thinning_for(num_gp_samples),
                                             warmup_steps=512, hyperprior=hyperprior)
                last_samples = posterior_samples
                # the chain supplies exactly M thinned draws for M | 256; guard
                # so a non-divisor M cannot index past the end
                num_gp_samples = min(num_gp_samples, posterior_samples["mean0"].shape[0])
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

                filtered_models, rels, keep_idx = filter_models_by_alpha(gp_models, log_post, alpha=alpha_cut)

                print(f"Kept {len(filtered_models)} / {len(gp_models)} models (alpha={alpha_cut})")
                gp_models = filtered_models

            # FB BASELINES
            if method == "Fully bayesian":
                acq = MixtureUCB(gp_models, beta=1.0, maximize=False) if acqfunc == "UCB" else MixtureEI(gp_models, best_f=Y_train_scaled.min().item(), maximize=False)
                X_next, _ = optimize_acqf(acq, bounds=bounds, q=1, num_restarts=NUM_RESTARTS, raw_samples=RAW_SAMPLES)
            # MODEL AGGREGATION
            elif method == "Fully bayesian median":
                acq = MixtureUCB(gp_models, beta=1.0, maximize=False, median=True) if acqfunc == "UCB" \
                    else MixtureEI(gp_models, best_f=Y_train_scaled.min().item(), maximize=False, median=True)
                X_next, _ = optimize_acqf(acq, bounds=bounds, q=1, num_restarts=NUM_RESTARTS, raw_samples=RAW_SAMPLES)


            elif method == "Pick median AF":
                X_ref = make_reference_grid(bounds, n_grid=1024).unsqueeze(dim=1)

                af_vals = []
                for gp in gp_models:
                    af = UpperConfidenceBound(gp, beta=1.0, maximize=False) if acqfunc == "UCB" else \
                        EI_CLS(gp, best_f=Y_train_scaled.min().item(), maximize=False)

                    with torch.no_grad():
                        af_vals.append(af(X_ref).squeeze())

                af_vals = torch.stack(af_vals)  # (M, n_grid)
                dists = torch.cdist(af_vals, af_vals)  # (M, M)
                median_idx = dists.sum(dim=1).argmin().item()
                gp_median = gp_models[median_idx]

                acq = UpperConfidenceBound(gp_median, beta=1.0, maximize=False) if acqfunc == "UCB" else \
                    EI_CLS(gp_median, best_f=Y_train_scaled.min().item(), maximize=False)

                X_next, _ = optimize_acqf(acq, bounds=bounds, q=1, num_restarts=NUM_RESTARTS, raw_samples=RAW_SAMPLES)



            # AF AGGREGATION
            elif method == "Aggregation UCB":
                acq = RiskAwareUCB(gp_models, beta=1, lam=1.0, maximize=False, select_ucb=True) if acqfunc == "UCB" \
                    else RiskAwareEI(gp_models, best_f=Y_train_scaled.min().item(), lam=1.0, maximize=False, select_ucb=True, use_log=USE_LOG)
                X_next, _ = optimize_acqf(acq, bounds=bounds, q=1, num_restarts=NUM_RESTARTS, raw_samples=RAW_SAMPLES)
            elif method == "Aggregation min":
                acq = RiskAwareUCB(gp_models, beta=1, lam=1.0, maximize=False, select_min=True) if acqfunc == "UCB" \
                    else RiskAwareEI(gp_models, best_f=Y_train_scaled.min().item(), lam=1.0, maximize=False, select_min=True, use_log=USE_LOG)
                X_next, _ = optimize_acqf(acq, bounds=bounds, q=1, num_restarts=NUM_RESTARTS, raw_samples=RAW_SAMPLES)
            elif method == "Aggregation max":
                acq = RiskAwareUCB(gp_models, beta=1, lam=1.0, maximize=False, select_max=True) if acqfunc == "UCB" \
                    else RiskAwareEI(gp_models, best_f=Y_train_scaled.min().item(), lam=1.0, maximize=False, select_max=True, use_log=USE_LOG)
                X_next, _ = optimize_acqf(acq, bounds=bounds, q=1, num_restarts=NUM_RESTARTS, raw_samples=RAW_SAMPLES)
            # SAASBO is mean at AF level
            elif method == "SAASBO":
                acq = RiskAwareUCB(gp_models, beta=1, lam=0.0, maximize=False, select_ucb=True) if acqfunc == "UCB" \
                    else RiskAwareEI(gp_models, best_f=Y_train_scaled.min().item(), lam=0.0, maximize=False, select_ucb=True, use_log=USE_LOG)
                X_next, _ = optimize_acqf(acq, bounds=bounds, q=1, num_restarts=NUM_RESTARTS, raw_samples=RAW_SAMPLES)
            elif method == "Aggregation median":
                acq = RiskAwareUCB(gp_models, beta=1, lam=1.0, maximize=False, select_median=True) if acqfunc == "UCB" \
                    else RiskAwareEI(gp_models, best_f=Y_train_scaled.min().item(), lam=1.0, maximize=False, select_median=True, use_log=USE_LOG)
                X_next, _ = optimize_acqf(acq, bounds=bounds, q=1, num_restarts=NUM_RESTARTS, raw_samples=RAW_SAMPLES)

            # DECISION AGGREGATION
            elif method == "SD lowest variance":
                X_next = sd_acqf_optimize(gp_models, bounds, maximize=False, beta=1.0, num_restarts=NUM_RESTARTS, raw_samples=RAW_SAMPLES,select_lowest_variance=True)
            elif method == "SD best mean":
                X_next = sd_acqf_optimize(gp_models, bounds, maximize=False, beta=1.0, num_restarts=NUM_RESTARTS, raw_samples=RAW_SAMPLES,
                                          select_lowest_variance=False)
            elif method == "SD Median":
                X_next = sd_acqf_optimize_median(gp_models, bounds, maximize=False, beta=1.0, num_restarts=NUM_RESTARTS, raw_samples=RAW_SAMPLES,best_f=Y_train_scaled.min().item(), cwise_median=True)
                #print("XNEXT", X_next.dtype)
            elif method == "SD G Median":
                X_next = sd_acqf_optimize_median(gp_models, bounds, maximize=False, beta=1.0, num_restarts=NUM_RESTARTS, raw_samples=RAW_SAMPLES,best_f=Y_train_scaled.min().item(), geometric=True)
            elif method == "SD Mean":
                X_next = sd_acqf_optimize_median(gp_models, bounds, maximize=False, beta=1.0, num_restarts=NUM_RESTARTS, raw_samples=RAW_SAMPLES,best_f=Y_train_scaled.min().item(), mean=True)

            # DECISION-LEVEL OPERATOR ABLATION -- correct AF threading
            elif method == "ABL medoid":
                X_next = sd_acqf_optimize_agg(gp_models, bounds, operator="medoid", acqfunc=acqfunc, best_f=Y_train_scaled.min().item(), maximize=False, beta=1.0, num_restarts=NUM_RESTARTS, raw_samples=RAW_SAMPLES)
            elif method == "ABL geomedian":
                X_next = sd_acqf_optimize_agg(gp_models, bounds, operator="geometric_median", acqfunc=acqfunc, best_f=Y_train_scaled.min().item(), maximize=False, beta=1.0, num_restarts=NUM_RESTARTS, raw_samples=RAW_SAMPLES)
            elif method == "ABL xmedian":
                X_next = sd_acqf_optimize_agg(gp_models, bounds, operator="coordinate_median", acqfunc=acqfunc, best_f=Y_train_scaled.min().item(), maximize=False, beta=1.0, num_restarts=NUM_RESTARTS, raw_samples=RAW_SAMPLES)
            elif method == "ABL trimmed":
                X_next = sd_acqf_optimize_agg(gp_models, bounds, operator="trimmed_mean", acqfunc=acqfunc, best_f=Y_train_scaled.min().item(), maximize=False, beta=1.0, num_restarts=NUM_RESTARTS, raw_samples=RAW_SAMPLES)


        # Evaluate next point in original units, scaling is done inside obj_func
        y_next = obj_func(X_next).view(-1, 1)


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

        # ---- checkpoint: everything needed to continue this run later ----
        # Written every iteration and renamed into place, so a kill (wall clock,
        # OOM, Ctrl-C) at any point leaves a loadable state rather than nothing.
        # Resuming means passing the saved (X, Y) back in as the initial design:
        # Y_train_scaled is recomputed from the current data at the top of each
        # iteration (see above), so the resumed state is identical, and the torch
        # RNG state is restored as well so the continuation is bit-reproducible.
        if checkpoint_path is not None:
            try:
                tmp = checkpoint_path + ".tmp.npz"
                # iteration and history must be ABSOLUTE: on a resume this loop
                # restarts at 0, so a relative count would make a second resume
                # redo work and truncate the best-value history.
                hist = (list(best_prefix) + list(best_vals)[1:]) if best_prefix \
                    else list(best_vals)
                np.savez(tmp,
                         X=X_train_scaled.detach().cpu().numpy(),
                         Y=Y_train.detach().cpu().numpy(),
                         best_vals=np.asarray(hist),
                         iteration=iter_offset + it + 1,
                         rng_state=torch.get_rng_state().numpy())
                os.replace(tmp, checkpoint_path)
            except Exception as e:            # never let bookkeeping kill a run
                print(f"[checkpoint] WARNING: not written: {e}")

    # ---- final state: the fitted ensemble and the data it was fitted on ----
    # `last_samples` are the posterior hyperparameter draws that define the M
    # members, so the ensemble can be rebuilt offline with build_gp_from_posterior
    # without re-running NUTS.
    if final_state_path is not None:
        try:
            hist = (list(best_prefix) + list(best_vals)[1:]) if best_prefix \
                else list(best_vals)
            payload = {"X": X_train_scaled.detach().cpu().numpy(),
                       "Y": Y_train.detach().cpu().numpy(),
                       "best_vals": np.asarray(hist),
                       "hyperprior": str(hyperprior), "method": str(method),
                       "acqfunc": str(acqfunc), "num_gp_samples": int(num_gp_samples)}
            if last_samples is not None:
                for k, v in last_samples.items():
                    payload[f"gp_{k}"] = v.detach().cpu().numpy()
            np.savez(final_state_path, **payload)
        except Exception as e:
            print(f"[final-state] WARNING: not written: {e}")

    return best_vals
