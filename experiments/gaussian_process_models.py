import torch
from torch import Tensor
import matplotlib.pyplot as plt
from botorch.models import SingleTaskGP
from botorch.acquisition import AcquisitionFunction, UpperConfidenceBound, ExpectedImprovement
from botorch.optim import optimize_acqf
from gpytorch.means import ConstantMean
from gpytorch.kernels import ScaleKernel, RBFKernel, MaternKernel
from gpytorch.likelihoods import GaussianLikelihood
from botorch.fit import fit_gpytorch_mll
from gpytorch.mlls import ExactMarginalLogLikelihood
import pandas as pd
import pyro
import pyro.distributions as dist
from pyro.infer import MCMC, NUTS
from botorch.optim.fit import fit_gpytorch_mll_torch

device = torch.device("cpu")
dtype = torch.float64
DEBUG = False

# -------------------------------------------------
# 1. Helpers for normalization / standardization
# -------------------------------------------------
def normalize_inputs(X):
    X_min, X_max = X.min(dim=0).values, X.max(dim=0).values
    X_scaled = (X - X_min) / (X_max - X_min + 1e-12)
    #print("X_scaled", X_scaled[0])
    #print("X", X)
    return X_scaled, X_min, X_max

def standardize_outputs(Y):
    Y_mean, Y_std = Y.mean(), Y.std()
    Y_std = Y_std if Y_std > 0 else torch.tensor(1.0, device=Y.device, dtype=Y.dtype)
    Y_scaled = (Y - Y_mean) / Y_std
    return Y_scaled, Y_mean, Y_std

# %%
# -------------------------
# Mixture GP predictions
# -------------------------
def mixture_predict(gp_models, X: Tensor):
    mus, vars_ = [], []

    for idx,gp in enumerate(gp_models):
        post = gp.posterior(X)
        if isinstance(post, tuple):
            mean, var = post
        else:
            mean = post.mean.squeeze(-1)
            var = post.variance.squeeze(-1)
        #mean = post.mean.squeeze(-1)
        #var = post.variance.squeeze(-1)
        mus.append(mean)
        vars_.append(var)
    mus = torch.stack(mus)
    vars_ = torch.stack(vars_)
    sigmas = torch.sqrt(torch.clamp(vars_, min=1e-12))
    return mus, vars_, sigmas

# -------------------------------------------------
# 2. Pyro model for MCMC
# -------------------------------------------------
def pyro_gp_model(X, Y):
    n, d = X.shape
    dtype = X.dtype

    # --- Priors for hyperparameters ---
    mu = torch.sqrt(torch.tensor(2.0)) + torch.log(torch.sqrt(torch.tensor(float(d), dtype=dtype)))
    sigma = torch.sqrt(torch.tensor(3.0, dtype=dtype))
    lengthscale = pyro.sample("lengthscale", dist.LogNormal(mu * torch.ones(d, dtype=dtype), sigma * torch.ones(d, dtype=dtype)))

    outputscale = pyro.sample(
        "outputscale",
        dist.Normal(torch.tensor(1, dtype=dtype), torch.tensor(1e-3, dtype=dtype))
    )
    noise = pyro.sample("noise", dist.LogNormal(torch.tensor(-4.0, dtype=dtype), torch.tensor(1.0, dtype=dtype)))

    # Since Y is standardized, prior mean ~ 0
    mean0 = pyro.sample("mean0", dist.Normal(torch.tensor(0.0, dtype=dtype), torch.tensor(1.0, dtype=dtype)))

    # --- Covariance ---
    diff = X[:, None, :] - X[None, :, :]
    # Start with small jitter and increase if needed
    base_jitter = 1e-6
    max_jitter = 1e-1
    jitter = base_jitter

    mean_vec = mean0 * torch.ones(n, dtype=dtype)
    K = outputscale * torch.exp(-0.5 * ((diff / lengthscale) ** 2).sum(-1))

    while True:
        try:
            cov = K + (noise ** 2 + jitter) * torch.eye(n, dtype=dtype)
            pyro.sample("Y", dist.MultivariateNormal(mean_vec, cov), obs=Y.squeeze())
            break  # success — exit loop
        except torch._C._LinAlgError:
            print(f"⚠️ Cholesky failed, increasing jitter to {jitter:.1e}")
            jitter *= 10
            if jitter > max_jitter:
                raise RuntimeError(f"Cholesky failed even at jitter={jitter:.1e}")



# -------------------------
# NUTS-friendly ScoreBO model (Matérn 5/2)
# -------------------------
def score_bo_model(X, Y):
    n, d = X.shape
    dtype = X.dtype
    device = X.device

    # -------------------------
    # Raw unconstrained params for NUTS
    # -------------------------
    raw_lengthscale = pyro.sample(
        "raw_lengthscale",
        dist.Normal(torch.zeros(d, dtype=dtype, device=device),
                    torch.ones(d, dtype=dtype, device=device)).to_event(1)
    )
    raw_outputscale = pyro.sample(
        "raw_outputscale",
        dist.Normal(torch.tensor(0.0, dtype=dtype, device=device),
                    torch.tensor(1.0, dtype=dtype, device=device))
    )
    raw_noise = pyro.sample(
        "raw_noise",
        dist.Normal(torch.tensor(0.0, dtype=dtype, device=device),
                    torch.tensor(1.0, dtype=dtype, device=device))
    )
    mean_c = pyro.sample(
        "mean0",
        dist.Normal(torch.tensor(0.0, dtype=dtype, device=device),
                    torch.tensor(1.0, dtype=dtype, device=device))
    )

    # -------------------------
    # Transform to positive space
    # -------------------------
    lengthscale = torch.nn.functional.softplus(raw_lengthscale)
    outputscale = torch.nn.functional.softplus(raw_outputscale)
    noise = torch.nn.functional.softplus(raw_noise)

    # -------------------------
    # Apply priors via pyro.factor (Gamma approximation using log-densities)
    # Note: We can approximate Gamma with logprob directly or use LogNormal if preferred
    # -------------------------
    # Original ScoreBO priors
    # lengthscale ~ Gamma(3, 6)
    pyro.factor("lengthscale_prior",
                dist.Gamma(3.0, 6.0).log_prob(lengthscale).sum())
    # outputscale ~ Gamma(2.0, 0.15)
    pyro.factor("outputscale_prior",
                dist.Gamma(2.0, 0.15).log_prob(outputscale))
    # noise ~ Gamma(1.1, 0.05)
    pyro.factor("noise_prior",
                dist.Gamma(1.1, 0.05).log_prob(noise))

    # -------------------------
    # Matérn 5/2 kernel
    # -------------------------
    diff = X[:, None, :] - X[None, :, :]  # [n, n, d]
    ls = lengthscale.view(1, 1, d)
    r = torch.sqrt(((diff / ls) ** 2).sum(-1) + 1e-12)
    sqrt5_r = torch.sqrt(torch.tensor(5.0, dtype=dtype, device=device)) * r
    K = outputscale * (1.0 + sqrt5_r + (5.0 / 3.0) * r**2) * torch.exp(-sqrt5_r)

    # -------------------------
    # Add noise variance + adaptive jitter
    # -------------------------
    base_jitter = 1e-6
    max_jitter = 1e-1
    jitter = base_jitter
    mean_vec = mean_c * torch.ones(n, dtype=dtype, device=device)
    eye = torch.eye(n, dtype=dtype, device=device)

    for attempt in range(10):
        try:
            cov = K + (noise + jitter) * eye
            # Use cholesky to ensure PD
            L = torch.linalg.cholesky(cov)
            pyro.sample("Y", dist.MultivariateNormal(mean_vec, covariance_matrix=cov), obs=Y.squeeze())
            break
        except RuntimeError as e:
            jitter *= 10.0
            if jitter > max_jitter:
                # Optional: compute min eigenvalue for diagnostics
                try:
                    sym_cov = 0.5 * (cov + cov.T)
                    min_eig = torch.linalg.eigvalsh(sym_cov).min().item()
                except Exception:
                    min_eig = None
                raise RuntimeError(
                    f"Cholesky failed after jitter={jitter:.1e}, min_eig={min_eig}. "
                    "Consider stronger priors or different reparameterization."
                )


# -------------------------
# Pyro GP model (BoTorch-style)
# -------------------------
def default_botorch_rbf_model(X, Y):
    """
    Pyro model compatible with NUTS. Uses raw unconstrained params and softplus transforms.
    Expects:
      X: (n, d) torch tensor
      Y: (n,) or (n,1) torch tensor (standardized)
    """
    n, d = X.shape
    dtype = X.dtype
    device = X.device

    # BoTorch dimension-scaled LogNormal prior params (on transformed lengthscale)
    mu_length = torch.sqrt(torch.tensor(2.0, dtype=dtype, device=device)) + torch.log(
        torch.sqrt(torch.tensor(float(d), dtype=dtype, device=device))
    )
    sigma_length = torch.sqrt(torch.tensor(3.0, dtype=dtype, device=device))

    # Noise prior params (LogNormal)
    mu_noise = torch.tensor(-4.0, dtype=dtype, device=device)
    sigma_noise = torch.tensor(1.0, dtype=dtype, device=device)

    # Outputscale prior (LogNormal) — BoTorch sometimes fixes outputscale at 1; keep flexible
    mu_output = torch.tensor(0.0, dtype=dtype, device=device)
    sigma_output = torch.tensor(0.25, dtype=dtype, device=device)

    # -------------------------
    # Raw (unconstrained) parameters sampled by NUTS
    # -------------------------
    raw_lengthscale = pyro.sample(
        "raw_lengthscale",
        dist.Normal(torch.zeros(d, dtype=dtype, device=device),
                    torch.ones(d, dtype=dtype, device=device)).to_event(1),
    )

    raw_outputscale = pyro.sample(
        "raw_outputscale",
        dist.Normal(torch.zeros(1, dtype=dtype, device=device),
                    torch.ones(1, dtype=dtype, device=device))
    )

    raw_noise = pyro.sample(
        "raw_noise",
        dist.Normal(torch.tensor(0.0, dtype=dtype, device=device),
                    torch.tensor(1.0, dtype=dtype, device=device))
    )

    # mean can be unconstrained
    mean0 = pyro.sample(
        "mean0",
        dist.Normal(torch.tensor(0.0, dtype=dtype, device=device),
                    torch.tensor(1.0, dtype=dtype, device=device))
    )

    # -------------------------
    # Transform to positive (physical) space
    # -------------------------
    lengthscale = torch.nn.functional.softplus(raw_lengthscale)
    outputscale = torch.nn.functional.softplus(raw_outputscale).squeeze()
    noise = torch.nn.functional.softplus(raw_noise)

    # -------------------------
    # Apply LogNormal priors on transformed params (via pyro.factor)
    # -------------------------
    pyro.factor(
        "lengthscale_prior",
        dist.LogNormal(mu_length, sigma_length).log_prob(lengthscale).sum()
    )
    pyro.factor(
        "outputscale_prior",
        dist.LogNormal(mu_output, sigma_output).log_prob(outputscale)
    )
    pyro.factor(
        "noise_prior",
        dist.LogNormal(mu_noise, sigma_noise).log_prob(noise)
    )

    # -------------------------
    # RBF (ARD) kernel, with outputscale and noise
    # -------------------------
    diff = X[:, None, :] - X[None, :, :]  # [n, n, d]
    # Broadcasting: (diff / lengthscale) -> [n, n, d], lengthscale is [d]
    K = outputscale * torch.exp(-0.5 * ((diff / lengthscale) ** 2).sum(-1))  # [n, n]

    # Add jitter adaptively if needed
    base_jitter = 1e-6
    max_jitter = 1e-1
    jitter = base_jitter
    # noise is already positive and represents standard deviation; we add noise^2 on diagonal
    while True:
        try:
            cov = K + (noise ** 2 + jitter) * torch.eye(n, dtype=dtype, device=device)
            mean_vec = mean0 * torch.ones(n, dtype=dtype, device=device)
            pyro.sample("Y", dist.MultivariateNormal(mean_vec, cov), obs=Y.squeeze())
            break
        except RuntimeError as e:
            # PyTorch typically raises RuntimeError on cholesky failures
            # increase jitter and retry; re-raise if we exceed max jitter
            jitter *= 10.0
            if jitter > max_jitter:
                raise RuntimeError(f"Cholesky / PD failed even at jitter={jitter:.1e}") from e
            # else loop and retry with larger jitter

# -------------------------
# MCMC runner + postprocessing
# -------------------------
def run_mcmc(X_train, Y_train, num_samples=256, thinning=16, warmup_steps=512, hyperprior="default_botorch_rbf"):
    """
    Runs NUTS MCMC on default_botorch_rbf_model and returns transformed (physical-space) posterior samples.
    Returns a dict with keys:
       'lengthscale', 'outputscale', 'noise', 'mean0'
    Each entry is a tensor of shape [num_samples, ...] (already thinned).
    """
    # Build NUTS using the model above
    if hyperprior == "default_botorch_rbf":
        nuts = NUTS(default_botorch_rbf_model, jit_compile=False, full_mass=True, ignore_jit_warnings=True, max_tree_depth=6)
    elif hyperprior == "scorebo":
        nuts = NUTS(score_bo_model, jit_compile=False, full_mass=True,
                    ignore_jit_warnings=True, max_tree_depth=6)

    mcmc = MCMC(nuts, warmup_steps=warmup_steps, num_samples=num_samples, disable_progbar=False)
    # Make sure inputs are float tensors with consistent dtype/device
    X_train = X_train.contiguous()
    Y_train = Y_train.contiguous()
    mcmc.run(X_train, Y_train.squeeze())

    raw_samples = mcmc.get_samples()  # dict of raw_* and mean0
    # thin
    thinned = {k: v[::thinning].detach().cpu() for k, v in raw_samples.items()}

    # Transform unconstrained -> constrained (softplus) and return under BoTorch-style keys
    transformed = {}
    if "raw_lengthscale" in thinned:
        transformed["lengthscale"] = torch.nn.functional.softplus(thinned["raw_lengthscale"])  # [S, d]
    if "raw_outputscale" in thinned:
        transformed["outputscale"] = torch.nn.functional.softplus(thinned["raw_outputscale"].squeeze(-1))  # [S]
    if "raw_noise" in thinned:
        transformed["noise"] = torch.nn.functional.softplus(thinned["raw_noise"])  # [S]
    if "mean0" in thinned:
        transformed["mean0"] = thinned["mean0"]  # [S] or [S,1]

    return transformed


def get_mcmc(gp):
    # Step 2: Extract MCMC samples from the fitted model
    # Note: SaasFullyBayesianSingleTaskGP has a `state_dict()` containing the samples
    state_dict = gp.state_dict()
    #print("state ", state_dict)
    def softplus_transform(x):
        return torch.nn.functional.softplus(x)

    # Extract MCMC samples (raw, unconstrained values)
    mcmc_samples_raw = {
        "mean0": state_dict["mean_module.raw_constant"],
        "lengthscale": state_dict["covar_module.base_kernel.raw_lengthscale"],
        "outputscale": state_dict["covar_module.raw_outputscale"],
    }

    # Include noise if available
    if "likelihood.noise_covar.raw_noise" in state_dict:
        mcmc_samples_raw["noise"] = state_dict["likelihood.noise_covar.raw_noise"]

    # Transform unconstrained samples into physical space
    mcmc_samples = {
        "mean0": mcmc_samples_raw["mean0"],  # mean can stay as-is (can be positive or negative)
        "lengthscale": softplus_transform(mcmc_samples_raw["lengthscale"]),
        "outputscale": softplus_transform(mcmc_samples_raw["outputscale"]),
        "noise": softplus_transform(mcmc_samples_raw["noise"]) if "noise" in mcmc_samples_raw else None,
    }

    return mcmc_samples

# -------------------------------------------------
# 4. Build GP from posterior sample (scaled domain)
# -------------------------------------------------
def build_gp_from_posterior(X_train, Y_train, posterior_sample, kernel="matern52"):
    #X_train_scaled, _, _ = normalize_inputs(X_train)
    #Y_train_scaled, _, _ = standardize_outputs(Y_train)

    device = X_train.device
    dtype = X_train.dtype
    d = X_train.shape[1]

    noise_value = posterior_sample["noise"].to(dtype=dtype, device=device)

    #print("Noise value:", noise_value)
    #print("mean ", posterior_sample["mean0"])
    #print("lengthscale ", posterior_sample["lengthscale"])
    #print("out ", posterior_sample["outputscale"].to(dtype=dtype, device=device))

    mean_module = ConstantMean()
    mean_module.initialize(constant=posterior_sample["mean0"].to(dtype=dtype, device=device))
    mean_module.constant.requires_grad_(False)

    if kernel == "rbf":
        covar_module = ScaleKernel(RBFKernel(ard_num_dims=d))
    elif kernel == "matern52":
        covar_module = ScaleKernel(MaternKernel(nu=2.5, ard_num_dims=d))
    lengthscale = posterior_sample["lengthscale"].to(dtype=dtype, device=device).flatten()
    covar_module.base_kernel.initialize(lengthscale=lengthscale)
    covar_module.initialize(outputscale=posterior_sample["outputscale"].to(dtype=dtype, device=device))


    noise_value = torch.clamp(noise_value, min=1e-4)
    likelihood = GaussianLikelihood()
    likelihood.initialize(noise=noise_value)

    gp = SingleTaskGP(
        X_train,
        Y_train,
        mean_module=mean_module,
        input_transform=None,       # already normalized
        outcome_transform=None,     # already standardized
    )
    gp.covar_module = covar_module
    gp.likelihood = likelihood
    gp.eval()
    gp.likelihood.eval()
    # Lengthscale
    if hasattr(gp.covar_module, "base_kernel"):  # e.g., ScaleKernel
        lengthscale = gp.covar_module.base_kernel.lengthscale.detach().cpu().numpy()
        outputscale = gp.covar_module.outputscale.detach().cpu().numpy()
    else:  # e.g., just RBFKernel
        lengthscale = gp.covar_module.lengthscale.detach().cpu().numpy()
        outputscale = None

    # Noise
    noise = gp.likelihood.noise.detach().cpu().numpy()

    # Mean
    mean = gp.mean_module.constant.detach().cpu().numpy() if hasattr(gp.mean_module, "constant") else None
    if DEBUG:
        print(f"Lengthscale: {lengthscale}")
        print(f"Outputscale: {outputscale}")
        print(f"Noise: {noise}")
        print(f"Mean: {mean}")
        print("covar module", covar_module)
    return gp

def build_gp_from_lengthscale(X_train, Y_train, lengthscale, kernel="matern52"):
    #X_train_scaled, _, _ = normalize_inputs(X_train)
    #Y_train_scaled, _, _ = standardize_outputs(Y_train)

    device = X_train.device
    dtype = X_train.dtype
    d = X_train.shape[1]

    noise_value = torch.tensor(1e-3, dtype=dtype, device=device)

    #print("Noise value:", noise_value)
    #print("mean ", posterior_sample["mean0"])
    #print("lengthscale ", posterior_sample["lengthscale"])
    #print("out ", posterior_sample["outputscale"].to(dtype=dtype, device=device))

    mean_module = ConstantMean()
    mean_module.initialize(constant=torch.tensor(0, dtype=dtype, device=device))
    mean_module.constant.requires_grad_(False)

    if kernel == "rbf":
        covar_module = ScaleKernel(RBFKernel(ard_num_dims=d))
    elif kernel == "matern52":
        covar_module = ScaleKernel(MaternKernel(nu=2.5, ard_num_dims=d))

    lengthscale = torch.tensor(lengthscale, dtype=dtype, device=device)
    covar_module.base_kernel.initialize(lengthscale=lengthscale)
    covar_module.initialize(outputscale=torch.tensor(1, dtype=dtype, device=device))


    noise_value = torch.clamp(noise_value, min=1e-4)
    likelihood = GaussianLikelihood()
    likelihood.initialize(noise=noise_value)

    gp = SingleTaskGP(
        X_train,
        Y_train,
        mean_module=mean_module,
        input_transform=None,       # already normalized
        outcome_transform=None,     # already standardized
    )
    gp.covar_module = covar_module
    gp.likelihood = likelihood
    gp.eval()
    gp.likelihood.eval()
    # Lengthscale
    if hasattr(gp.covar_module, "base_kernel"):  # e.g., ScaleKernel
        lengthscale = gp.covar_module.base_kernel.lengthscale.detach().cpu().numpy()
        outputscale = gp.covar_module.outputscale.detach().cpu().numpy()
    else:  # e.g., just RBFKernel
        lengthscale = gp.covar_module.lengthscale.detach().cpu().numpy()
        outputscale = None

    # Noise
    noise = gp.likelihood.noise.detach().cpu().numpy()

    # Mean
    mean = gp.mean_module.constant.detach().cpu().numpy() if hasattr(gp.mean_module, "constant") else None
    return gp

# -------------------------------------------------
# 5. Untransform predictions if needed
# -------------------------------------------------
def unnormalize_inputs(X_scaled, X_min, X_max):
    return X_scaled * (X_max - X_min) + X_min

def unstandardize_outputs(Y_scaled, Y_mean, Y_std):
    return Y_scaled * Y_std + Y_mean

# -------------------------
# Pyro fully Bayesian GP model
# -------------------------
def score_bo(X, Y):
    n, d = X.shape

    # --- Priors for hyperparameters ---
    mu = torch.sqrt(torch.tensor(2.0)) + torch.log(torch.sqrt(torch.tensor(float(d), dtype=dtype)))
    sigma = torch.sqrt(torch.tensor(3.0, dtype=dtype))
    lengthscale = pyro.sample("lengthscale", dist.LogNormal(mu * torch.ones(d, dtype=dtype), sigma * torch.ones(d, dtype=dtype)))

    outputscale = pyro.sample(
        "outputscale",
        dist.Normal(torch.tensor(1, dtype=dtype), torch.tensor(1e-3, dtype=dtype))
    )
    noise = pyro.sample("noise", dist.LogNormal(torch.tensor(-4.0, dtype=dtype), torch.tensor(1.0, dtype=dtype)))

    # Since Y is standardized, prior mean ~ 0
    mean_c = pyro.sample("mean0", dist.Normal(torch.tensor(0.0, dtype=dtype), torch.tensor(1.0, dtype=dtype)))


    # Priors
    #lengthscale = pyro.sample(
    #    "lengthscale",
    #    dist.Gamma(torch.tensor(3.0, dtype=dtype), torch.tensor(6.0, dtype=dtype)).expand([d]).to_event(1)
    #)
    #outputscale = pyro.sample(
    #    "outputscale",
    #    dist.Gamma(torch.tensor(2.0, dtype=dtype), torch.tensor(0.15, dtype=dtype))
    #)
    #noise = pyro.sample(
    #    "noise",
    #    dist.Gamma(torch.tensor(1.1, dtype=dtype), torch.tensor(0.05, dtype=dtype))
    #)
    #mean_c = pyro.sample(
    #    "mean0",
    #    dist.Normal(torch.tensor(0.0, dtype=dtype), torch.tensor(1.0, dtype=dtype))
    #)

    # --- Matérn 5/2 kernel ---
    # ensure shapes/broadcasting correct
    diff = X[:, None, :] - X[None, :, :]  # (n, n, d)
    # divide by lengthscale per-dim
    ls = lengthscale.view(1, 1, d)
    r = torch.sqrt(((diff / ls) ** 2).sum(-1) + 1e-12)  # (n, n)

    sqrt5_r = torch.sqrt(torch.tensor(5.0, dtype=dtype, device=device)) * r
    K = outputscale * (1.0 + sqrt5_r + (5.0 / 3.0) * r**2) * torch.exp(-sqrt5_r)

    # --- Add noise variance + robust jitter to diagonal ---
    base_jitter = 1e-6
    max_jitter = 1e-1
    jitter = base_jitter

    mean_vec = mean_c * torch.ones(n, dtype=dtype, device=device)

    diag_noise = noise
    eye = torch.eye(n, dtype=dtype, device=device)

    # bounded jitter attempts
    for attempt in range(10):  # tries: 1e-6, 1e-5, ..., 1e0 (cap is below)
        try:
            cov = K + (diag_noise + jitter) * eye
            # use torch.linalg.cholesky to force early failure if not PD
            L = torch.linalg.cholesky(cov)
            # If Cholesky succeeded we can sample the multivariate normal
            pyro.sample("Y", dist.MultivariateNormal(loc=mean_vec, covariance_matrix=cov), obs=Y.squeeze())
            break
        except RuntimeError as e:
            # Cholesky failure
            jitter *= 10.0
            if jitter > max_jitter:
                # final failure: raise a clearer error with diagnostics
                # compute min eigenvalue for debugging (optional, might be expensive)
                try:
                    # symmetricize to avoid numerical asymmetry
                    sym_cov = 0.5 * (cov + cov.T)
                    eigvals = torch.linalg.eigvalsh(sym_cov)
                    min_eig = eigvals.min().item()
                except Exception:
                    min_eig = None
                raise RuntimeError(
                    f"Cholesky failed even after increasing jitter to {jitter:.1e}. "
                    f"Last min_eig={min_eig}. Consider stronger priors, reparameterization, "
                    "or using gp libraries with robust numerics."
                )
