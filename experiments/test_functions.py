import torch
from torch import Tensor

device = torch.device("cpu")
dtype = torch.float64
# -------------------------
# Utility: rescale [0,1] → [a,b]
# -------------------------
def rescale(X: Tensor, bounds: torch.Tensor) -> Tensor:
    """Rescale from [0,1]^d to [low, high]^d given bounds tensor of shape (2, d)."""
    low, high = bounds[0], bounds[1]
    return low + (high - low) * X

# -------------------------
# Rosenbrock 4D
# -------------------------
def rosenbrock4(X: Tensor, noise_std: float = 0.0) -> Tensor:
    X_ = X.unsqueeze(0) if X.ndim == 1 else X
    # Rosenbrock: sum_{i=1}^{d-1} [100*(x_{i+1}-x_i^2)^2 + (1-x_i)^2]
    f = torch.sum(100.0 * (X_[:, 1:] - X_[:, :-1]**2)**2 + (1 - X_[:, :-1])**2, dim=-1)
    if noise_std > 0:
        f = f + noise_std * torch.randn_like(f)
    return f


# -------------------------
# Hartmann 6D
# -------------------------
def hartmann6(X: Tensor, noise_std: float = 0.0) -> Tensor:
    alpha = torch.tensor([1.0, 1.2, 3.0, 3.2], dtype=X.dtype, device=X.device)
    A = torch.tensor([
        [10, 3, 17, 3.5, 1.7, 8],
        [0.05, 10, 17, 0.1, 8, 14],
        [3, 3.5, 1.7, 10, 17, 8],
        [17, 8, 0.05, 10, 0.1, 14]
    ], dtype=X.dtype, device=X.device)
    P = 1e-4 * torch.tensor([
        [1312, 1696, 5569, 124, 8283, 5886],
        [2329, 4135, 8307, 3736, 1004, 9991],
        [2348, 1451, 3522, 2883, 3047, 6650],
        [4047, 8828, 8732, 5743, 1091, 381]
    ], dtype=X.dtype, device=X.device)

    X_ = X.unsqueeze(0) if X.ndim == 1 else X
    total = torch.zeros(X_.shape[0], dtype=X.dtype, device=X.device)
    for i in range(4):
        total += alpha[i] * torch.exp(-torch.sum(A[i] * (X_ - P[i])**2, dim=-1))
    f = -total  # minimization
    if noise_std > 0:
        f = f + noise_std * torch.randn_like(f)
    return f


# -------------------------
# Branin 2D
# -------------------------
def branin2(X: Tensor, noise_std: float = 0.0) -> Tensor:
    # X is 2D
    a = 1.0
    b = 5.1 / (4.0 * torch.pi**2)
    c = 5.0 / torch.pi
    r = 6.0
    s = 10.0
    t = 1.0 / (8.0 * torch.pi)

    X_ = X.unsqueeze(0) if X.ndim == 1 else X
    x1 = X_[:, 0]
    x2 = X_[:, 1]
    f = a * (x2 - b * x1**2 + c * x1 - r)**2 + s * (1 - t) * torch.cos(x1) + s
    if noise_std > 0:
        f = f + noise_std * torch.randn_like(f)
    return f
# -------------------------
# Hartmann3 function
# -------------------------
def hartmann3(X: Tensor, noise_std: float = 0.0) -> Tensor:
    alpha = torch.tensor([1.0, 1.2, 3.0, 3.2], dtype=dtype, device=device)
    A = torch.tensor([[3.0, 10.0, 30.0],
                      [0.1, 10.0, 35.0],
                      [3.0, 10.0, 30.0],
                      [0.1, 10.0, 35.0]], dtype=dtype, device=device)
    P = torch.tensor([[3689, 1170, 2673],
                      [4699, 4387, 7470],
                      [1091, 8732, 5547],
                      [381, 5743, 8828]], dtype=dtype, device=device) * 1e-4
    X_ = X.unsqueeze(0) if X.ndim == 1 else X
    total = torch.zeros(X_.shape[0], dtype=dtype, device=device)
    for i in range(4):
        total += alpha[i] * torch.exp(-torch.sum(A[i] * (X_ - P[i])**2, dim=-1))
    y = -total  # minimization problem
    if noise_std > 0:
        y = y + noise_std * torch.randn_like(y)

    return y

def ackley(X: Tensor, dim: int, noise_std: float = 0.0) -> Tensor:
    """
    Dimension-agnostic Ackley function.

    Args:
        X: Tensor of shape (dim,) or (n, dim)
        dim: Dimensionality of the input
        noise_std: Optional Gaussian noise std.

    Returns:
        Tensor of shape (n,) with function values.
    """
    # Ensure correct shape
    X_ = X.unsqueeze(0) if X.ndim == 1 else X
    assert X_.shape[1] == dim, f"Expected input dimension {dim}, got {X_.shape[1]}"

    # Ackley function
    term1 = -20.0 * torch.exp(-0.2 * torch.sqrt(torch.mean(X_**2, dim=1)))
    term2 = -torch.exp(torch.mean(torch.cos(2 * torch.pi * X_), dim=1))
    f = term1 + term2 + 20.0 + torch.e

    # Optional noise
    if noise_std > 0:
        f = f + noise_std * torch.randn_like(f)

    return f


def rastrigin(X: Tensor, dim: int, noise_std: float = 0.0) -> Tensor:
    """
    Rastrigin function in `dim` dimensions.

    Args:
        X: Tensor of shape (dim,) or (n, dim)
        dim: Dimensionality of the input (e.g., 4, 8)
        noise_std: Optional Gaussian noise std.

    Returns:
        Tensor of shape (n,) with function values.
    """
    # Ensure correct shape
    X_ = X.unsqueeze(0) if X.ndim == 1 else X
    assert X_.shape[1] == dim, f"Expected input dimension {dim}, got {X_.shape[1]}"

    # Rastrigin formula
    f = torch.sum(X_**2 - 10 * torch.cos(2 * torch.pi * X_) + 10, dim=-1)

    # Add optional noise
    if noise_std > 0:
        f = f + noise_std * torch.randn_like(f)

    return f

def griewank(X: Tensor, dim: int, noise_std: float = 0.0) -> Tensor:
    """
    Griewank function in `dim` dimensions.

    Args:
        X: Tensor of shape (dim,) or (n, dim)
        dim: Dimensionality of the input (e.g., 3, 10)
        noise_std: Optional Gaussian noise std.

    Returns:
        Tensor of shape (n,) with function values.
    """
    # Ensure correct shape
    X_ = X.unsqueeze(0) if X.ndim == 1 else X
    assert X_.shape[1] == dim, f"Expected input dimension {dim}, got {X_.shape[1]}"

    # Precompute index denominator (1..dim)
    idx = torch.arange(1, dim + 1, dtype=X.dtype, device=X.device)

    # Griewank definition
    term1 = torch.sum(X_**2 / 4000.0, dim=-1)
    term2 = torch.prod(torch.cos(X_ / torch.sqrt(idx)), dim=-1)
    f = term1 - term2 + 1.0

    # Optional Gaussian noise
    if noise_std > 0:
        f = f + noise_std * torch.randn_like(f)

    return f





def levy(X: Tensor, dim: int, noise_std: float = 0.0) -> Tensor:
    """
    Lévy function in `dim` dimensions.

    Args:
        X: Tensor of shape (dim,) or (n, dim)
        dim: Dimensionality of the input
        noise_std: Optional Gaussian noise std.

    Returns:
        Tensor of shape (n,) with function values.
    """
    # Ensure correct shape
    X_ = X.unsqueeze(0) if X.ndim == 1 else X
    assert X_.shape[1] == dim, f"Expected input dimension {dim}, got {X_.shape[1]}"

    # Step 1: Compute w_i = 1 + (x_i - 1)/4
    w = 1 + (X_ - 1) / 4

    # Step 2: Evaluate the Lévy function
    term1 = torch.sin(torch.pi * w[:, 0])**2

    wi = w[:, :-1]
    sum_term = torch.sum((wi - 1)**2 * (1 + 10 * torch.sin(torch.pi * wi + 1)**2), dim=-1)

    wd = w[:, -1]
    termd = (wd - 1)**2 * (1 + torch.sin(2 * torch.pi * wd)**2)

    f = term1 + sum_term + termd

    # Optional noise
    if noise_std > 0:
        f = f + noise_std * torch.randn_like(f)

    return f

import os
import numpy as np
import pandas as pd

class GPSampler:
    def __init__(self, dim: int, seed: int, sigma: float = 1.0, noise_std:float = 0.0):
        self.dim = dim
        self.seed = seed
        self.SIGMA = sigma
        self.noise_std = noise_std

        base_dir = os.path.dirname(os.path.abspath(__file__))
        path = os.path.join(
            base_dir,
            f"gpsamples/csv/cfg_{dim}_{seed}.csv"
        )
        self._read_csv(path)

        self.rng = np.random.default_rng(seed)

    def _read_csv(self, path):
        data = pd.read_csv(path)
        self.w = data.iloc[:, 0:-2].to_numpy()
        self.b = data.iloc[:, -2].to_numpy().reshape(-1, 1)
        self.theta = data.iloc[:, -1].to_numpy().reshape(-1, 1)

    def __call__(self, X: Tensor) -> Tensor:
        if X.ndim == 1:
            X = X.unsqueeze(0)

        assert X.shape[-1] == self.dim, (
            f"Expected input dim {self.dim}, got {X.shape[-1]}"
        )

        # (n, d)
        x = X.detach().cpu().numpy()
        y = len(self.b) * np.mean(
            self.theta
            * np.sqrt(2 * self.SIGMA / len(self.b))
            * np.cos(self.w @ x.T + self.b),
            axis=0,
        )

        y = torch.tensor(y, dtype=torch.float64)

        if self.noise_std > 0:
            y = y + torch.randn_like(y) * self.noise_std

        return y

