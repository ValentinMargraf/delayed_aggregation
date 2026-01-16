import torch
import LassoBench


def _ensure_2d(X: torch.Tensor) -> torch.Tensor:
    """Make X shape (batch, dim)."""
    return X.unsqueeze(0) if X.ndim == 1 else X

def lasso_synthetic_medium(X: torch.Tensor, noise: bool = False, noise_std: float = 0.0) -> torch.Tensor:
    """
    LassoBench synthetic benchmark (synt_simple), in Hartmann-style function format.

    Args:
        X: Tensor of shape (d,) or (n, d)
        noise: Whether to use noisy version of benchmark
        noise_std: Additional Gaussian noise

    Returns:
        Tensor of shape (n,)
    """
    bench = LassoBench.SyntheticBenchmark(pick_bench='synt_medium', noise=noise)
    X_ = _ensure_2d(X).double()
    # Evaluate row-by-row because LassoBench uses numpy
    vals = []
    for x in X_.cpu().numpy():
        vals.append(bench.evaluate(x))

    f = torch.tensor(vals, dtype=torch.float64, device=X.device)

    if noise_std > 0:
        f = f + noise_std * torch.randn_like(f)

    return f

def lasso_synthetic_simple(X: torch.Tensor, noise: bool = False, noise_std: float = 0.0) -> torch.Tensor:
    """
    LassoBench synthetic benchmark (synt_simple), in Hartmann-style function format.

    Args:
        X: Tensor of shape (d,) or (n, d)
        noise: Whether to use noisy version of benchmark
        noise_std: Additional Gaussian noise

    Returns:
        Tensor of shape (n,)
    """
    bench = LassoBench.SyntheticBenchmark(pick_bench='synt_simple', noise=noise)
    X_ = _ensure_2d(X).double()
    # Evaluate row-by-row because LassoBench uses numpy
    vals = []
    for x in X_.cpu().numpy():
        vals.append(bench.evaluate(x))

    f = torch.tensor(vals, dtype=torch.float64, device=X.device)

    if noise_std > 0:
        f = f + noise_std * torch.randn_like(f)

    return f

def lasso_breast_cancer(X: torch.Tensor, noise: bool = False, noise_std: float = 0.0) -> torch.Tensor:
    """
    LassoBench real benchmark: Breast Cancer (dim = 10).
    """
    bench = LassoBench.RealBenchmark(pick_data='Breast_cancer')
    X_ = _ensure_2d(X).double()

    vals = []
    for x in X_.cpu().numpy():
        vals.append(bench.evaluate(x))

    f = torch.tensor(vals, dtype=X.dtype, device=X.device)

    if noise_std > 0:
        f = f + noise_std * torch.randn_like(f)

    return f


def lasso_dna(X: torch.Tensor, noise: bool = False, noise_std: float = 0.0) -> torch.Tensor:
    """
    LassoBench real benchmark: Breast Cancer (dim = 10).
    """
    bench = LassoBench.RealBenchmark(pick_data='dna')
    X_ = _ensure_2d(X).double()

    vals = []
    for x in X_.cpu().numpy():
        vals.append(bench.evaluate(x))

    f = torch.tensor(vals, dtype=X.dtype, device=X.device)

    if noise_std > 0:
        f = f + noise_std * torch.randn_like(f)

    return f

def lasso_diabetes(X: torch.Tensor, noise: bool = False, noise_std: float = 0.0) -> torch.Tensor:
    """
    LassoBench real benchmark: Diabetes (dim = 8).
    """
    bench = LassoBench.RealBenchmark(pick_data='Diabetes')
    X_ = _ensure_2d(X).double()

    vals = []
    for x in X_.cpu().numpy():
        vals.append(bench.evaluate(x))

    f = torch.tensor(vals, dtype=X.dtype, device=X.device)

    if noise_std > 0:
        f = f + noise_std * torch.randn_like(f)

    return f


