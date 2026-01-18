import torch
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# BoTorch & GPyTorch
from botorch.models import SingleTaskGP
from botorch.utils import standardize
from gpytorch.kernels import ScaleKernel, RBFKernel

# --- 1. Global Settings ---
plt.rcParams.update(
    {
        "font.family": "serif",
        "figure.autolayout": False,
        "figure.max_open_warning": 0,
        # Clean settings
        "xtick.bottom": False,
        "xtick.labelbottom": False,
        "ytick.left": False,
        "ytick.labelleft": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.bottom": False,
        "axes.spines.left": False,
    }
)

torch.manual_seed(123)


# --- 2. Data & Models ---
def objective_function(X):
    x, y = X[..., 0], X[..., 1]
    return (
        torch.sin(3 * x) * torch.cos(3 * y) / (torch.abs(x) + 0.5) - (x**2 + y**2) / 10
    )


bounds = torch.tensor([[-2.0, -2.0], [2.0, 2.0]])
train_X = (bounds[1] - bounds[0]) * torch.rand(15, 2) + bounds[0]
train_Y = objective_function(train_X).unsqueeze(-1)
train_Y_std = standardize(train_Y)

# Models
model_A = SingleTaskGP(train_X, train_Y_std)
model_A.covar_module = ScaleKernel(RBFKernel())
model_A.covar_module.base_kernel.lengthscale = 1.5
model_A.likelihood.noise = 0.05

model_B = SingleTaskGP(train_X, train_Y_std)
model_B.covar_module = ScaleKernel(RBFKernel())
model_B.covar_module.base_kernel.lengthscale = 0.5
model_B.likelihood.noise = 0.001

# Grid Eval
n_grid = 80
x = torch.linspace(bounds[0, 0], bounds[1, 0], n_grid)
y = torch.linspace(bounds[0, 1], bounds[1, 1], n_grid)
X, Y = torch.meshgrid(x, y, indexing="xy")
grid_points = torch.stack([X.reshape(-1), Y.reshape(-1)], dim=-1)

model_A.eval()
model_B.eval()

with torch.no_grad():
    post_A = model_A(grid_points)
    mu_A = post_A.mean
    var_A = post_A.variance

    post_B = model_B(grid_points)
    mu_B = post_B.mean
    var_B = post_B.variance

    # Mixture
    w = 0.5
    mu_mix = w * mu_A + (1 - w) * mu_B
    var_mix = (
        (w * var_A + (1 - w) * var_B) + (w * mu_A**2 + (1 - w) * mu_B**2) - mu_mix**2
    )
    std_mix = var_mix.sqrt()

    # UCB
    beta = 3.0
    ucb_A = mu_A + beta * var_A.sqrt()
    ucb_B = mu_B + beta * var_B.sqrt()
    ucb_mix = mu_mix + beta * std_mix

    Z_mu_A = mu_A.reshape(n_grid, n_grid).numpy()
    Z_mu_B = mu_B.reshape(n_grid, n_grid).numpy()
    Z_mu_mix = mu_mix.reshape(n_grid, n_grid).numpy()
    Z_ucb_A = ucb_A.reshape(n_grid, n_grid).numpy()
    Z_ucb_B = ucb_B.reshape(n_grid, n_grid).numpy()
    Z_ucb_mix = ucb_mix.reshape(n_grid, n_grid).numpy()

# Candidates
with torch.no_grad():
    samples_A = post_A.sample(torch.Size([15]))
    cands_A = grid_points[torch.argmax(samples_A, dim=1)]
    samples_B = post_B.sample(torch.Size([15]))
    cands_B = grid_points[torch.argmax(samples_B, dim=1)]
    all_candidates = torch.cat([cands_A, cands_B], dim=0)

medoid_idx = torch.argmin(torch.cdist(all_candidates, all_candidates).sum(dim=1))
medoid_point = all_candidates[medoid_idx]

# --- 3. Plotting Functions ---


def save_surface(filename, X, Y, Z, data_pts=None, is_ucb=False, cmap="coolwarm"):
    fig = plt.figure(figsize=(6, 5))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)

    ax = fig.add_subplot(111, projection="3d", computed_zorder=False)
    ax.axis("off")
    ax.dist = 4  # Tight zoom
    # ax.set_box_aspect((1, 1, 0.4))

    # 1. Surface (Order 1)
    surf = ax.plot_surface(
        X.numpy(),
        Y.numpy(),
        Z,
        cmap=cmap,
        edgecolor="none",
        alpha=0.9,
        antialiased=True,
        linewidth=0,
        zorder=2,
    )

    # 2. Floor Shadow
    z_min = Z.min()
    z_span = Z.max() - z_min
    offset = z_min - z_span * 0.2
    ax.contourf(
        X.numpy(), Y.numpy(), Z, zdir="z", offset=offset, cmap=cmap, alpha=0.3, zorder=1
    )

    # 3. Details
    if is_ucb:
        idx = np.argmax(Z)
        mx, my = X.numpy().flatten()[idx], Y.numpy().flatten()[idx]
        mz = Z.flatten()[idx]
        # Lift star slightly too
        mz_lifted = mz + (z_span * 0.2)

        ax.plot(
            [mx, mx],
            [my, my],
            [mz, mz_lifted],
            color="k",
            linestyle=":",
            linewidth=3,
            alpha=1,
        )
        ax.scatter(
            [mx],
            [my],
            [mz_lifted],
            c="red",
            s=1000,
            marker="*",
            edgecolors="black",
            zorder=3,
        )

    elif data_pts is not None:
        # THE FIX: Lift observations slightly so they float ON TOP of the surface
        lift = z_span * 0.0  # or even 0.2
        z_values = train_Y_std.squeeze().numpy() + lift
        # z_values = train_Y_std.squeeze().numpy() + lift

        ax.scatter(
            data_pts[:, 0],
            data_pts[:, 1],
            z_values,
            c="white",
            s=130,
            edgecolors="k",
            linewidth=1.2,
            zorder=50,
            depthshade=False,
        )

    ax.set_zlim(offset, Z.max())
    ax.view_init(elev=35, azim=-125)

    plt.tight_layout()
    plt.savefig(
        filename,
        transparent=True,
        bbox_inches="tight",
        pad_inches=-0.24,
        dpi=300,
    )
    plt.close()
    print(f"Saved {filename}")


def save_2d_selection(filename, X, Y, bg_Z, candidates, medoid):
    fig, ax = plt.subplots(figsize=(5, 5))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.axis("off")

    ax.set_xlim(X.min(), X.max())
    ax.set_ylim(Y.min(), Y.max())

    ax.contourf(X.numpy(), Y.numpy(), bg_Z, levels=20, cmap="Greys", alpha=0.15)

    for pt in candidates:
        ax.plot(
            [pt[0], medoid[0]],
            [pt[1], medoid[1]],
            color="gray",
            linestyle="-",
            linewidth=0.5,
            alpha=0.4,
        )

    ax.scatter(
        candidates[:, 0],
        candidates[:, 1],
        c="red",
        s=1000,
        marker="*",
        edgecolors="black",
    )
    ax.scatter(
        medoid[0],
        medoid[1],
        c="gold",
        edgecolors="black",
        linewidth=1.5,
        s=1000,
        marker="D",
    )

    plt.tight_layout()
    plt.savefig(
        filename, transparent=True, bbox_inches="tight", pad_inches=-0.24, dpi=300
    )
    plt.close()
    print(f"Saved {filename}")


# --- 4. Execution ---
save_surface("01_GP_PriorA_Smooth.svg", X, Y, Z_mu_A, data_pts=train_X, cmap="coolwarm")
save_surface("02_GP_PriorB_Wiggly.svg", X, Y, Z_mu_B, data_pts=train_X, cmap="coolwarm")
save_surface("03_GP_Mixture.svg", X, Y, Z_mu_mix, data_pts=train_X, cmap="coolwarm")
save_surface("04_UCB_PriorA.svg", X, Y, Z_ucb_A, is_ucb=True, cmap="viridis")
save_surface("05_UCB_PriorB.svg", X, Y, Z_ucb_B, is_ucb=True, cmap="viridis")
save_surface("06_UCB_Mixture.svg", X, Y, Z_ucb_mix, is_ucb=True, cmap="viridis")
save_2d_selection(
    "07_Candidate_Selection_2D.svg", X, Y, Z_mu_mix, all_candidates, medoid_point
)
