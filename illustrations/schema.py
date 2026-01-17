import torch
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import re
import os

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

# --- 3. DUAL GRID SYSTEM (Optimization for Inkscape) ---
# Grid A: High Res (For accurate calculation of Max/Medoid)
n_calc = 120
xc = torch.linspace(bounds[0, 0], bounds[1, 0], n_calc)
yc = torch.linspace(bounds[0, 1], bounds[1, 1], n_calc)
Xc, Yc = torch.meshgrid(xc, yc, indexing="xy")
grid_calc = torch.stack([Xc.reshape(-1), Yc.reshape(-1)], dim=-1)

# Grid B: Low Res (For lighter SVG plotting)
n_plot = 45  # Reduced node count for Inkscape stability
xp = torch.linspace(bounds[0, 0], bounds[1, 0], n_plot)
yp = torch.linspace(bounds[0, 1], bounds[1, 1], n_plot)
Xp, Yp = torch.meshgrid(xp, yp, indexing="xy")
grid_plot = torch.stack([Xp.reshape(-1), Yp.reshape(-1)], dim=-1)

model_A.eval()
model_B.eval()

# --- 4. Evaluate on Both Grids ---
with torch.no_grad():
    # --- A. CALCULATION PASS (High Res) ---
    post_A_c = model_A(grid_calc)
    mu_A_c = post_A_c.mean
    var_A_c = post_A_c.variance
    post_B_c = model_B(grid_calc)
    mu_B_c = post_B_c.mean
    var_B_c = post_B_c.variance

    # Calc Mixture
    w = 0.5
    mu_mix_c = w * mu_A_c + (1 - w) * mu_B_c
    var_mix_c = (
        (w * var_A_c + (1 - w) * var_B_c)
        + (w * mu_A_c**2 + (1 - w) * mu_B_c**2)
        - mu_mix_c**2
    )
    std_mix_c = var_mix_c.sqrt()

    # Calc UCBs
    beta = 3.0
    ucb_A_c = mu_A_c + beta * var_A_c.sqrt()
    ucb_B_c = mu_B_c + beta * var_B_c.sqrt()
    ucb_mix_c = mu_mix_c + beta * std_mix_c

    # --- B. PLOTTING PASS (Low Res) ---
    post_A_p = model_A(grid_plot)
    mu_A_p = post_A_p.mean
    post_B_p = model_B(grid_plot)
    mu_B_p = post_B_p.mean

    mu_mix_p = w * mu_A_p + (1 - w) * mu_B_p
    # Note: Full variance calc for plotting
    var_mix_p = (
        (w * post_A_p.variance + (1 - w) * post_B_p.variance)
        + (w * mu_A_p**2 + (1 - w) * mu_B_p**2)
        - mu_mix_p**2
    )
    std_mix_p = var_mix_p.sqrt()

    ucb_A_p = mu_A_p + beta * post_A_p.variance.sqrt()
    ucb_B_p = mu_B_p + beta * post_B_p.variance.sqrt()
    ucb_mix_p = mu_mix_p + beta * std_mix_p

    # Reshape Plotting Data
    Z_mu_A = mu_A_p.reshape(n_plot, n_plot).numpy()
    Z_mu_B = mu_B_p.reshape(n_plot, n_plot).numpy()
    Z_mu_mix = mu_mix_p.reshape(n_plot, n_plot).numpy()
    Z_ucb_A = ucb_A_p.reshape(n_plot, n_plot).numpy()
    Z_ucb_B = ucb_B_p.reshape(n_plot, n_plot).numpy()
    Z_ucb_mix = ucb_mix_p.reshape(n_plot, n_plot).numpy()

# Candidates (Using High Res for accuracy)
with torch.no_grad():
    samples_A = post_A_c.sample(torch.Size([15]))
    cands_A = grid_calc[torch.argmax(samples_A, dim=1)]
    samples_B = post_B_c.sample(torch.Size([15]))
    cands_B = grid_calc[torch.argmax(samples_B, dim=1)]
    all_candidates = torch.cat([cands_A, cands_B], dim=0)

medoid_idx = torch.argmin(torch.cdist(all_candidates, all_candidates).sum(dim=1))
medoid_point = all_candidates[medoid_idx]


# --- 5. Helper Functions ---


def slim_svg(filename):
    """Optimizes SVG size for Inkscape by rounding coordinates."""
    with open(filename, "r") as f:
        content = f.read()
    # Round coordinates to 3 decimals
    content = re.sub(r"(\d+\.\d{3})\d+", r"\1", content)
    # Round transforms
    content = re.sub(
        r"(matrix\([^)]+)",
        lambda m: re.sub(r"(\d+\.\d{3})\d+", r"\1", m.group(0)),
        content,
    )
    with open(filename, "w") as f:
        f.write(content)
    print(f"Optimized {filename}")


def save_surface(
    filename,
    X_plot,
    Y_plot,
    Z_plot,
    high_res_Z_flat=None,
    data_pts=None,
    is_ucb=False,
    cmap="coolwarm",
):
    fig = plt.figure(figsize=(5, 4))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)

    ax = fig.add_subplot(111, projection="3d")
    ax.axis("off")
    ax.dist = 6.5  # Zoom in
    ax.set_box_aspect((1, 1, 0.4))  # Flatten aspect ratio

    # 1. Surface (Low Res for small file size)
    surf = ax.plot_surface(
        X_plot.numpy(),
        Y_plot.numpy(),
        Z_plot,
        cmap=cmap,
        edgecolor="none",
        alpha=0.9,
        antialiased=True,
        linewidth=0,
        zorder=2,
    )

    # 2. Floor Shadow (Limited levels for performance)
    z_min = Z_plot.min()
    z_max = Z_plot.max()
    z_span = z_max - z_min
    offset = z_min - z_span * 0.2
    ax.contourf(
        X_plot.numpy(),
        Y_plot.numpy(),
        Z_plot,
        zdir="z",
        offset=offset,
        cmap=cmap,
        alpha=0.3,
        zorder=1,
        levels=12,
    )

    # 3. Details
    if is_ucb and high_res_Z_flat is not None:
        # Use High Res data to find the exact peak
        idx = torch.argmax(high_res_Z_flat)
        mx = grid_calc[idx, 0].item()
        my = grid_calc[idx, 1].item()
        mz = high_res_Z_flat[idx].item()

        # Lift star slightly
        mz_lifted = mz + (z_span * 0.15)

        # Line: From Surface Peak -> Floating Star
        ax.plot(
            [mx, mx],
            [my, my],
            [mz, mz_lifted],
            color="k",
            linestyle=":",
            linewidth=2,
            alpha=0.8,
        )
        ax.scatter(
            [mx],
            [my],
            [mz_lifted],
            c="red",
            s=400,
            marker="*",
            edgecolors="black",
            zorder=100,
        )

    elif data_pts is not None:
        # Lift observations slightly so they float ON TOP of the surface
        lift = z_span * 0.05
        z_values = train_Y_std.squeeze().numpy() + lift
        ax.scatter(
            data_pts[:, 0],
            data_pts[:, 1],
            z_values,
            c="white",
            s=50,
            edgecolors="k",
            linewidth=1.0,
            zorder=50,
            depthshade=False,
        )

    ax.set_zlim(offset, z_max)
    ax.view_init(elev=35, azim=-125)

    plt.savefig(
        filename, transparent=True, bbox_inches="tight", pad_inches=0.0, dpi=300
    )
    plt.close()
    slim_svg(filename)


def save_candidate_aggregation_high_res(filename, X, Y, bg_Z, candidates, medoid):
    """
    Creates the 2D panel showing candidates, lines to medoid, and background contours.
    Uses High Res data for smooth contours.
    """
    fig, ax = plt.subplots(figsize=(5, 5))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.axis("off")

    # 1. Background Contours (Mixture Mean)
    ax.contourf(X.numpy(), Y.numpy(), bg_Z, levels=20, cmap="coolwarm", alpha=0.15)
    # Faint outlines
    ax.contour(
        X.numpy(), Y.numpy(), bg_Z, levels=20, colors="k", linewidths=0.2, alpha=0.1
    )

    # 2. Network Lines
    for pt in candidates:
        ax.plot(
            [pt[0], medoid[0]],
            [pt[1], medoid[1]],
            color="black",
            linestyle="-",
            linewidth=0.8,
            alpha=0.2,
        )

    # 3. Candidates (White dots)
    ax.scatter(
        candidates[:, 0],
        candidates[:, 1],
        c="white",
        edgecolors="#444444",
        linewidth=1.0,
        s=60,
        zorder=2,
    )

    # 4. Medoid (Gold Star)
    ax.scatter(
        medoid[0],
        medoid[1],
        c="gold",
        edgecolors="black",
        linewidth=1.5,
        s=350,
        marker="*",
        zorder=10,
    )

    ax.set_xlim(X.min(), X.max())
    ax.set_ylim(Y.min(), Y.max())

    plt.savefig(
        filename, transparent=True, bbox_inches="tight", pad_inches=0.0, dpi=300
    )
    plt.close()
    slim_svg(filename)


# --- 6. Execution ---
print("Generating Figures...")

# 1. GP Means (Using Low Res for Plotting)
save_surface(
    "01_GP_PriorA_Smooth.svg", Xp, Yp, Z_mu_A, data_pts=train_X, cmap="coolwarm"
)
save_surface(
    "02_GP_PriorB_Wiggly.svg", Xp, Yp, Z_mu_B, data_pts=train_X, cmap="coolwarm"
)
save_surface(
    "03_GP_Mixture.svg", Xp, Yp, Z_mu_mix, data_pts=train_X, cmap="coolwarm"
)

# 2. UCBs (Pass High Res data for star calculation)
save_surface(
    "04_UCB_PriorA.svg",
    Xp,
    Yp,
    Z_ucb_A,
    high_res_Z_flat=ucb_A_c,
    is_ucb=True,
    cmap="viridis",
)
save_surface(
    "05_UCB_PriorB.svg",
    Xp,
    Yp,
    Z_ucb_B,
    high_res_Z_flat=ucb_B_c,
    is_ucb=True,
    cmap="viridis",
)
save_surface(
    "06_UCB_Mixture.svg",
    Xp,
    Yp,
    Z_ucb_mix,
    high_res_Z_flat=ucb_mix_c,
    is_ucb=True,
    cmap="viridis",
)

# 3. Candidate Aggregation (Using High Res for background contours)
# Need to reshape the calculated high-res mean for contour plotting
Z_mu_mix_high = mu_mix_c.reshape(n_calc, n_calc).numpy()

save_candidate_aggregation_high_res(
    "07_Candidate_Selection_HighRes.svg",
    Xc,
    Yc,
    Z_mu_mix_high,
    all_candidates,
    medoid_point,
)

print("Done. Files saved to current directory.")