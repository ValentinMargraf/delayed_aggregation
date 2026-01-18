import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import cdist

# --- Global Settings ---
plt.rcParams.update(
    {
        "figure.autolayout": True,
        "figure.figsize": (4, 4),
        "font.family": "serif",
    }
)

# ==========================================
# 1. MANUAL COORDINATES (EDIT HERE)
# ==========================================
# Format: [x, y] where range is approx -2 to 2
candidates = np.array(
    [
        # --- The Central Top Cluster (3 stars) ---
        [0.0, 1.1],  # Top Center
        [-0.5, 0.7],  # Top Left
        [0.5, 0.7],  # Top Right
        # --- The Outliers (2 stars) ---
        [-1.4, -1.2],  # Bottom Left (Far away)
        [1.5, -1.0],  # Bottom Right (Far away)
    ]
)

num_stars = len(candidates)

# --- 2. Calculate Medoid Logic ---
# We still calculate this mathematically to ensure the lines are correct
dists = cdist(candidates, candidates)
dist_sums = dists.sum(axis=1)
medoid_idx = np.argmin(dist_sums)
medoid_pt = candidates[medoid_idx]

# Split for plotting
others_mask = np.arange(num_stars) != medoid_idx
others_pts = candidates[others_mask]

# --- 3. Generate Shadow Map ---
# Creates blobs exactly where your manual stars are
N = 100
x = np.linspace(-2, 2, N)
y = np.linspace(-2, 2, N)
X, Y = np.meshgrid(x, y)
Z = np.zeros_like(X)
for cx, cy in candidates:
    dist_sq = (X - cx) ** 2 + (Y - cy) ** 2
    Z += np.exp(-dist_sq / (2 * 0.4**2))

# ==========================================
# FIGURE A: "Set of Optimizers" (Input)
# ==========================================
fig1, ax1 = plt.subplots()
ax1.set_xlim(-2, 2)
ax1.set_ylim(-2, 2)
ax1.set_aspect("equal")
ax1.axis("off")

# Shadow
ax1.contourf(X, Y, Z, levels=12, cmap="Greys", alpha=0.25)
ax1.contour(X, Y, Z, levels=12, colors="k", alpha=0.05, linewidths=0.5)

# Stars
ax1.scatter(
    candidates[:, 0],
    candidates[:, 1],
    c="red",
    s=750,
    marker="*",
    edgecolors="black",
    linewidth=1.2,
    zorder=10,
)

plt.savefig(
    "Figure_A_Cluster_Input.svg", transparent=True, bbox_inches="tight", pad_inches=0
)
plt.close()
print("Saved Figure_A_Cluster_Input.svg")

# ==========================================
# FIGURE B: "Medoid Selection" (Result)
# ==========================================
fig2, ax2 = plt.subplots()
ax2.set_xlim(-2, 2)
ax2.set_ylim(-2, 2)
ax2.set_aspect("equal")
ax2.axis("off")

# Network Lines (Distance Visualization)
# for pt in others_pts:
#     ax2.plot(
#         [medoid_pt[0], pt[0]],
#         [medoid_pt[1], pt[1]],
#         color="black",
#         linestyle="-",
#         linewidth=1.0,
#         alpha=0.2,
#     )

# # The "Losers" (Outliers + Cluster neighbors)
# ax2.scatter(
#     others_pts[:, 0],
#     others_pts[:, 1],
#     c="red",
#     s=350,
#     marker="*",
#     edgecolors="black",
#     linewidth=1.0,
#     alpha=0.4,
#     zorder=5,
# )

# The Medoid (The Winner - likely the center of the top cluster)
ax2.scatter(
    medoid_pt[0],
    medoid_pt[1],
    c="gold",
    s=650,
    marker="*",
    edgecolors="black",
    linewidth=1.5,
    zorder=20,
)

plt.savefig(
    "Figure_B_Cluster_Selection.svg",
    transparent=True,
    bbox_inches="tight",
    pad_inches=0,
)
plt.close()
print("Saved Figure_B_Cluster_Selection.svg")
