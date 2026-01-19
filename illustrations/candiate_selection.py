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
# 1. DATA SETUP
# ==========================================
candidates = np.array(
    [
        [0.0, 1.1],  # Cluster
        [-0.5, 0.7],  # Cluster
        [0.5, 0.7],  # Cluster
        [-1.4, -1.2],  # Outlier
        [1.5, -1.0],  # Outlier
    ]
)

# Identify Medoid
dists = cdist(candidates, candidates)
medoid_idx = np.argmin(dists.sum(axis=1))


# ==========================================
# 2. HELPER: SETUP CLEAN GRID STYLE
# ==========================================
def setup_styled_ax(ax):
    # Strict limits to match your previous figures
    ax.set_xlim(-2, 2)
    ax.set_ylim(-2, 2)
    ax.set_aspect("equal")

    # EMULATE SEABORN WHITEGRID
    # 1. Turn on the grid
    ax.grid(True, color="#E0E0E0", linestyle="-", linewidth=1.2, zorder=0)
    ax.set_axisbelow(True)  # Force grid behind stars

    # 2. Borders (Spines) - Light Grey
    for spine in ax.spines.values():
        spine.set_edgecolor("#CCCCCC")
        spine.set_linewidth(1.0)

    # 3. Remove Tick Labels and Marks (Clean look)
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.tick_params(axis="both", which="both", length=0)


# ==========================================
# FIGURE 1: ALL CANDIDATES (RED)
# ==========================================
fig, ax = plt.subplots()
setup_styled_ax(ax)

ax.scatter(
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
    "Fig_All_Candidates_Grid.svg",
    transparent=True,
    bbox_inches="tight",
    pad_inches=0.02,
)
plt.close()
print("Saved Fig_All_Candidates_Grid.svg")

# ==========================================
# FIGURE 2: SELECTED CANDIDATE (GOLD)
# ==========================================
fig, ax = plt.subplots()
setup_styled_ax(ax)

# Only plot the medoid
ax.scatter(
    [candidates[medoid_idx, 0]],
    [candidates[medoid_idx, 1]],
    c="gold",
    s=750,
    marker="*",
    edgecolors="black",
    linewidth=1.2,
    zorder=10,
)

plt.savefig(
    "Fig_Selected_Candidate_Grid.svg",
    transparent=True,
    bbox_inches="tight",
    pad_inches=0.02,
)
plt.close()
print("Saved Fig_Selected_Candidate_Grid.svg")
