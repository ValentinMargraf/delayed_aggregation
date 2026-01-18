import matplotlib.pyplot as plt
import numpy as np

# --- Global Settings ---
plt.rcParams.update(
    {
        "figure.autolayout": True,
        "figure.figsize": (4, 4),
        "font.family": "serif",
    }
)

# ==========================================
# 1. MANUAL COORDINATES
# ==========================================
# Same coordinates as before to ensure alignment
candidates = np.array(
    [
        [0.0, 1.1],  # Top Center
        [-0.5, 0.7],  # Top Left
        [0.5, 0.7],  # Top Right
        [-1.4, -1.2],  # Bottom Left
        [1.5, -1.0],  # Bottom Right
    ]
)

# ==========================================
# GENERATE GROUP PLOT
# ==========================================

fig, ax = plt.subplots()

# CRITICAL: Fixed limits for Inkscape alignment
ax.set_xlim(-2, 2)
ax.set_ylim(-2, 2)
ax.set_aspect("equal")
ax.axis("off")

# Plot ALL candidates as Red Stars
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

filename = "All_Candidates_Red.svg"
plt.savefig(filename, transparent=True, bbox_inches="tight", pad_inches=0)
plt.close()

print(f"Saved {filename}")
