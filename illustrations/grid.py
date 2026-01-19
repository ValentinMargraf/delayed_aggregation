import matplotlib.pyplot as plt
import numpy as np

# --- Global Settings (Must match your star scripts) ---
plt.rcParams.update(
    {
        "figure.autolayout": True,
        "figure.figsize": (4, 4),
        "font.family": "serif",
    }
)

# ==========================================
# GENERATE GRID LAYER
# ==========================================
fig, ax = plt.subplots()

# 1. Strict Limits (Matches Star plots)
ax.set_xlim(-2, 2)
ax.set_ylim(-2, 2)
ax.set_aspect("equal")
ax.axis("off")

# 2. Draw the Grid
# We draw lines manually to ensure they look perfect in Inkscape
# (ax.grid() can sometimes be finicky with axis('off'))

grid_color = "#DDDDDD"  # Pale Grey
border_color = "#BBBBBB"  # Slightly darker for the frame
step = 0.5  # Grid spacing

# Vertical Lines
for x in np.arange(-2, 2.01, step):
    lw = 1.5 if abs(x) == 2 else 0.8  # Thicker borders
    color = border_color if abs(x) == 2 else grid_color
    ax.plot([x, x], [-2, 2], color=color, linewidth=lw, zorder=1)

# Horizontal Lines
for y in np.arange(-2, 2.01, step):
    lw = 1.5 if abs(y) == 2 else 0.8
    color = border_color if abs(y) == 2 else grid_color
    ax.plot([-2, 2], [y, y], color=color, linewidth=lw, zorder=1)

# Optional: A very faint background fill to visually solidify the "plane"
# ax.add_patch(plt.Rectangle((-2, -2), 4, 4, facecolor="#F9F9F9", zorder=0))

filename = "Background_Grid_Plane.svg"
plt.savefig(filename, transparent=True, bbox_inches="tight", pad_inches=0)
plt.close()

print(f"Saved {filename}")
