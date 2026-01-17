# ... (Keep all imports and model setup from previous script) ...

# Ensure we have the "Mixture Mean" data available for the background
# We assume Z_mu_mix (Low Res) is calculated from the previous steps

# ... [Assuming you have your models and High Res Grid (Xc, Yc) ready] ...

# Ensure we have the High Res Mixture Mean for the background
# This assumes Xc, Yc are the 120x120 grids
Z_mu_mix_high = mu_mix_c.reshape(n_calc, n_calc).numpy()

def save_candidate_aggregation_high_res(filename, X, Y, bg_Z, candidates, medoid):
    # Use standard 2D aspect ratio (square-ish)
    fig, ax = plt.subplots(figsize=(5, 5))
    
    # Fill the figure
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.axis('off')
    
    # 1. BACKGROUND: High Res Contours
    # We use more levels (20) now because we have the resolution to support it
    # cmap='coolwarm' matches your GP plots, alpha=0.15 makes it subtle
    ax.contourf(X.numpy(), Y.numpy(), bg_Z, levels=20, cmap='coolwarm', alpha=0.15)
    
    # Optional: Very faint lines for definition
    ax.contour(X.numpy(), Y.numpy(), bg_Z, levels=20, colors='k', linewidths=0.2, alpha=0.1)

    # 2. NETWORK: Connect Candidates to Medoid
    for pt in candidates:
        ax.plot([pt[0], medoid[0]], [pt[1], medoid[1]], 
                 color='black', linestyle='-', linewidth=0.8, alpha=0.2)

    # 3. CANDIDATES: White dots with dark grey edge
    ax.scatter(candidates[:, 0], candidates[:, 1], 
               c='white', edgecolors='#444444', linewidth=1.0, s=50, zorder=2)

    # 4. MEDOID: Gold Star (Matches your UCB style)
    ax.scatter(medoid[0], medoid[1], 
               c='gold', edgecolors='black', linewidth=1.5, s=300, marker='*', zorder=10)

    # Tight Crop
    ax.set_xlim(X.min(), X.max())
    ax.set_ylim(Y.min(), Y.max())
    
    plt.savefig(filename, transparent=True, bbox_inches='tight', pad_inches=0, dpi=300)
    plt.close()
    
    # CRITICAL: Run the slimmer to round coordinates. 
    # Without this, 120x120 contours will generate ~5MB SVGs that lag Inkscape.
    slim_svg(filename)

# --- EXECUTION ---
# Note: We pass Xc, Yc (High Res) and Z_mu_mix_high
print("Generating High-Res Candidate Panel...")
save_candidate_aggregation_high_res(
    "07_Candidate_Selection_HighRes.svg", 
    Xc, Yc, Z_mu_mix_high, 
    all_candidates, medoid_point
)
print("Done.")

# --- EXECUTION ---
# Make sure to pass the Mixture Mean (Z_mu_mix) as the background
print("Generating Panel 3...")
save_candidate_aggregation("07_Candidate_Selection_Rich.svg", Xp, Yp, Z_mu_mix, all_candidates, medoid_point)
print("Done.")