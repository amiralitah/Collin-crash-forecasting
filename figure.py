import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ======================================================
# Load Values from Your Model (Replace with your values)
# ======================================================

rmse_jan = 0.062
rmse_feb = 0.054
rmse_mar = 0.075
rmse_overall = 0.064

# Replace with your actual 30×30 prediction grids
# These are placeholders — use your variables:
# pred_jan_grid, pred_feb_grid, pred_mar_grid
# actual_jan_grid, actual_feb_grid, actual_mar_grid

# Example placeholders so code runs:
pred_jan_grid = np.random.rand(30, 30)
pred_feb_grid = np.random.rand(30, 30)
pred_mar_grid = np.random.rand(30, 30)

actual_jan_grid = np.random.rand(30, 30)
actual_feb_grid = np.random.rand(30, 30)
actual_mar_grid = np.random.rand(30, 30)

# ======================================================
# FIGURE 1 — RMSE BAR CHART
# ======================================================

plt.figure(figsize=(8,5))
months = ['Jan', 'Feb', 'Mar']
rmse_values = [rmse_jan, rmse_feb, rmse_mar]

sns.barplot(x=months, y=rmse_values, palette="viridis")
plt.title("RMSE per Month (Jan–Mar 2025)", fontsize=16)
plt.ylabel("RMSE", fontsize=14)
plt.xlabel("Month", fontsize=14)
plt.ylim(0, max(rmse_values) + 0.02)
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig("Figure1_RMSE.png", dpi=300)
plt.show()

print("Saved: Figure1_RMSE.png")

# ======================================================
# FIGURE 2 — PREDICTED HEATMAPS
# ======================================================

def plot_heatmap(grid, title, fname):
    plt.figure(figsize=(6,5))
    sns.heatmap(grid, cmap="hot", cbar=True)
    plt.title(title, fontsize=16)
    plt.tight_layout()
    plt.savefig(fname, dpi=300)
    plt.show()

plot_heatmap(pred_jan_grid, "Predicted Heatmap – Jan 2025", "Figure2_Jan_PredHeat.png")
plot_heatmap(pred_feb_grid, "Predicted Heatmap – Feb 2025", "Figure2_Feb_PredHeat.png")
plot_heatmap(pred_mar_grid, "Predicted Heatmap – Mar 2025", "Figure2_Mar_PredHeat.png")

print("Saved: Figure2_[Month]_PredHeat.png")

# ======================================================
# FIGURE 3 — ACTUAL vs PREDICTED HOTSPOTS
# ======================================================

def top_hotspots(grid, percentile=90):
    thr = np.percentile(grid[grid > 0], percentile)
    coords = np.argwhere(grid >= thr)
    return coords  # list of [gx, gy]

p_jan = top_hotspots(pred_jan_grid)
a_jan = top_hotspots(actual_jan_grid)

plt.figure(figsize=(6,5))
plt.scatter(p_jan[:,1], p_jan[:,0], s=80, c='red', label="Predicted Hotspots")
plt.scatter(a_jan[:,1], a_jan[:,0], s=80, c='blue', marker="x", label="Actual Hotspots")
plt.gca().invert_yaxis()
plt.title("Actual vs Predicted Hotspots – Jan 2025", fontsize=16)
plt.xlabel("Grid Cell Y")
plt.ylabel("Grid Cell X")
plt.legend()
plt.tight_layout()
plt.savefig("Figure3_Jan_Pred_vs_Actual.png", dpi=300)
plt.show()

print("Saved: Figure3_Jan_Pred_vs_Actual.png")
