# %% [markdown]
# # E5 — Practical Error Map / Safe Zone
# **Purpose:** Identify where analytical models (constant properties) are acceptable.

# %%
import sys; sys.path.insert(0, "..")
import numpy as np
import matplotlib.pyplot as plt
from models.model_d import solve as model_D

# %% Fine sweep for Fe
P = 100.0
N_SRC = 10
t_ons = np.array([10, 20, 30, 50, 75, 100, 150, 200]) * 1e-6
R_vals = np.array([10, 25, 50, 75, 100, 150, 200, 300]) * 1e-6

epsT = np.zeros((len(t_ons), len(R_vals)))

print("Computing fine error map for Fe...")
for i, t in enumerate(t_ons):
    for j, R in enumerate(R_vals):
        rc = model_D(P, R, t, "Fe", "CONST", n_src=N_SRC)
        rt = model_D(P, R, t, "Fe", "TDEP", n_src=N_SRC)
        Tc, Tt = rc["Tmax"][-1], rt["Tmax"][-1]
        epsT[i,j] = (Tt-Tc)/Tc*100 if Tc > 300 else 0
    print(f"  t={t*1e6:.0f}µs done")

# %% Plot with 10% contour
fig, ax = plt.subplots(figsize=(10, 7))
Rg, Tg = np.meshgrid(R_vals*1e6, t_ons*1e6)
vmax = max(abs(epsT.min()), abs(epsT.max()))
im = ax.contourf(Rg, Tg, epsT, levels=20, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
# 10% contour
ax.contour(Rg, Tg, np.abs(epsT), levels=[10], colors="black", linewidths=2.5, linestyles="-")
ax.contour(Rg, Tg, np.abs(epsT), levels=[5], colors="gray", linewidths=1.5, linestyles="--")
plt.colorbar(im, ax=ax, label="ε_prop(T_max) [%]")
ax.set_xlabel("Source Radius R (µm)", fontsize=13)
ax.set_ylabel("Pulse Duration t_on (µs)", fontsize=13)
ax.set_title("E5: Error Map with Safe Zone — Steel, P=100W\n"
             "Black line: |ε|=10% boundary. Inside = analytical OK.", fontsize=13, fontweight="bold")
ax.text(200, 30, "ANALYTICAL\nSAFE ZONE", fontsize=14, ha="center", va="center",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))
plt.tight_layout()
plt.savefig("../results/E5_safe_zone.png", dpi=300)
plt.show()
print("Saved: results/E5_safe_zone.png")
