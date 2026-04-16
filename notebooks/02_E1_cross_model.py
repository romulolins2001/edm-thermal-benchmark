# %% [markdown]
# # E1 — Cross-Model Benchmark
# **Purpose:** Compare Model A, Model C, and Model D(CONST) under identical conditions.

# %%
import sys; sys.path.insert(0, "..")
import numpy as np
import matplotlib.pyplot as plt
from models.model_a import Tmax_curve, temperature as model_A_T
from models.model_c import volume_range
from models.model_d import solve as model_D
from data.properties import JILANI

# %%
P, R, t_on = 100.0, 50e-6, 100e-6
N_SRC = 10

fig, axes = plt.subplots(2, 2, figsize=(14, 11))

for col, mat in enumerate(["Fe", "Cu"]):
    # T_max(t)
    t_arr = np.linspace(5e-6, t_on, 20)
    Tmax_A = Tmax_curve(t_arr, P, R, mat)
    res_c = model_D(P, R, t_on, mat, "CONST", n_src=N_SRC, verbose=True)
    res_t = model_D(P, R, t_on, mat, "TDEP", n_src=N_SRC)
    
    ax = axes[0, col]
    ax.plot(t_arr*1e6, Tmax_A, "b-o", ms=3, label="Model A (Jilani)")
    ax.plot(res_c["time"]*1e6, res_c["Tmax"], "g-", lw=2, label="Model D (CONST)")
    ax.plot(res_t["time"]*1e6, res_t["Tmax"], "r--", lw=2, label="Model D (TDEP)")
    ax.axhline(JILANI[mat]["T_m"], color="orange", ls=":", label=f"T_m={JILANI[mat]['T_m']}K")
    ax.set_xlabel("Time (µs)"); ax.set_ylabel("T_max (K)")
    ax.set_title(f"{mat}"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    
    # Crater contour
    ax2 = axes[1, col]
    Rg, Zg = np.meshgrid(res_t["r"]*1e6, res_t["z"]*1e6)
    lv = np.linspace(300, min(float(res_t["T"].max()), 15000), 20)
    im = ax2.contourf(Rg, Zg, res_t["T"], levels=lv, cmap="hot")
    ax2.contour(Rg, Zg, res_c["T"], levels=[JILANI[mat]["T_m"]], colors="cyan", linewidths=2)
    ax2.contour(Rg, Zg, res_t["T"], levels=[JILANI[mat]["T_m"]], colors="lime", linewidths=2, linestyles="--")
    plt.colorbar(im, ax=ax2, label="T (K)")
    ax2.set_xlabel("r (µm)"); ax2.set_ylabel("z depth (µm)")
    rl = min(200, float(res_t["r"].max()*1e6))
    ax2.set_xlim([0, rl]); ax2.set_ylim([rl, 0])
    ax2.set_title(f"{mat} crater (cyan=CONST, green=TDEP)")

fig.suptitle(f"E1: Cross-Model — P={P}W, R={R*1e6:.0f}µm, t_on={t_on*1e6:.0f}µs", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("../results/E1_cross_model.png", dpi=300)
plt.show()
