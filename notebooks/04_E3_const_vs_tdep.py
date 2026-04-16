# %% [markdown]
# # E3 — Constant vs T-Dependent Properties
# **Purpose:** Quantify the error of constant-property assumption.
# **Central contribution of the paper.**
# **Metric:** ε_prop = (X_TDEP - X_CONST) / X_CONST × 100%

# %%
import sys; sys.path.insert(0, "..")
import numpy as np
import matplotlib.pyplot as plt
from models.model_d import solve as model_D

# %% Parameters
P = 100.0
N_SRC = 10
t_ons = np.array([10, 20, 50, 100, 150, 200]) * 1e-6
R_vals = np.array([10, 50, 100, 200]) * 1e-6

# %% Sweep
for mat in ["Fe", "Cu"]:
    print(f"\n{'='*60}\n{mat}\n{'='*60}")
    epsT = np.zeros((len(t_ons), len(R_vals)))
    epsV = np.zeros((len(t_ons), len(R_vals)))
    
    for i, t in enumerate(t_ons):
        for j, R in enumerate(R_vals):
            rc = model_D(P, R, t, mat, "CONST", n_src=N_SRC)
            rt = model_D(P, R, t, mat, "TDEP", n_src=N_SRC)
            Tc, Tt = rc["Tmax"][-1], rt["Tmax"][-1]
            Vc, Vt = rc["Vmelt"][-1], rt["Vmelt"][-1]
            epsT[i,j] = (Tt-Tc)/Tc*100 if Tc > 300 else 0
            epsV[i,j] = (Vt-Vc)/Vc*100 if Vc > 0 else (0 if Vt==0 else 999)
            print(f"  t={t*1e6:5.0f}µs R={R*1e6:4.0f}µm: eT={epsT[i,j]:+7.1f}% eV={epsV[i,j]:+7.1f}%")
    
    # Heatmap
    fig, (ax1,ax2) = plt.subplots(1,2,figsize=(14,5))
    Rl = [f"{r*1e6:.0f}" for r in R_vals]
    Tl = [f"{t*1e6:.0f}" for t in t_ons]
    
    vmax = max(abs(epsT.min()), abs(epsT.max()), 20)
    im1 = ax1.imshow(epsT, cmap="RdBu_r", aspect="auto", origin="lower", vmin=-vmax, vmax=vmax)
    ax1.set_xticks(range(len(R_vals))); ax1.set_xticklabels(Rl)
    ax1.set_yticks(range(len(t_ons))); ax1.set_yticklabels(Tl)
    ax1.set_xlabel("R (µm)"); ax1.set_ylabel("t_on (µs)")
    ax1.set_title(f"ε(T_max) % — {mat}")
    plt.colorbar(im1, ax=ax1)
    for ii in range(len(t_ons)):
        for jj in range(len(R_vals)):
            c = "white" if abs(epsT[ii,jj])>vmax*0.5 else "black"
            ax1.text(jj,ii,f"{epsT[ii,jj]:+.0f}",ha="center",va="center",fontsize=9,color=c)
    
    eVc = np.clip(epsV,-100,100)
    im2 = ax2.imshow(eVc, cmap="RdBu_r", aspect="auto", origin="lower", vmin=-50, vmax=50)
    ax2.set_xticks(range(len(R_vals))); ax2.set_xticklabels(Rl)
    ax2.set_yticks(range(len(t_ons))); ax2.set_yticklabels(Tl)
    ax2.set_xlabel("R (µm)"); ax2.set_ylabel("t_on (µs)")
    ax2.set_title(f"ε(V_melt) % — {mat}")
    plt.colorbar(im2, ax=ax2)
    for ii in range(len(t_ons)):
        for jj in range(len(R_vals)):
            v = epsV[ii,jj]; c = "white" if abs(v)>25 else "black"
            ax2.text(jj,ii,f"{v:+.0f}" if abs(v)<500 else "N/A",ha="center",va="center",fontsize=9,color=c)
    
    fig.suptitle(f"E3: Error Map — {mat}, P={P}W", fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"../results/E3_error_map_{mat}.png", dpi=300)
    plt.show()

# %% Curve: eps vs t_on at R=50µm
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, mat in zip(axes, ["Fe", "Cu"]):
    eT_arr, eV_arr = [], []
    for t in t_ons:
        rc = model_D(P, 50e-6, t, mat, "CONST", n_src=N_SRC)
        rt = model_D(P, 50e-6, t, mat, "TDEP", n_src=N_SRC)
        eT_arr.append((rt["Tmax"][-1]-rc["Tmax"][-1])/rc["Tmax"][-1]*100)
        eV_arr.append((rt["Vmelt"][-1]-rc["Vmelt"][-1])/rc["Vmelt"][-1]*100 if rc["Vmelt"][-1]>0 else 0)
    ax.plot(t_ons*1e6, eT_arr, "ro-", lw=2, ms=6, label="ε(T_max)")
    ax.plot(t_ons*1e6, eV_arr, "bs-", lw=2, ms=6, label="ε(V_melt)")
    ax.axhline(0, color="gray", lw=0.5)
    ax.axhline(10, color="red", ls="--", alpha=0.4, label="±10%")
    ax.axhline(-10, color="red", ls="--", alpha=0.4)
    ax.set_xlabel("t_on (µs)"); ax.set_ylabel("ε_prop (%)")
    ax.set_title(f"{mat} — R=50µm"); ax.legend(); ax.grid(alpha=0.3)
fig.suptitle("E3b: Error vs Pulse Duration", fontweight="bold")
plt.tight_layout()
plt.savefig("../results/E3b_error_vs_ton.png", dpi=300)
plt.show()
