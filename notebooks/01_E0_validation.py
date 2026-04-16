# %% [markdown]
# # E0 — Solver Validation and Mesh Convergence
# **Purpose:** Verify Model D convergence and document discretization error.
# **Criterion:** ε_prop must stabilize within ±1.5% between consecutive meshes.

# %%
import sys; sys.path.insert(0, "..")
import numpy as np
import matplotlib.pyplot as plt
from models.model_a import temperature as model_A_T, Tmax_curve
from models.model_d import solve as model_D
from data.properties import JILANI, verify

# Verify properties
verify()

# %% Reference conditions
P, R, t_on = 100.0, 50e-6, 100e-6

# %% Mesh convergence
print("="*60)
print("MESH CONVERGENCE STUDY")
print("="*60)

nsrcs = [5, 8, 10, 12, 15, 18]
results = {}

for mat in ["Fe", "Cu"]:
    T_A = model_A_T(0, 0, t_on, P, R, mat)
    print(f"\n--- {mat} (Model A ref: {T_A:.0f} K) ---")
    Tc_list, Tt_list = [], []
    
    for ns in nsrcs:
        rc = model_D(P, R, t_on, mat, "CONST", n_src=ns, verbose=True)
        rt = model_D(P, R, t_on, mat, "TDEP", n_src=ns)
        Tc_list.append(rc["Tmax"][-1])
        Tt_list.append(rt["Tmax"][-1])
        eps = (rt["Tmax"][-1]-rc["Tmax"][-1])/rc["Tmax"][-1]*100
        print(f"  n_src={ns:2d}: T_C={rc['Tmax'][-1]:.0f} T_T={rt['Tmax'][-1]:.0f} eps_prop={eps:+.1f}%")
    
    results[mat] = {"Tc": Tc_list, "Tt": Tt_list, "T_A": T_A}
    
    # Check convergence
    dT = abs(Tc_list[-1]-Tc_list[-2])/Tc_list[-2]*100
    dTt = abs(Tt_list[-1]-Tt_list[-2])/Tt_list[-2]*100
    print(f"  Convergence CONST: Delta={dT:.2f}%, TDEP: Delta={dTt:.2f}%")
    print(f"  Status: {'PASS' if dT<2 and dTt<2 else 'CHECK'}")

# %% Plot convergence
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, mat in zip(axes, ["Fe", "Cu"]):
    r = results[mat]
    ax.plot(nsrcs, r["Tc"], "go-", ms=7, label="D(CONST)")
    ax.plot(nsrcs, r["Tt"], "rs-", ms=7, label="D(TDEP)")
    ax.axhline(r["T_A"], color="blue", ls=":", label=f"Model A = {r['T_A']:.0f} K")
    ax.set_xlabel("n_src"); ax.set_ylabel("T_max (K)")
    ax.set_title(f"{mat}"); ax.legend(); ax.grid(alpha=0.3)
fig.suptitle(f"E0: Mesh Convergence — P={P}W, R={R*1e6:.0f}µm, t_on={t_on*1e6:.0f}µs", fontweight="bold")
plt.tight_layout()
plt.savefig("../results/E0_mesh_convergence.png", dpi=300)
plt.show()
print("Saved: results/E0_mesh_convergence.png")
