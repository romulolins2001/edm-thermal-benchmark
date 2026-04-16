# %% [markdown]
# # E4 — Property Decomposition
# **Purpose:** Determine which property (k, c, or ρ) dominates the error.

# %%
import sys; sys.path.insert(0, "..")
import numpy as np
import matplotlib.pyplot as plt
from models.model_d import solve as model_D

# %%
P, R = 100.0, 50e-6
N_SRC = 10
t_ons = np.array([10, 50, 100, 200]) * 1e-6
modes = ["CONST", "TDEP_k", "TDEP_c", "TDEP_rho", "TDEP"]
labels = ["All const", "k(T) only", "c(T) only", "ρ(T) only", "All T-dep"]
colors = ["#888888", "#4477AA", "#CC6677", "#44AA77", "#AA3377"]

# %% Run decomposition
T_ref = []
all_eps = {m: [] for m in modes}

for t in t_ons:
    for mode in modes:
        res = model_D(P, R, t, "Fe", mode, n_src=N_SRC)
        all_eps[mode].append(res["Tmax"][-1])

T_ref = all_eps["TDEP"]  # reference

print(f"{'t_on':>6}", "".join(f" | {l:>10}" for l in labels))
print("-"*75)
for ti, t in enumerate(t_ons):
    row = f"{t*1e6:5.0f}µs"
    for mode in modes:
        T = all_eps[mode][ti]
        eps = (T - T_ref[ti])/T_ref[ti]*100
        row += f" | {eps:>+9.1f}%"
    print(row)

# %% Plot
fig, ax = plt.subplots(figsize=(12, 6))
x = np.arange(len(t_ons))
w = 0.16
for mi, (mode, label, color) in enumerate(zip(modes, labels, colors)):
    vals = [(all_eps[mode][ti]-T_ref[ti])/T_ref[ti]*100 for ti in range(len(t_ons))]
    ax.bar(x+mi*w, vals, w, label=label, color=color, alpha=0.85, edgecolor="white")
ax.set_xticks(x+2*w); ax.set_xticklabels([f"{t*1e6:.0f}" for t in t_ons])
ax.set_xlabel("t_on (µs)"); ax.set_ylabel("ε vs all-TDEP (%)")
ax.set_title("E4: Property Decomposition — Steel, P=100W, R=50µm")
ax.legend(); ax.grid(alpha=0.3, axis="y"); ax.axhline(0, color="black", lw=0.5)
plt.tight_layout()
plt.savefig("../results/E4_decomposition.png", dpi=300)
plt.show()
