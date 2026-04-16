# %% [markdown]
# # E2 — Experimental Validation
# **Purpose:** Compare Model C predictions against Gulbinowicz (2020) crater volumes.

# %%
import sys; sys.path.insert(0, "..")
import numpy as np
import matplotlib.pyplot as plt
from models.model_c import volume_range
from data.properties import V_EXP, GULB_PULSES

# %%
f_eff_list = [0.004, 0.01, 0.02]

print(f"{'Smp':>3} {'Mat':>4} {'I':>2} {'E':>6} | {'V_exp':>9} | {'f%':>4} {'Vmax':>9} {'Vmin':>9} {'ok':>2}")
print("-"*68)
for sid, sd in V_EXP.items():
    for f in f_eff_list:
        Eef = f * sd["E"]
        Vmax, Vmin = volume_range(Eef, sd["mat"])
        ok = Vmin <= sd["V"] <= Vmax
        print(f"{sid:>3} {sd['mat']:>4} {sd['I']:>2} {sd['E']:>6.3f} | {sd['V']:>9.1e} | "
              f"{f*100:>3.1f} {Vmax:>9.1e} {Vmin:>9.1e} {'Y' if ok else 'N':>2}")

# %% Bar chart
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, mk, title in zip(axes, ["C45","WSC"], ["Steel C45","WSC Tungsten"]):
    samps = [s for s in V_EXP.values() if s["mat"]==mk]
    x = np.arange(len(samps))
    v_exp = [s["V"] for s in samps]
    f_mid = 0.01
    vm = [volume_range(f_mid*s["E"], mk)[0] for s in samps]
    vn = [volume_range(f_mid*s["E"], mk)[1] for s in samps]
    ax.bar(x-0.2, v_exp, 0.35, label="V_exp", color="gold", edgecolor="black")
    ax.bar(x+0.2, vm, 0.35, label=f"Vmax (f={f_mid*100:.0f}%)", color="indianred", alpha=0.7)
    ax.bar(x+0.2, vn, 0.35, label="Vmin", color="steelblue", alpha=0.7)
    ax.set_xticks(x); ax.set_xticklabels([f"I={s['I']}A" for s in samps])
    ax.set_ylabel("Volume [m³]"); ax.set_title(title); ax.legend(fontsize=8)
    ax.ticklabel_format(axis="y", style="sci", scilimits=(-15,-13))
fig.suptitle("E2: Experimental Validation — Model C vs Gulbinowicz (2020)", fontweight="bold")
plt.tight_layout()
plt.savefig("../results/E2_validation.png", dpi=300)
plt.show()
