# EDM Thermal Model Benchmark

**Quantifying the error of constant thermophysical properties in classical thermal models for die-sinking EDM**

This repository contains the complete reproducible code for the paper submitted to *The International Journal of Advanced Manufacturing Technology* (IJAMT, Springer).

**Authors:** Valdemir Martins Lira, Romulo Gonçalves Lins
**Affiliation:** Federal University of ABC (UFABC), Santo André, SP, Brazil
**Corresponding author:** romulo.lins@ufabc.com.br

---

## What this code does

It implements three thermal models for a single die-sinking EDM discharge and runs a controlled benchmark to isolate the effect of using constant versus temperature-dependent thermophysical properties:

| Model | Description | Source |
|---|---|---|
| **A** | Semi-analytical integral solution, uniform disc source, modified specific heat for latent heat | Jilani & Pandey (1982) |
| **C** | Algebraic energy balance with vaporization/melting partition | Gulbinowicz et al. (2020) |
| **D** | 2D axisymmetric finite-difference solver, explicit forward Euler, enthalpy method for phase change. **Original contribution.** | This work |

The central metric is `eps_prop = (X_TDEP - X_CONST) / X_CONST × 100%`, where `X` is `T_max` or `V_melt`. Because both runs use the same solver, grid, and time step, the discretization error cancels and `eps_prop` measures only the effect of the property model.

---

## Quick start

```bash
git clone https://github.com/<your-user>/edm-benchmark.git
cd edm-benchmark
pip install -r requirements.txt
cd notebooks
jupyter notebook
```

Or open any `.py` file in VS Code (cells marked with `# %%`).

---

## Run order

The notebooks are numbered. Each one is self-contained but assumes the previous validation passed.

| # | Notebook | What it produces | Key result |
|---|---|---|---|
| 1 | `01_E0_validation.py` | Mesh convergence study | ε_prop stable within ±1.3% |
| 2 | `02_E1_cross_model.py` | Model A vs D comparison | ε_prop = +17.7% (Fe), +17.6% (Cu) at reference condition |
| 3 | `03_E2_validation.py` | Validation against Gulbinowicz et al. (2020) | 8 of 12 samples bracketed by Model C |
| 4 | `04_E3_const_vs_tdep.py` | Error maps over (R, t_on) grid | Material- and regime-dependent errors |
| 5 | `05_E4_decomposition.py` | Property decomposition (k vs c vs ρ) | k(T) and c(T) act in opposing directions |
| 6 | `06_E5_safe_zone.py` | Practical error map for model selection | Safe zone: R > 75 µm |
| 7 | `07_E6_lira_validation.py` | Validation against Lira et al. (2025) experimental data | Model D + η_eject = 0.15 brackets V_exp |

---

## Repository layout

```
edm-benchmark/
├── README.md                   (this file)
├── LICENSE                     (MIT)
├── requirements.txt            (numpy, scipy, matplotlib)
├── data/
│   └── properties.py           (material properties + experimental data)
├── models/
│   ├── model_a.py              (Jilani 1982 analytical)
│   ├── model_c.py              (Gulbinowicz 2020 energy balance)
│   └── model_d.py              (FD solver — original contribution)
├── notebooks/                  (numbered .ipynb and .py files)
└── results/                    (generated figures)
```

---

## Data provenance

All material property data come from primary metrological sources with full traceability. See `data/properties.py` for complete documentation.

| Property | Source | Notes |
|---|---|---|
| k(T) for Fe, Cu | Touloukian et al. 1970, TPRC Vol. 1 | Polynomial fits, R² > 0.998 |
| c(T) for Fe, Cu | Valencia & Quested 2008, ASM Handbook Vol. 15 | Includes phase transitions |
| ρ(T) for Fe, Cu | Linear, calibrated to NIST/ASM Table 6 ρ(T_m) | |
| Constants for Jilani Model A | Jilani & Pandey 1982, Table 1 | |
| Constants for Gulbinowicz Model C | Gulbinowicz et al. 2020, Table 3 | C45 steel, WSC tungsten |
| AISI D3 properties | Bohler K100 datasheet, ASM Handbook Vol. 1 | For Lira 2025 validation |
| Lira 2025 experimental data | Lira, Antunes & Arantes (2025), IJAMT 136:4545–4568 | DOI 10.1007/s00170-025-15100-1 |

---

## Verification

Run a quick sanity check on the property data:

```python
from data.properties import verify
verify()
```

Expected output: all 9 checks pass with errors below tolerance.

---

## Reproducing the paper figures

Each notebook saves its figure to `results/`. The mapping to paper figures is:

| Paper figure | Notebook | File |
|---|---|---|
| Fig. 2 | 01 | `E0_mesh_convergence.png` |
| Fig. 3 | (sweep) | `C1_vs_VanDijck.png` |
| Fig. 4 | 02 | `E1_cross_model.png` |
| Fig. 5 | (sweep) | `C2_Tmax_vs_R.png` |
| Fig. 6 | 03 | `E2_validation.png` |
| Figs. 7–8 | 04 | `E3_error_map_Fe.png`, `E3_error_map_Cu.png` |
| Fig. 9 | 04 | `E3b_error_vs_ton.png` |
| Fig. 10 | 05 | `E4_decomposition.png` |
| Fig. 11 | 06 | `E5_safe_zone.png` |
| Fig. 12 | 07 | `E6_lira_validation.png` |

---

## Citing this work

If you use this code, please cite:

```bibtex
@article{LiraLins2026,
  author  = {Lira, Valdemir Martins and Lins, Romulo Gon{\c{c}}alves},
  title   = {Quantifying the error of constant thermophysical properties
             in classical thermal models for die-sinking {EDM}},
  journal = {The International Journal of Advanced Manufacturing Technology},
  year    = {2026},
  note    = {Submitted}
}
```

And for the experimental data used in the Lira 2025 validation:

```bibtex
@article{Lira2025,
  author  = {Lira, Valdemir Martins and Antunes, Renato Altobelli
             and Arantes, Jeverson Teodoro},
  title   = {Mathematical model of the heat generated and the mass eroded
             in the {EDM} process},
  journal = {The International Journal of Advanced Manufacturing Technology},
  volume  = {136},
  pages   = {4545--4568},
  year    = {2025},
  doi     = {10.1007/s00170-025-15100-1}
}
```

---

## License

MIT License — see `LICENSE` file. The code is provided as-is for academic and industrial use, with the request that the publication be cited.

---

## Contact

Romulo Gonçalves Lins — romulo.lins@ufabc.com.br
Valdemir Martins Lira — valdemir.lira@ufabc.edu.br
Federal University of ABC (UFABC), Santo André, SP, Brazil
