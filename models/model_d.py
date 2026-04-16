"""
Model D — Finite Difference Solver (2D Axisymmetric, Explicit)
==============================================================
ORIGINAL CONTRIBUTION.
Scheme: Explicit forward Euler, vectorized NumPy.
CFL: Uses ALPHA_MAX (at 300K) for T-dependent stability.
Grid: n_src cells within source radius R, domain = n_src × N_fac × dr.

Modes:
  CONST:    constant properties from Jilani Table 1
  TDEP:     all properties T-dependent
  TDEP_k:   only k(T) variable, c and rho constant
  TDEP_c:   only c(T) variable
  TDEP_rho: only rho(T) variable
"""
import numpy as np
import time as timer
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from data.properties import JILANI, TDEP, ALPHA_MAX

def solve(P, R, t_on, mat="Fe", mode="TDEP", n_src=10, N_fac=6, verbose=False):
    """
    Run 2D axisymmetric FD thermal simulation.
    
    Parameters:
        P: power [W]
        R: heat source radius [m]
        t_on: pulse duration [s] (recommended ≤ 200 µs)
        mat: "Fe" or "Cu"
        mode: "CONST", "TDEP", "TDEP_k", "TDEP_c", "TDEP_rho"
        n_src: cells within source radius (controls accuracy)
        N_fac: domain extends to n_src × N_fac × dr
        verbose: print solver info
    
    Returns:
        dict with keys:
            T: final temperature field [K], shape (Nz, Nr)
            r: radial positions [m]
            z: axial positions [m]
            time: time history [s]
            Tmax: T_max history [K]
            Vmelt: melt volume history [m³]
            meta: solver metadata dict
    """
    m = JILANI[mat]
    td = TDEP[mat]
    Nr = n_src * N_fac; Nz = Nr
    dr = R / n_src; dz = dr
    R_dom = Nr * dr
    T_m, L_m = m["T_m"], m["L_m"]
    Q = P / (np.pi * R**2)
    
    # CFL stability
    a_cfl = m["a"] if mode == "CONST" else ALPHA_MAX[mat]
    dt_max = 0.35 / (a_cfl * (1/dr**2 + 1/dz**2))
    Nt = int(np.ceil(t_on / dt_max)) + 1
    dt = t_on / Nt
    CFL = a_cfl * dt * (1/dr**2 + 1/dz**2)
    
    if verbose:
        print(f"  [{mat}/{mode}] Grid {Nr}x{Nz}, n_src={n_src}, "
              f"dr={dr*1e6:.1f}µm, Nt={Nt}, CFL={CFL:.3f}")
    
    r = np.linspace(dr/2, R_dom-dr/2, Nr)
    z = np.linspace(dz/2, Nz*dz-dz/2, Nz)
    T = np.full((Nz, Nr), 300.0)
    mask = r <= R
    
    hist_t, hist_Tmax, hist_V = [], [], []
    save_every = max(1, Nt // 80)
    t0 = timer.time()
    
    for n in range(Nt):
        # Get properties
        if mode == "CONST":
            kk, cc, rr = m["k"], np.full_like(T, m["c"]), m["rho"]
            ks = m["k"]
        else:
            kk = td["k"](T) if mode in ("TDEP","TDEP_k") else np.full_like(T, m["k"])
            cc = td["cp"](T) if mode in ("TDEP","TDEP_c") else np.full_like(T, m["c"])
            rr = td["rho"](T) if mode in ("TDEP","TDEP_rho") else np.full_like(T, m["rho"])
            ks = kk[0, :]
        
        # Enthalpy method for latent heat
        if isinstance(cc, np.ndarray):
            cc = np.where(np.abs(T-T_m) < 10, cc + L_m/20.0, cc)
        else:
            c_arr = np.full_like(T, cc)
            c_arr[np.abs(T-T_m) < 10] += L_m/20.0
            cc = c_arr
        
        if isinstance(kk, np.ndarray):
            al = kk / (rr * cc) if isinstance(rr, np.ndarray) else kk / (rr * cc)
        else:
            al = kk / (rr * cc)
        
        # Radial diffusion
        d2r = np.zeros_like(T)
        d2r[:, 1:-1] = (T[:,2:]-2*T[:,1:-1]+T[:,:-2])/dr**2 + (T[:,2:]-T[:,:-2])/(2*r[1:-1]*dr)
        d2r[:, 0] = 2*(T[:,1]-T[:,0])/dr**2
        
        # Axial diffusion + surface BC
        d2z = np.zeros_like(T)
        d2z[1:-1, :] = (T[2:,:]-2*T[1:-1,:]+T[:-2,:])/dz**2
        Tg = T[0,:].copy()
        if isinstance(ks, np.ndarray):
            Tg[mask] = T[0,mask] + Q*dz/ks[mask]
        else:
            Tg[mask] = T[0,mask] + Q*dz/ks
        d2z[0, :] = (T[1,:]-2*T[0,:]+Tg)/dz**2
        
        T = T + dt * al * (d2r + d2z)
        T[:, -1] = 300.0
        T[-1, :] = 300.0
        T = np.maximum(T, 300.0)
        
        if n % save_every == 0 or n == Nt-1:
            hist_t.append((n+1)*dt)
            hist_Tmax.append(float(T[0,0]))
            V = float(np.sum((T > T_m) * 2*np.pi*r * dr * dz))
            hist_V.append(V)
    
    wall = timer.time() - t0
    
    return {
        "T": T, "r": r, "z": z,
        "time": np.array(hist_t),
        "Tmax": np.array(hist_Tmax),
        "Vmelt": np.array(hist_V),
        "meta": {"Nr":Nr,"Nz":Nz,"Nt":Nt,"dt":dt,"CFL":CFL,
                 "mode":mode,"mat":mat,"P":P,"R":R,"t_on":t_on,
                 "n_src":n_src,"wall_s":wall}
    }
