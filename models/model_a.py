"""
Model A — Jilani & Pandey (1982), Eq. 3.4.3
Semi-analytical solution for EDM crater thermal analysis.
DOI: 10.1016/0141-6359(82)90011-3
"""
import numpy as np
from scipy import integrate
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from data.properties import JILANI

def temperature(r, z, t, P, R, mat="Fe"):
    """T(r,z,t) from Jilani Eq 3.4.3. Returns K (includes T0=300K)."""
    m = JILANI[mat]
    Q = P/(np.pi*R**2); K = m["k"]; a = m["a_prime"]
    if t <= 0: return 300.0
    coeff = Q*R**2*np.sqrt(a)/(K*np.sqrt(np.pi))
    def integ(u):
        tp = u**2
        if tp < 1e-30: return 0.0
        return 2.0*np.exp(-r**2/(4*a*tp+R**2)-z**2/(4*a*tp))/(4*a*tp+R**2)
    val, _ = integrate.quad(integ, 0, np.sqrt(t), limit=500, epsabs=1e-14, epsrel=1e-12)
    return coeff*val + 300.0

def Tmax_curve(t_arr, P, R, mat="Fe"):
    """T_max(t) at r=0, z=0."""
    return np.array([temperature(0,0,t,P,R,mat) for t in t_arr])

def T_field(r_arr, z_arr, t, P, R, mat="Fe"):
    """2D temperature field at time t."""
    T = np.zeros((len(z_arr), len(r_arr)))
    for i,z in enumerate(z_arr):
        for j,r in enumerate(r_arr):
            T[i,j] = temperature(r,z,t,P,R,mat)
    return T
