"""
Model C — Gulbinowicz, Goroch & Skoczylas (2020), Eqs. 3.7.6-3.7.8
Algebraic energy balance for EDM crater volume estimation.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from data.properties import GULBINOWICZ

def crater_volume(E_ef, mat="C45", alpha=0.0, Q_loss=0.0):
    """Eq. 3.7.6. alpha=0: melting only, alpha=1: vaporization only. Returns m3."""
    m = GULBINOWICZ[mat]
    num = E_ef - Q_loss
    den = m["rho"]*(alpha*m["r_v"]+m["L_m"]+alpha*m["C"]*(m["T_b"]-300)+(1-alpha)*m["C"]*(m["T_m"]-300))
    return max(num/den, 0) if den > 0 else 0

def volume_range(E_ef, mat="C45", Q_loss=0.0):
    """Returns (V_max [melting only], V_min [vaporization only])."""
    return crater_volume(E_ef,mat,0,Q_loss), crater_volume(E_ef,mat,1,Q_loss)
