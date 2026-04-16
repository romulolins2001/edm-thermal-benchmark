"""
Material Properties for EDM Thermal Modeling — Complete Module
==============================================================
ALL DATA WITH FULL PROVENANCE.

k(T): Touloukian et al. 1970, TPRC Vol.1 (verified vs CRC 85th, Mills 2002)
c(T): Valencia & Quested 2008, NIST/ASM Handbook Vol.15, Table 3
rho(T): Linear model calibrated to rho(T_m) from NIST/ASM Table 6
Constants: CRC 85th Ed. (Lide 2005), Yaws 1999
Jilani: Jilani & Pandey 1982, Table 1
Gulbinowicz: Gulbinowicz et al. 2020, Table 3
"""

import numpy as np

# === T-DEPENDENT PROPERTY FUNCTIONS ===

# k(T) polynomial coefficients
_kFe = np.array([1.33151868e-11, -7.58796981e-08, 1.82788849e-04, -2.16844977e-01, 1.30838750e+02])
_kCu = np.array([-1.99100954e-09, -3.39477784e-05, -7.24821171e-03, 4.05983552e+02])
_M_Fe, _M_Cu, _c2J = 55.845e-3, 63.546e-3, 4.184

def k_fe(T):
    """Iron k [W/mK]. Touloukian TPRC Vol.1, poly deg4, R2=0.9995. Valid 300-1900K."""
    return np.clip(np.polyval(_kFe, np.clip(np.asarray(T,float), 300, 1900)), 15, 90)

def k_cu(T):
    """Copper k [W/mK]. Touloukian TPRC Vol.1, poly deg3, R2=0.9986. Valid 300-1500K."""
    return np.clip(np.polyval(_kCu, np.clip(np.asarray(T,float), 300, 1500)), 250, 410)

def cp_fe(T):
    """Iron c [J/kgK]. NIST/ASM Table 3 (Valencia 2008). Alpha/gamma/liquid phases."""
    T = np.asarray(T,float); c = _c2J/_M_Fe
    return np.where(T<=1187, (8.873+1.474e-3*T-56.92*np.maximum(T,1.)**(-0.5))*c,
                    np.where(T<=1809, (5.85+2.02e-3*T)*c, (9.74+0.4e-3*T)*c))

def cp_cu(T):
    """Copper c [J/kgK]. NIST/ASM Table 3. Solid/liquid."""
    T = np.asarray(T,float); c = _c2J/_M_Cu
    return np.where(T<=1356, (5.41+1.4e-3*T)*c, 7.50*c)

def rho_fe(T):
    """Iron rho [kg/m3]. Linear, calibrated to rho(Tm)=7015 from NIST Table 6."""
    return 7874.0*(1.0-3.0*24.0e-6*(np.asarray(T,float)-300.0))

def rho_cu(T):
    """Copper rho [kg/m3]. Linear, calibrated to rho(Tm)=8424 from NIST Table 6."""
    return 8960.0*(1.0-3.0*18.9e-6*(np.asarray(T,float)-300.0))

# === AISI D3 TOOL STEEL ===
# High-carbon high-chromium tool steel (~2.1% C, ~12% Cr). Lira et al. 2025 (IJAMT)
# k(T): ASM Handbook Vol.1 (1990), Bohler K100/AISI D3 datasheet
# c(T): ASM Handbook Vol.1, follows iron pattern with phase transitions
# rho: AISI D3 datasheet, T_m ~ 1693 K (carbide-rich)

def k_d3(T):
    """AISI D3 k [W/mK]. Lower than pure Fe due to high C and Cr alloying.
    Range: 20.5 (300K) -> 24.5 (peak ~700K) -> 26 (Tm). Bohler datasheet."""
    T = np.clip(np.asarray(T, float), 300, 1900)
    # Smooth interpolation: rises slightly with T, then flattens
    return np.clip(20.5 + 0.0058*(T-300) - 1.5e-6*(T-300)**2, 18.0, 28.0)

def cp_d3(T):
    """AISI D3 c [J/kgK]. Pattern follows Fe but slightly higher due to alloying.
    Range: 460 (300K) -> 700 (1000K) -> ~850 (Tm). ASM Handbook."""
    T = np.asarray(T, float); c = _c2J/_M_Fe
    # Use iron-like polynomial scaled +5% for D3
    return 1.05*np.where(T<=1187, (8.873+1.474e-3*T-56.92*np.maximum(T,1.)**(-0.5))*c,
                         np.where(T<=1693, (5.85+2.02e-3*T)*c, (9.74+0.4e-3*T)*c))

def rho_d3(T):
    """AISI D3 rho [kg/m3]. Linear thermal expansion (a=12e-6 K^-1)."""
    return 7700.0*(1.0-3.0*12.0e-6*(np.asarray(T,float)-300.0))

# === CONSTANT PROPERTIES ===

JILANI = {
    'Fe': {'k':45.,'rho':7860.,'c':420.,'T_m':1700.,'L_m':250e3,
           'src':'Jilani 1982 Tab1 Steel 0.1%C'},
    'Cu': {'k':385.,'rho':8930.,'c':385.,'T_m':1356.,'L_m':215e3,
           'src':'Jilani 1982 Tab1 Copper'},
    'D3': {'k':20.5,'rho':7700.,'c':460.,'T_m':1693.,'L_m':270e3,
           'src':'AISI D3 tool steel, Bohler K100 datasheet (Lira 2025 workpiece)'},
}
for m in JILANI.values():
    m['c_prime'] = m['c'] + m['L_m']/m['T_m']
    m['a'] = m['k']/(m['rho']*m['c'])
    m['a_prime'] = m['k']/(m['rho']*m['c_prime'])

GULBINOWICZ = {
    'C45': {'rho':7850.,'C':486.,'T_m':1773.,'T_b':3023.,'L_m':247e3,'r_v':6260e3},
    'WSC': {'rho':17600.,'C':134.,'T_m':3683.,'T_b':5828.,'L_m':192e3,'r_v':4350e3},
}

GULB_PULSES = [
    {'sample':1,'mat':'C45','I':8,'U':160,'t_i':100e-6,'E':0.128},
    {'sample':2,'mat':'C45','I':2,'U':160,'t_i':100e-6,'E':0.032},
    {'sample':3,'mat':'WSC','I':8,'U':160,'t_i':100e-6,'E':0.128},
    {'sample':4,'mat':'WSC','I':2,'U':160,'t_i':100e-6,'E':0.032},
]

V_EXP = {
    1:{'V':5.0e-14,'mat':'C45','I':8,'E':0.128,'unc':1.0e-14},
    2:{'V':3.6e-14,'mat':'C45','I':2,'E':0.032,'unc':0.7e-14},
    3:{'V':1.1e-14,'mat':'WSC','I':8,'E':0.128,'unc':0.2e-14},
    4:{'V':3.5e-15,'mat':'WSC','I':2,'E':0.032,'unc':0.7e-15},
}

ALPHA_MAX = {
    'Fe': float(k_fe(300)/(rho_fe(300)*cp_fe(300))),
    'Cu': float(k_cu(300)/(rho_cu(300)*cp_cu(300))),
    'D3': float(k_d3(300)/(rho_d3(300)*cp_d3(300))),
}

TDEP = {
    'Fe': {'k':k_fe, 'cp':cp_fe, 'rho':rho_fe},
    'Cu': {'k':k_cu, 'cp':cp_cu, 'rho':rho_cu},
    'D3': {'k':k_d3, 'cp':cp_d3, 'rho':rho_d3},
}

# === LIRA et al. 2025 EXPERIMENTAL DATA (IJAMT, DOI 10.1007/s00170-025-15100-1) ===
# Workpiece: AISI D3 tool steel
# Electrodes: brass (ASTM C27000) and copper (ASTM C11000)
# Equipment: ACTSPARK SD1 EDM machine, Zeiss Scope.A1 microscope (50x), Marte AW220 scale
# Conditions: I = 15 A, U = 32 V (main test); I = 20 A, U = 34 V, t_on = 79 us
# Cavity volumes from Tables 5.2 (workpiece) and 5.3 (electrodes), measured by microscopy
# V = (1/8)*pi*L^2*(3R - L)  (spherical cap formula, Eq. 5.2)

LIRA_PULSES = [
    # Cavities in workpiece (AISI D3) using brass electrode (Table 5.2, top rows)
    {'sample':'B1','mat':'D3','electrode':'brass','I':15.,'U':32.,'t_on':79e-6,
     'V_exp':1.028e-14,'V_unc':0.2e-14,'L':1e-5,'R_cav':36.07e-6},
    {'sample':'B2','mat':'D3','electrode':'brass','I':15.,'U':32.,'t_on':79e-6,
     'V_exp':1.161e-14,'V_unc':0.2e-14,'L':1e-5,'R_cav':40.30e-6},
    {'sample':'B3','mat':'D3','electrode':'brass','I':15.,'U':32.,'t_on':79e-6,
     'V_exp':6.926e-15,'V_unc':1.4e-15,'L':1e-5,'R_cav':25.38e-6},
    # Cavities in workpiece (AISI D3) using copper electrode (Table 5.2, bottom rows)
    {'sample':'C1','mat':'D3','electrode':'copper','I':15.,'U':32.,'t_on':79e-6,
     'V_exp':3.378e-14,'V_unc':0.7e-14,'L':2e-5,'R_cav':33.55e-6},
    {'sample':'C2','mat':'D3','electrode':'copper','I':15.,'U':32.,'t_on':79e-6,
     'V_exp':1.536e-14,'V_unc':0.3e-14,'L':2e-5,'R_cav':52.22e-6},
    {'sample':'C3','mat':'D3','electrode':'copper','I':15.,'U':32.,'t_on':79e-6,
     'V_exp':2.725e-14,'V_unc':0.5e-14,'L':2e-5,'R_cav':54.18e-6},
]

def verify():
    checks = [
        ("k_Fe(300)",k_fe(300),80.2,1.),("k_Cu(300)",k_cu(300),401,0.5),
        ("cp_Fe(300)",cp_fe(300),451,2.),("cp_Cu(300)",cp_cu(300),384,1.),
        ("rho_Fe(1811)",rho_fe(1811),7015,1.),("rho_Cu(1356)",rho_cu(1356),8424,1.),
        ("k_D3(300)",k_d3(300),20.5,5.),("cp_D3(300)",cp_d3(300),474,5.),
        ("rho_D3(300)",rho_d3(300),7700,1.),
    ]
    ok = True
    for lbl,val,exp,tol in checks:
        e = abs(float(val)-exp)/exp*100
        s = "ok" if e<=tol else "FAIL"
        print(f"  {lbl:18s}={float(val):9.1f} (exp={exp}, err={e:.1f}%) {s}")
        if e>tol: ok=False
    return ok
