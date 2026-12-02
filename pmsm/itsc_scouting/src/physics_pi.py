"""Dimensionless (Pi) groups of the CEITEC ITSC fault loop for the two published winding configurations.
Model (Zezula et al., arXiv 2607.29195 Eq.5 / 2504.12193 Eq.9):
  Rf = np(1-s/ns)Rs + (1/3)(s/ns)Rs + (ns/s)Rsc
  Lf = (2/3)(s/ns)np(ns-1)Leq + (1/3)(s/ns)(np(ns-1)+1)L0
Steady-state |If| ~ |u| / sqrt(Rf^2 + (we Lf)^2)   (|u|: dq voltage amplitude)
Imax = 8 A is taken from 2607.29195 Table I for BOTH configs (assumption for ns=6).
Usage: python -I src/physics_pi.py <out_csv>"""
import sys, itertools
import numpy as np, pandas as pd

cfg = {
    "CEITEC ns=6 (2504.12193)": dict(Rs=0.727, Ld=3.29e-3, Lq=3.12e-3, L0=2.74e-3, psi=18.4e-3, ns=6, np_=1, PP=21, Imax=8.0),
    "CEITEC ns=3 (2607.29195)": dict(Rs=0.630, Ld=1.68e-3, Lq=1.68e-3, L0=1.37e-3, psi=9.05e-3, ns=3, np_=1, PP=21, Imax=8.0),
}
Rsc_set = {"open-ish (456/442 mOhm)": 0.456, "61.4/47 mOhm": 0.0614, "20.0 mOhm": 0.020, "16.1 mOhm (hardest)": 0.0161}
rows = []
for (name, p), turns, (rname, Rsc), we in itertools.product(cfg.items(), [3, 6, 9], Rsc_set.items(), [1400.0, 2000.0]):
    s = turns / 25; ns, npp = p["ns"], p["np_"]; Leq = 0.5 * (p["Ld"] + p["Lq"])
    Rf = npp * (1 - s / ns) * p["Rs"] + (1 / 3) * (s / ns) * p["Rs"] + (ns / s) * Rsc
    Lf = (2 / 3) * (s / ns) * npp * (ns - 1) * Leq + (1 / 3) * (s / ns) * (npp * (ns - 1) + 1) * p["L0"]
    T = 1.0  # Nm load used in the datasets
    iq = T / (1.5 * p["PP"] * p["psi"])  # id=0, healthy approx
    u = np.hypot(-we * p["Lq"] * iq, p["Rs"] * iq + we * p["psi"])
    If = u / np.hypot(Rf, we * Lf)
    rows.append(dict(config=name, shorted_turns=turns, sigma=s, Rsc=rname, we=we,
                     kappa=p["psi"] / (Leq * p["Imax"]), xi=p["Lq"] / p["Ld"],
                     r_s=p["Rs"] * p["Imax"] / (we * p["psi"]), Rf_over_Rs=Rf / p["Rs"], beta=we * Lf / Rf,
                     iq_1Nm_pu=iq / p["Imax"], If_pred_pu=If / p["Imax"],
                     Pf_over_Pcu=(0.5 * (s / ns) * Rf * If**2) / (1.5 * p["Rs"] * iq**2)))
df = pd.DataFrame(rows); df.to_csv(sys.argv[1], index=False)
pd.set_option("display.width", 250, "display.max_rows", 200)
print(df[df.we == 1400].round(3).to_string())
