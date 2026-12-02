"""Why the model works in log F: error of Phi is multiplicative, F spans orders of magnitude.
All LHS points of all real motors x conditions. Usage: python -I src/log_rationale.py <motors.json> <sim_real_dir> <outputs_dir>"""
import os, sys, json
import numpy as np, pandas as pd
from scipy.stats import skew
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import Motor
from dimless_model import pi_groups, simulate

MJ, SIM, OUT = sys.argv[1:4]
M = {d["name"]: Motor(**d) for d in json.load(open(MJ))}; ZC = ["z_kpd", "z_kid", "z_kpq", "z_kiq"]
L = pd.read_csv(os.path.join(SIM, "real_conditions.csv")); L = L[L.kind == "lhs"].reset_index(drop=True)
ph = np.empty(len(L))
for (mo, sp, uf), idx in L.groupby(["motor", "speed", "udc"]).indices.items():
    ph[idx] = np.column_stack(simulate(pi_groups(M[mo], sp, uf), L.iloc[idx][ZC].values)).max(1)
F = np.minimum(np.maximum(L.obj_d, L.obj_q).values, 1.0); ok = np.isfinite(ph) & (ph > 0)
F, ph = F[ok], ph[ok]
q = pd.qcut(ph, 5, labels=False)
sd_lin = [float(np.std((F - ph)[q == k])) for k in range(5)]
sd_log = [float(np.std(np.log10(F / ph)[q == k])) for k in range(5)]
S = dict(n=int(ok.sum()), sd_lin_by_phi_quintile=sd_lin, sd_log_by_phi_quintile=sd_log,
         F_min=float(F.min()), F_max=float(F.max()), F_range=float(F.max() / F.min()),
         F_p1=float(np.percentile(F, 1)), F_p99=float(np.percentile(F, 99)),
         skew_F=float(skew(F)), skew_logF=float(skew(np.log10(F))))
json.dump(S, open(os.path.join(OUT, "summary_log.json"), "w"), indent=1); print(json.dumps(S, indent=1))
