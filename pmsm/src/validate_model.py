"""Validate the dimensionless model against GEM on all 162 motor x condition cases (200 LHS gain points each).
Outputs: tables_model/*.csv, figs_model/*.png, summary_model.json.
Usage: python -I src/validate_model.py <motors.json> <sim_cond_dir> <out_dir>"""
import sys, os, json, time
import numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import Motor
from dimless_model import pi_groups, simulate

MJ, SIMD, OUT = sys.argv[1:4]
TAB = os.path.join(OUT, "tables_model"); os.makedirs(TAB, exist_ok=True)
motors = {d["name"]: Motor(**d) for d in json.load(open(MJ))}
D = pd.read_csv(os.path.join(SIMD, "conditions.csv")); D["F"] = np.maximum(D.obj_d, D.obj_q)
KEY = ["motor", "speed", "udc", "ref"]
t0 = time.time(); rows, pts = [], []
for key, g in D.groupby(KEY):
    m = motors[key[0]]; P = pi_groups(m, key[1], key[2])
    Z = g[["z_kpd", "z_kid", "z_kpq", "z_kiq"]].values
    jd, jq = simulate(P, Z, ref=key[3]); Fm = np.maximum(jd, jq)
    lhs = (g.kind == "lhs").values
    Fg = g.F.values
    rows.append(dict(zip(KEY, key), **P, spearman_F=spearmanr(Fm[lhs], Fg[lhs]).correlation,
                     rmse_log=np.sqrt(np.mean((np.log10(Fm[lhs]) - np.log10(Fg[lhs]))**2)),
                     spearman_d=spearmanr(jd[lhs], g.obj_d.values[lhs]).correlation, spearman_q=spearmanr(jq[lhs], g.obj_q.values[lhs]).correlation))
    pts.append(pd.DataFrame(dict(zip(KEY, key)) | dict(kind=g.kind.values, F_gem=Fg, F_model=Fm, d_gem=g.obj_d.values, d_model=jd, q_gem=g.obj_q.values, q_model=jq)))
V = pd.DataFrame(rows); V.to_csv(os.path.join(TAB, "model_vs_gem_by_case.csv"), index=False)
PT = pd.concat(pts); PT.to_csv(os.path.join(TAB, "model_vs_gem_points.csv"), index=False)
print(f"{len(V)} cases in {time.time()-t0:.1f}s")
print(V.groupby("ref")[["spearman_F", "rmse_log", "spearman_d", "spearman_q"]].median().round(3))
print(V.groupby("speed")[["spearman_F", "rmse_log"]].median().round(3))
print(V.sort_values("spearman_F").head(8)[KEY + ["spearman_F", "rmse_log", "eta", "nu", "th"]].round(3))
