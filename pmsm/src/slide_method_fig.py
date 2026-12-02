"""Slide figure for 'Method: what the physics model misses' -- three panels that map to the three bullets.
One held-out real motor, sweep of the q-axis integral correction rate (other gains at the real optimum):
 1) physics model Phi vs real (gap = residual)   2) residual vs residual GP (other motors only) +- 2 sd   3) Phi + g vs real
Usage: python -I src/slide_method_fig.py <motors.json> <sim_real_dir> <outputs_dir> [family real speed udc]"""
import os, sys, json, zlib
from dataclasses import replace
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import Motor, metrics
from plant import Mismatch, make_real_env, run_real
from dimless_model import pi_groups, simulate
from exp_structures import gp_full, Sc, gains, feats_s, Ts

MJ, SIM, OUT = sys.argv[1:4]
FAM, REAL, SP, UF = (sys.argv[4], int(sys.argv[5]), float(sys.argv[6]), float(sys.argv[7])) if len(sys.argv) > 7 else ("GEM-IPM", 3, 0.9, 0.8)
plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
M = {d["name"]: Motor(**d) for d in json.load(open(MJ))}; ZC = ["z_kpd", "z_kid", "z_kpq", "z_kiq"]
D = pd.read_csv(os.path.join(SIM, "real_conditions.csv")); Dl = D[D.kind == "lhs"]
src = Dl[Dl.motor != FAM].groupby(["real", "speed", "udc"]).sample(n=10, random_state=1).reset_index(drop=True)
Zs = src[ZC].values; Ss = np.vstack([feats_s(M[q.motor], q.speed, q.udc)[0] for q in src.itertuples()])
PHs = np.zeros((len(src), 2))
for (mo, sp, uf), idx in src.groupby(["motor", "speed", "udc"]).indices.items():
    PHs[idx] = np.log10(np.column_stack(simulate(pi_groups(M[mo], sp, uf), Zs[idx])))
X = np.hstack([Zs, Ss]); sc = Sc(X); Rs = np.log10(src[["obj_d", "obj_q"]].values) - PHs
G = [gp_full(sc(X), Rs[:, a]) for a in range(2)]
m = M[FAM]; s_vec, P = feats_s(m, SP, UF)
O = pd.read_csv(os.path.join(OUT, "tables_eda2", "optimum_real.csv"))
z0 = O[(O.real == f"{FAM}#{REAL}") & (O.speed == SP) & (O.udc == UF)][ZC].values[0]
mis = Mismatch.draw(10 * (zlib.crc32(m.name.encode()) % 997) + REAL); wm = SP * m.n_nom * np.pi / 30
env = make_real_env(m, mis, wm, UF, Ts); mm = replace(m, u_dc=m.u_dc * UF)
ks = np.linspace(-5, -1, 25); Zw = np.tile(z0, (len(ks), 1)); Zw[:, 3] = ks
ph = np.log10(np.column_stack(simulate(P, Zw))); Xw = sc(np.hstack([Zw, np.tile(s_vec, (len(ks), 1))]))
pr = [G[a].predict(Xw, return_std=True) for a in range(2)]
tot = np.column_stack([ph[:, a] + pr[a][0] for a in range(2)]); j = tot.argmax(1)
phF = ph.max(1); finF = tot.max(1); gF = finF - phF; sdF = np.column_stack([p[1] for p in pr])[np.arange(len(ks)), j]
real = []
for z in Zw:
    e = metrics(run_real(m, mis, gains(m, z), wm, UF, tau=Ts, env=env), mm, tau=Ts)
    real.append(np.log10(min(max(e["iae_d"], e["iae_q"]), 1.0)) if np.isfinite(e["iae_d"] + e["iae_q"]) else 0.0)
real = np.array(real); rF = real - phF
rm = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))
x = ks; C_R, C_P, C_G, C_F = "k", "#888", "#c0504d", "#1f5aa6"
fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
ax = axs[0]
ax.fill_between(x, phF, real, color=C_G, alpha=.15, lw=0, label="gap = residual r")
ax.plot(x, real, "-o", color=C_R, ms=4, lw=2, label="real motor"); ax.plot(x, phF, "--", color=C_P, lw=1.8, label="physics model Φ")
ax.set_title("(a) physics model Φ", fontsize=10); ax.set_ylabel("log10 error F"); ax.legend(fontsize=8, loc="upper right")
ax.text(.03, .05, f"error {rm(phF, real):.3f}", transform=ax.transAxes, fontsize=8, color=C_P)
ax = axs[1]
ax.axhline(0, color="#bbb", lw=1)
ax.fill_between(x, gF - 2 * sdF, gF + 2 * sdF, color=C_G, alpha=.12, lw=0, label="GP ± 2σ")
ax.plot(x, rF, "-o", color=C_R, ms=4, lw=2, label="actual residual r = log F − log Φ"); ax.plot(x, gF, "-", color=C_G, lw=2, label="residual GP g(κ, s)\n(trained on other motors)")
ax.set_title("(b) residual GP", fontsize=10); ax.set_ylabel("residual (log10)"); ax.legend(fontsize=8, loc="upper right")
ax = axs[2]
ax.plot(x, real, "-o", color=C_R, ms=4, lw=2, label="real motor"); ax.plot(x, finF, "-", color=C_F, lw=2.2, label="Φ + g")
ax.plot(x, phF, "--", color=C_P, lw=1.4, alpha=.6, label="Φ (for reference)")
for curve, c in [(real, C_R), (finF, C_F)]: ax.plot(x[curve.argmin()], curve.min(), "*", color=c, ms=13, mec="w")
ax.set_title("(c) final prediction  log F̂ = log Φ + g", fontsize=10); ax.set_ylabel("log10 error F"); ax.legend(fontsize=8, loc="upper right")
ax.text(.03, .05, f"error {rm(finF, real):.3f}   (★ = optimum)", transform=ax.transAxes, fontsize=8, color=C_F)
for ax in axs: ax.set_xlabel("log10 integral correction rate (q)")
yl = (min(real.min(), phF.min(), finF.min()) - .05, max(real.max(), phF.max(), finF.max()) + .12); axs[0].set_ylim(yl); axs[2].set_ylim(yl)
fig.tight_layout(); fn = os.path.join(OUT, "figs_slides", "S4_physics_residual_final.png"); os.makedirs(os.path.dirname(fn), exist_ok=True)
fig.savefig(fn, dpi=140); plt.close(fig)
print(json.dumps(dict(case=f"{FAM}#{REAL} {SP} {UF}", rmse_phi=rm(phF, real), rmse_final=rm(finF, real), rmse_resid_zero=rm(0 * rF, rF), file=fn), indent=1))
