"""Open up the residual GP for one held-out motor family: who gets the weight, and what mean / uncertainty it produces.
mu_g(x*) = rbar + sum_i w_i (r_i - rbar),  w = (K + sn^2 I)^-1 k*,  sd_g^2 = k(x*,x*) - k*^T (K + sn^2 I)^-1 k*
(a) weight per source case vs distance in s   (b) total weight per source family   (c) prediction along one gain with uncertainty vs real plant
Usage: python -I src/gp_weights_fig.py <motors.json> <sim_real_dir> <outputs_dir> [family]"""
import os, sys, json, zlib
from dataclasses import replace
import numpy as np, pandas as pd
from scipy.linalg import cho_solve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import Motor, metrics
from plant import Mismatch, make_real_env, run_real
from dimless_model import pi_groups, simulate
from exp_structures import gp_full, Sc, gains, feats_s, Ts

MJ, SIM, OUT = sys.argv[1:4]; FAM = sys.argv[4] if len(sys.argv) > 4 else "Prius2004"
plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
MDS = json.load(open(MJ)); M = {d["name"]: Motor(**d) for d in MDS}; NAMES = [d["name"] for d in MDS]
COL = dict(zip(NAMES, ["#1f5aa6", "#e9a03b", "#2a9d8f", "#c0504d", "#7b5ea7", "#6b7b8c"]))
ZC = ["z_kpd", "z_kid", "z_kpq", "z_kiq"]; SP, UF = 0.5, 1.0
D = pd.read_csv(os.path.join(SIM, "real_conditions.csv")); Dl = D[D.kind == "lhs"]
src = Dl[Dl.motor != FAM].groupby(["real", "speed", "udc"]).sample(n=10, random_state=1).reset_index(drop=True)
Zs = src[ZC].values; Ss = np.vstack([feats_s(M[r.motor], r.speed, r.udc)[0] for r in src.itertuples()])
PHs = np.zeros((len(src), 2))
for (mo, sp, uf), idx in src.groupby(["motor", "speed", "udc"]).indices.items():
    PHs[idx] = np.log10(np.column_stack(simulate(pi_groups(M[mo], sp, uf), Zs[idx])))
Rs = np.log10(src[["obj_d", "obj_q"]].values) - PHs
X = np.hstack([Zs, Ss]); sc = Sc(X); Xs = sc(X)
G = [gp_full(Xs, Rs[:, a]) for a in range(2)]

m = M[FAM]; s_vec, P = feats_s(m, SP, UF)
O = pd.read_csv(os.path.join(OUT, "tables_eda2", "optimum_real.csv"))
z0 = O[(O.real == f"{FAM}#1") & (O.speed == SP) & (O.udc == UF)][ZC].values[0]
xstar = sc(np.hstack([z0, s_vec])[None])


def weights(g, x):
    kstar = g.kernel_(g.X_train_, x)[:, 0]          # white-noise term is 0 between distinct points
    return cho_solve((g.L_, True), kstar)


a_q = 1; w = weights(G[a_q], xstar)
src["w"] = w; src["s_dist"] = np.linalg.norm(sc(np.hstack([Zs, np.tile(s_vec, (len(src), 1))]))[:, 4:] - Xs[:, 4:], axis=1)
case = src.groupby(["real", "motor", "speed", "udc"]).agg(w=("w", "sum"), s_dist=("s_dist", "first")).reset_index()
fam_w = src.groupby("motor").w.apply(lambda v: np.abs(v).sum()); fam_w = fam_w / fam_w.sum()
fam_d = src.groupby("motor").s_dist.median()
rbar = G[a_q]._y_train_mean; mu = G[a_q].predict(xstar)[0]

# (c) sweep q-axis proportional rate on the real plant, others at the real optimum
mis = Mismatch.draw(10 * (zlib.crc32(m.name.encode()) % 997) + 1); wm = SP * m.n_nom * np.pi / 30
env = make_real_env(m, mis, wm, UF, Ts); mm = replace(m, u_dc=m.u_dc * UF)
ks = np.linspace(-2, -0.05, 18); Zw = np.tile(z0, (len(ks), 1)); Zw[:, 2] = ks
ph = np.log10(np.column_stack(simulate(P, Zw))); Xw = sc(np.hstack([Zw, np.tile(s_vec, (len(ks), 1))]))
pr = [G[a].predict(Xw, return_std=True) for a in range(2)]
mu_w = np.column_stack([ph[:, a] + pr[a][0] for a in range(2)]); sd_w = np.column_stack([pr[a][1] for a in range(2)])
j = mu_w.argmax(1); muF = mu_w.max(1); sdF = sd_w[np.arange(len(ks)), j]; phF = ph.max(1)
realF = []
for z in Zw:
    e = metrics(run_real(m, mis, gains(m, z), wm, UF, tau=Ts, env=env), mm, tau=Ts)
    realF.append(np.log10(min(max(e["iae_d"], e["iae_q"]), 1.0)) if np.isfinite(e["iae_d"] + e["iae_q"]) else 0.0)
realF = np.array(realF)

fig, axs = plt.subplots(1, 3, figsize=(15.5, 4.3), gridspec_kw=dict(width_ratios=[1.15, .8, 1.15]))
ax = axs[0]
for f in NAMES:
    if f == FAM: continue
    d = case[case.motor == f]; ax.scatter(d.s_dist, d.w, s=22, color=COL[f], alpha=.8, label=f)
ax.axhline(0, color="#999", lw=.6); ax.set_xlabel(f"distance in s from the new motor ({FAM})"); ax.set_ylabel("summed weight wᵢ of that case's 10 runs")
ax.set_title("(a) weight of each source case (motor × condition)", fontsize=10); ax.legend(fontsize=7.5)
ax = axs[1]
order = fam_d.sort_values().index
ax.barh(range(len(order)), 100 * fam_w[order], color=[COL[f] for f in order]); ax.set_yticks(range(len(order)))
ax.set_yticklabels([f"{f}\n(s-dist {fam_d[f]:.1f})" for f in order], fontsize=8); ax.invert_yaxis(); ax.set_xlabel("share of total |weight| [%]")
ax.set_title("(b) which motors the GP borrows from", fontsize=10)
ax = axs[2]
ax.plot(ks, realF, "k-o", ms=3, lw=1.5, label=f"real plant ({FAM}#1)")
ax.plot(ks, phF, "--", color="#888", label="physics model Φ")
ax.plot(ks, muF, color="#1f5aa6", lw=2, label="Φ + ĝ  (mean)"); ax.fill_between(ks, muF - 2 * sdF, muF + 2 * sdF, color="#1f5aa6", alpha=.15, label="± 2 σ_g")
ax.set_xlabel("log10 proportional correction rate (q), other gains fixed"); ax.set_ylabel("log10 error F"); ax.legend(fontsize=7.5)
ax.set_title("(c) what the GP predicts for the new motor (0 runs on it)", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "figs_eda2", "T8_gp_weights.png"), dpi=140); plt.close(fig)
S = dict(family=FAM, rbar=float(rbar), mu_at_opt=float(mu), borrowed=float(mu - rbar), fam_weight_share={k: float(v) for k, v in fam_w.items()},
         fam_s_dist={k: float(v) for k, v in fam_d.items()}, n_train=int(len(src)),
         rmse_phi=float(np.sqrt(np.mean((phF - realF) ** 2))), rmse_phig=float(np.sqrt(np.mean((muF - realF) ** 2))),
         cover_2sd=float(np.mean(np.abs(realF - muF) <= 2 * sdF)), sd_mean=float(sdF.mean()), kernel_q=str(G[a_q].kernel_))
json.dump(S, open(os.path.join(OUT, "summary_gpw.json"), "w"), indent=1); print(json.dumps(S, indent=1))
