"""How much of the residual r = log F_real - log Phi is explained by the gain point (200 shared LHS points x 162 cases).
(a) eta^2 vs permutation null  (b) split-half reproducibility of per-gain mean residual  (c) per-gain mean residual over two gains
Usage: python -I src/residual_gain_fig.py <motors.json> <sim_real_dir> <outputs_dir>"""
import os, sys, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import Motor
from dimless_model import pi_groups, simulate

MJ, SIM, OUT = sys.argv[1:4]
plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
M = {d["name"]: Motor(**d) for d in json.load(open(MJ))}
D = pd.read_csv(os.path.join(SIM, "real_conditions.csv")); L = D[D.kind == "lhs"].sort_values(["real", "speed", "udc", "idx"]).reset_index(drop=True)
ZC = ["z_kpd", "z_kid", "z_kpq", "z_kiq"]; r = np.empty(len(L))
for (mo, sp, uf, re), idx in L.groupby(["motor", "speed", "udc", "real"]).indices.items():
    T = L.iloc[idx]; ph = np.log10(np.column_stack(simulate(pi_groups(M[mo], sp, uf), T[ZC].values))).max(1)
    r[idx] = np.log10(np.maximum(T.obj_d, T.obj_q).values) - ph
L["r"] = r
eta = lambda v: v.groupby(L.idx).transform("mean").var(ddof=0) / v.var(ddof=0)
e = eta(L.r); rng = np.random.default_rng(0)
null = np.array([eta(pd.Series(rng.permutation(L.r.values))) for _ in range(500)])
cases = L[["real", "speed", "udc"]].drop_duplicates().sample(frac=1, random_state=0); h = len(cases) // 2
half = lambda c: L.merge(c, on=["real", "speed", "udc"]).groupby("idx").r.mean()
m1, m2 = half(cases.iloc[:h]), half(cases.iloc[h:]); rho = np.corrcoef(m1, m2)[0, 1]
gm = L.groupby("idx").r.mean(); G = L.groupby("idx")[ZC].first()

fig, axs = plt.subplots(1, 3, figsize=(15, 4.3), gridspec_kw=dict(width_ratios=[1, 1, 1.15]))
ax = axs[0]
ax.hist(100 * null, bins=25, color="#bbb", label=f"if r ignored the gain point\n(500 shuffles, max {100 * null.max():.1f}%)")
ax.axvline(100 * e, color="#1f5aa6", lw=3, label=f"actual: {100 * e:.1f}%")
ax.set_xscale("symlog", linthresh=1); ax.set_xticks([0, 0.5, 1, 5, 10, 20, 30]); ax.set_xticklabels(["0", "0.5", "1", "5", "10", "20", "30"])
ax.set_xlabel("share of residual variance explained by the gain point [%]"); ax.set_ylabel("count"); ax.legend(fontsize=8, loc="upper center")
ax.set_title("(a) far above chance", fontsize=10)
ax = axs[1]
ax.scatter(m1, m2, s=14, color="#1f5aa6", alpha=.7); lim = [min(m1.min(), m2.min()) - .02, max(m1.max(), m2.max()) + .02]
ax.plot(lim, lim, "r--", lw=.8); ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("mean residual at each gain point\n(random half of the 162 cases)"); ax.set_ylabel("same gain point, other half")
ax.set_title(f"(b) reproducible: correlation {rho:.2f}  (200 gain points)", fontsize=10)
ax = axs[2]
sc = ax.scatter(G.z_kiq, G.z_kpq, c=gm, s=36, cmap="RdBu_r", vmin=-.3, vmax=.3, edgecolor="k", lw=.3)
cb = fig.colorbar(sc, ax=ax); cb.set_label("mean residual r  (0.3 = model 2× too optimistic)")
ax.set_xlabel("log10 integral correction rate (q)"); ax.set_ylabel("log10 proportional correction rate (q)")
ax.set_title("(c) where the model is too optimistic: small integral gain", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "figs_eda2", "T4b_residual_gain.png"), dpi=140); plt.close(fig)
S = dict(eta2=float(e), null_mean=float(null.mean()), null_max=float(null.max()), split_half_corr=float(rho), gm_min=float(gm.min()), gm_max=float(gm.max()),
         corr_with_gain={c: float(np.corrcoef(G[c], gm)[0, 1]) for c in ZC})
json.dump(S, open(os.path.join(OUT, "summary_resgain.json"), "w"), indent=1); print(S)
