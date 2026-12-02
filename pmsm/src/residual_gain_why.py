"""Why the residual GP must take the gains as input.
(a) one held-out motor/condition: sweep the q-axis integral rate on the real plant. A correction that ignores the gains
    (even the exact per-case mean residual) only shifts Phi up/down -> same argmin as Phi. g(kappa, s) bends the curve.
(b) all 162 cases x 5 repeats, 0 runs on the new motor: loss of the chosen gain with constant / g(kappa) / g(kappa, s) correction.
(c) two-way split of residual variance (balanced design: 162 cases x 200 shared gain points): case / gain / gain x case.
Usage: python -I src/residual_gain_why.py <motors.json> <sim_real_dir> <exp_kernel_dir> <outputs_dir>"""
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

MJ, SIM, KD, OUT = sys.argv[1:5]; FAM, REAL, SP, UF = "GEM-IPM", 3, 0.9, 0.8
plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
M = {d["name"]: Motor(**d) for d in json.load(open(MJ))}; ZC = ["z_kpd", "z_kid", "z_kpq", "z_kiq"]
D = pd.read_csv(os.path.join(SIM, "real_conditions.csv")); L = D[D.kind == "lhs"].sort_values(["real", "speed", "udc", "idx"]).reset_index(drop=True)
# residual table
r = np.empty(len(L))
for (mo, sp, uf, re), idx in L.groupby(["motor", "speed", "udc", "real"]).indices.items():
    T = L.iloc[idx]; ph = np.log10(np.column_stack(simulate(pi_groups(M[mo], sp, uf), T[ZC].values))).max(1)
    r[idx] = np.log10(np.maximum(T.obj_d, T.obj_q).values) - ph
L["r"] = r; L["case"] = L.real + "|" + L.speed.astype(str) + "|" + L.udc.astype(str)
tot = ((L.r - L.r.mean()) ** 2).mean()
cm = L.groupby("case").r.transform("mean"); gm = L.groupby("idx").r.transform("mean")
v_case = ((cm - L.r.mean()) ** 2).mean() / tot; v_gain = ((gm - L.r.mean()) ** 2).mean() / tot; v_int = 1 - v_case - v_gain

# (a) residual GP trained without the held-out family
Dl = D[D.kind == "lhs"]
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
phg = np.column_stack([ph[:, a] + G[a].predict(Xw) for a in range(2)]).max(1); phF = ph.max(1)
real = []
for z in Zw:
    e = metrics(run_real(m, mis, gains(m, z), wm, UF, tau=Ts, env=env), mm, tau=Ts)
    real.append(np.log10(min(max(e["iae_d"], e["iae_q"]), 1.0)) if np.isfinite(e["iae_d"] + e["iae_q"]) else 0.0)
real = np.array(real)
cmean = L[L.case == f"{FAM}#{REAL}|{SP}|{UF}"].r.mean(); const = phF + cmean
loss = lambda curve: 100 * (10 ** (real[curve.argmin()] - real.min()) - 1)
la = dict(phi=loss(phF), const=loss(const), phig=loss(phg))

# (b) decision across all cases (exp_kernel, 0 runs)
K = pd.read_csv(os.path.join(KD, "kernel.csv")); kb = K[K.N == 0].groupby("variant").regret_pct.median()

fig, axs = plt.subplots(1, 3, figsize=(16, 5.2), gridspec_kw=dict(width_ratios=[1.35, .9, .8]))
ax = axs[0]
ax.plot(ks, real, "k-o", ms=3.5, lw=1.8, label="real motor (measured)")
ax.plot(ks, phF, "--", color="#888", lw=1.5, label="physics model Φ")
ax.plot(ks, const, "-", color="#e9a03b", lw=1.8, label="Φ + exact mean residual of this case (no gain input)")
ax.plot(ks, phg, "-", color="#1f5aa6", lw=2.2, label="Φ + g(κ, s)  (gain as input, other motors only)")
for curve, c, lab in [(real, "k", "best"), (const, "#e9a03b", ""), (phg, "#1f5aa6", "")]:
    ax.axvline(ks[curve.argmin()], color=c, lw=1, ls=":")
yl = ax.get_ylim(); ax.set_ylim(yl)
ax.annotate(f"  chosen by Φ or Φ + constant\n  → loss {la['const']:.0f}%", (ks[const.argmin()], yl[1] - .01), color="#c77d10", fontsize=8.5, ha="left", va="top")
ax.annotate(f"chosen by Φ + g(κ, s)  \n→ loss {la['phig']:.0f}%  ", (ks[phg.argmin()], yl[1] - .01), color="#1f5aa6", fontsize=8.5, ha="right", va="top")
ax.set_xlabel("log10 integral correction rate (q),  other gains fixed"); ax.set_ylabel("log10 error F")
ax.set_title(f"(a) example: {FAM} #{REAL} (held out), speed {SP}, Udc {UF}\na constant shift cannot move the optimum", fontsize=9.5); ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(.5, -.16), ncol=2, frameon=False)
ax = axs[1]
names = [("G0", "constant\n(no gain input)", "#e9a03b"), ("GK", "g(κ)", "#6baed6"), ("GKS", "g(κ, s)", "#1f5aa6")]
ax.bar(range(3), [kb[k] for k, *_ in names], color=[c for *_, c in names])
for i, (k, *_) in enumerate(names): ax.text(i, kb[k], f"{kb[k]:.1f}%", ha="center", va="bottom", fontsize=9)
ax.set_xticks(range(3)); ax.set_xticklabels([n for _, n, _ in names]); ax.set_ylabel("loss of chosen gain [%] (median, ↓)")
ax.set_title("(b) all 162 cases, 0 runs on the new motor:\nresidual correction with / without gain input", fontsize=9.5)
ax = axs[2]
parts = [(v_case, "motor × condition only\n(a constant per case can fix this)", "#e9a03b"), (v_gain, "gain point\n(same for every motor)", "#6baed6"),
         (v_int, "gain × motor/condition\n(depends on both)", "#1f5aa6")]
b = 0
for v, lab, c in parts:
    ax.bar(0, 100 * v, bottom=b, color=c, width=.55); ax.text(.33, b + 50 * v, f"{100 * v:.0f}%  {lab}", va="center", fontsize=8.5); b += 100 * v
ax.set_xlim(-.4, 1.8); ax.set_xticks([]); ax.set_ylabel("share of residual variance [%]"); ax.set_ylim(0, 100)
ax.set_title("(c) where the residual varies\n(162 cases × 200 shared gain points)", fontsize=9.5); ax.spines["bottom"].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "figs_eda2", "T4c_gain_input_why.png"), dpi=140); plt.close(fig)
S = dict(v_case=float(v_case), v_gain=float(v_gain), v_int=float(v_int), sweep_loss=la, case_mean_resid=float(cmean),
         decision_N0={k: float(kb[k]) for k in ["G0", "GK", "GKS"]})
json.dump(S, open(os.path.join(OUT, "summary_gainwhy.json"), "w"), indent=1); print(json.dumps(S, indent=1))
