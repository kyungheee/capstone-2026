"""EDA of the operating-condition expansion (27 conditions x 6 motors).
K1 rule (textbook) regret map, K2 does Ts-normalisation still align optima across motors (per condition),
K3 cost of ignoring the condition (nominal-condition optimum reused elsewhere), K4 what drives rule failure.
Usage: python -I src/cond_eda.py <motors.json> <sim_cond_dir> <out_dir>"""
import sys, os, json, warnings
from dataclasses import replace
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import Motor, make_env, run_episode, metrics

warnings.filterwarnings("ignore")
MJ, SIMD, OUT = sys.argv[1:4]
FIG = os.path.join(OUT, "figs_cond"); TAB = os.path.join(OUT, "tables_cond"); os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
motors = [Motor(**d) for d in json.load(open(MJ))]; M = {m.name: m for m in motors}; names = [m.name for m in motors]
COL = dict(zip(names, ["#1f5aa6", "#d1495b", "#2a9d8f", "#e9a03b", "#6c4ab6", "#5b6770"]))
Ts = 1e-4
D = pd.read_csv(os.path.join(SIMD, "conditions.csv")); D["F"] = np.maximum(D.obj_d, D.obj_q)
KEY = ["motor", "speed", "udc", "ref"]
S = {}


def vmargin(m, sp, uf):
    we = m.p * sp * m.n_nom * np.pi / 30
    return (uf * m.u_dc / 2 - we * m.psi) / (m.lq * 0.5 * m.i_max / Ts)


# reference = best of (Powell result, all LHS, rule)
best = D.groupby(KEY).F.min().rename("F_best")
D = D.join(best, on=KEY)
rule = D[D.kind == "rule"].set_index(KEY)
refz = D.loc[D.groupby(KEY).F.idxmin()].set_index(KEY)
C = rule[["F", "F_best", "sat"]].rename(columns={"F": "F_rule", "sat": "sat_rule"}).copy()
C["rule_regret_pct"] = 100 * (C.F_rule / C.F_best - 1)
C = C.reset_index()
C["vmargin"] = [vmargin(M[r.motor], r.speed, r.udc) for r in C.itertuples()]
C["emf_ratio"] = [M[r.motor].p * r.speed * M[r.motor].n_nom * np.pi / 30 * M[r.motor].psi / (r.udc * M[r.motor].u_dc / 2) for r in C.itertuples()]
C.to_csv(os.path.join(TAB, "K_rule_by_condition.csv"), index=False)
S["n_conditions"] = int(C.groupby(["speed", "udc", "ref"]).ngroups); S["n_rows"] = int(len(D))
S["rule_regret_median"] = float(C.rule_regret_pct.median()); S["rule_share_gt20"] = float(100 * (C.rule_regret_pct > 20).mean())
S["rule_regret_by_ref"] = C.groupby("ref").rule_regret_pct.median().round(1).to_dict()
S["rule_regret_by_speed"] = C.groupby("speed").rule_regret_pct.median().round(1).to_dict()
S["rule_regret_by_udc"] = C.groupby("udc").rule_regret_pct.median().round(1).to_dict()

# ---------------- K1 heatmap
C["cond"] = C.ref.str[:3] + " " + C.speed.map(lambda v: f"{v:.1f}n") + " " + C.udc.map(lambda v: f"{v:.1f}U")
order = [f"{r[:3]} {s:.1f}n {u:.1f}U" for r in ["step", "ramp", "dynamic"] for s in [0.2, 0.5, 0.9] for u in [0.8, 1.0, 1.2]]
H = C.pivot(index="motor", columns="cond", values="rule_regret_pct").reindex(index=names, columns=order)
H.round(1).to_csv(os.path.join(TAB, "K1_rule_regret_matrix.csv"))
fig, ax = plt.subplots(figsize=(13, 3.6))
im = ax.imshow(np.log10(H.values.clip(0.3)), cmap="RdYlGn_r", vmin=0, vmax=2.5, aspect="auto")
ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=90, fontsize=7.5); ax.set_yticks(range(len(names))); ax.set_yticklabels(names)
for i in range(H.shape[0]):
    for j in range(H.shape[1]):
        ax.text(j, i, f"{H.values[i, j]:.0f}", ha="center", va="center", fontsize=6.5)
for x in [8.5, 17.5]: ax.axvline(x, color="k", lw=1)
cb = fig.colorbar(im, ax=ax, pad=.01); cb.set_label("log10 loss [%]")
ax.set_title("Textbook rule (Kp = L/3Ts, Ki = Kp·R/L): performance loss vs best known gains [%]   (n = speed / nominal, U = Udc / nominal)", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "K1_rule_regret_map.png"), dpi=140); plt.close(fig)

# ---------------- K2 optimum alignment across motors per condition, in 3 spaces
def to_space(m, z, sp):
    kpq, kiq = 10 ** z[2], 10 ** z[3]
    Kp, Ki = kpq * m.lq / Ts, kiq * m.lq / Ts**2
    return {"Raw gains": (Kp, Ki), "τe-normalised": (Kp / m.rs, Ki * m.lq / m.rs**2), "Ts-normalised": (kpq, kiq)}[sp]
rows = []
for (sp, uf, ref), g in refz.reset_index().groupby(["speed", "udc", "ref"]):
    for space in ["Raw gains", "τe-normalised", "Ts-normalised"]:
        v = np.array([to_space(M[r.motor], [r.z_kpd, r.z_kid, r.z_kpq, r.z_kiq], space) for r in g.itertuples()])
        rows.append(dict(speed=sp, udc=uf, ref=ref, space=space, Kp_ratio=v[:, 0].max() / v[:, 0].min(), Ki_ratio=v[:, 1].max() / v[:, 1].min()))
    # same LHS points for all motors in Ts space -> direct rank similarity of F across motors
    L = D[(D.kind == "lhs") & (D.speed == sp) & (D.udc == uf) & (D.ref == ref)].pivot(index="idx", columns="motor", values="F")
    rho = [spearmanr(L[a], L[b]).correlation for i, a in enumerate(names) for b in names[i + 1:]]
    rows.append(dict(speed=sp, udc=uf, ref=ref, space="Ts-normalised", spearman_mean=np.mean(rho), spearman_min=np.min(rho)))
K2 = pd.DataFrame(rows); K2.to_csv(os.path.join(TAB, "K2_alignment_by_condition.csv"), index=False)
K2s = K2.dropna(subset=["Kp_ratio"]).groupby("space").Kp_ratio.agg(["median", "min", "max"]).reindex(["Raw gains", "τe-normalised", "Ts-normalised"])
K2s.round(2).to_csv(os.path.join(TAB, "K2_summary.csv"))
S["K2_Kp_ratio_median"] = K2s["median"].round(2).to_dict()
rs = K2.dropna(subset=["spearman_mean"])
S["K2_ts_spearman_median"] = float(rs.spearman_mean.median()); S["K2_ts_spearman_min_cond"] = float(rs.spearman_mean.min())
S["K2_ts_spearman_by_ref"] = rs.groupby("ref").spearman_mean.median().round(2).to_dict()
fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
data = [K2[(K2.space == s) & K2.Kp_ratio.notna()].Kp_ratio for s in ["Raw gains", "τe-normalised", "Ts-normalised"]]
axs[0].boxplot(data, showfliers=False); axs[0].set_xticks([1, 2, 3]); axs[0].set_xticklabels(["Raw gains", "τe-normalised", "Ts-normalised"])
for i, d in enumerate(data): axs[0].scatter(np.full(len(d), i + 1) + np.random.default_rng(i).normal(0, .05, len(d)), d, s=9, c="k", alpha=.5)
axs[0].set_yscale("log"); axs[0].set_ylabel("spread of best Kp_q across 6 motors\n(max / min, one dot per condition)")
for ref, mk in [("step", "o"), ("ramp", "s"), ("dynamic", "^")]:
    d = rs[rs.ref == ref]
    axs[1].scatter(d.speed + {"step": -0.02, "ramp": 0, "dynamic": 0.02}[ref], d.spearman_mean, marker=mk, s=30, label=ref,
                   c=d.udc, cmap="viridis", vmin=0.8, vmax=1.2)
axs[1].set_xlabel("speed / nominal"); axs[1].set_ylabel("mean pairwise Spearman of objective\n(Ts-normalised, same gain points)"); axs[1].legend(fontsize=8, title="reference", title_fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "K2_alignment.png"), dpi=140); plt.close(fig)

# ---------------- K3 cost of ignoring the condition: nominal (0.5, 1.0, step) optimum reused in all conditions
rows = []
for m in motors:
    z0 = refz.loc[(m.name, 0.5, 1.0, "step"), ["z_kpd", "z_kid", "z_kpq", "z_kiq"]].values.astype(float)
    for (sp, uf, ref), r in refz.loc[m.name].iterrows():
        mm = replace(m, u_dc=m.u_dc * uf); om = sp * m.n_nom * np.pi / 30
        kp_d, ki_d, kp_q, ki_q = 10 ** z0
        e = metrics(run_episode(mm, (kp_d * m.ld / Ts, ki_d * m.ld / Ts**2, kp_q * m.lq / Ts, ki_q * m.lq / Ts**2), om, ref=ref, tau=Ts), mm, tau=Ts)
        F = max(min(e["iae_d"], 1) if np.isfinite(e["iae_d"]) else 1, min(e["iae_q"], 1) if np.isfinite(e["iae_q"]) else 1)
        rows.append(dict(motor=m.name, speed=sp, udc=uf, ref=ref, F_nominal_gain=F, F_best=r.F, regret_pct=100 * (F / r.F - 1)))
K3 = pd.DataFrame(rows); K3.to_csv(os.path.join(TAB, "K3_ignore_condition.csv"), index=False)
S["K3_regret_median"] = float(K3.regret_pct.median()); S["K3_regret_by_ref"] = K3.groupby("ref").regret_pct.median().round(1).to_dict()
S["K3_share_gt20"] = float(100 * (K3.regret_pct > 20).mean())

# ---------------- K4 drivers of rule failure
fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
for ref, mk in [("step", "o"), ("ramp", "s"), ("dynamic", "^")]:
    d = C[C.ref == ref]
    axs[0].scatter(d.vmargin.clip(lower=1e-3), d.rule_regret_pct.clip(lower=0.3), marker=mk, s=22, alpha=.75, label=ref)
axs[0].set_xscale("log"); axs[0].set_yscale("log"); axs[0].set_xlabel("q-step voltage margin  (Udc/2 − ωe·ψ) / (Lq·0.5·Imax/Ts)")
axs[0].set_ylabel("textbook-rule loss [%]"); axs[0].legend(fontsize=8)
for x in axs[0:1]: x.xaxis.set_minor_locator(NullLocator())
bp = [K3[K3.ref == r].regret_pct.clip(lower=0.3) for r in ["step", "ramp", "dynamic"]] + [C[C.ref == r].rule_regret_pct.clip(lower=0.3) for r in ["step", "ramp", "dynamic"]]
axs[1].boxplot(bp, showfliers=False); axs[1].set_yscale("log")
axs[1].set_xticks(range(1, 7)); axs[1].set_xticklabels(["nominal-opt\nstep", "nominal-opt\nramp", "nominal-opt\ndynamic", "rule\nstep", "rule\nramp", "rule\ndynamic"], fontsize=8)
axs[1].set_ylabel("loss vs best known gains [%]")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "K4_drivers.png"), dpi=140); plt.close(fig)
S["corr_log_vmargin_log_rule_regret"] = float(spearmanr(C.vmargin, C.rule_regret_pct).correlation)

# optimum shift table per motor: best kappa_p,q range across conditions
sh = refz.reset_index().groupby("motor").agg(kpq_min=("z_kpq", lambda v: 10 ** v.min()), kpq_max=("z_kpq", lambda v: 10 ** v.max()),
                                              kpd_min=("z_kpd", lambda v: 10 ** v.min()), kpd_max=("z_kpd", lambda v: 10 ** v.max()))
sh.round(3).to_csv(os.path.join(TAB, "K5_optimum_range.csv"))
json.dump(S, open(os.path.join(OUT, "summary_cond.json"), "w"), indent=1, default=float)
print(json.dumps(S, indent=1, default=float))
