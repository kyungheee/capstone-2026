"""Core figures for the short report, with plain-language names for the normalisations:
   raw -> 'Raw gains (Kp, Ki)',  M4 -> 'τe-normalised (Kp/R, Ki·L/R²)',  M5 -> 'Ts-normalised (Kp·Ts/L, Ki·Ts²/L)'.
Usage: python -I src/core_figs.py <motors.json> <sim_dir> <out_dir>"""
import sys, os, json, itertools
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import Motor
from normalize import from_raw

motors_json, SIM, OUT = sys.argv[1:4]
FIG = os.path.join(OUT, "figs_core"); TAB = os.path.join(OUT, "tables_core")
os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
motors = [Motor(**d) for d in json.load(open(motors_json))]; M = {m.name: m for m in motors}; names = [m.name for m in motors]
COL = dict(zip(names, ["#1f5aa6", "#d1495b", "#2a9d8f", "#e9a03b", "#6c4ab6", "#5b6770"]))
Ts = 1e-4
SP = [("raw", "Raw gains", "log10 Kp_q [V/A]", "log10 Ki_q [V/(A·s)]"),
      ("M4", "τe-normalised (L/R)", "log10 Kp_q/Rs", "log10 Ki_q·Lq/Rs²"),
      ("M5", "Ts-normalised (Ts/L)", "log10 Kp_q·Ts/Lq", "log10 Ki_q·Ts²/Lq")]
A = pd.read_csv(os.path.join(SIM, "designA_step_s0.5.csv")); B = pd.read_csv(os.path.join(SIM, "designB_step_s0.5.csv"))
for D in (A, B):
    D["obj_q"] = D.iae_q.fillna(1).clip(upper=1)

# C1: collapse scatter (design A)
fig, axs = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
for ax, (sp, title, xl, _) in zip(axs, SP):
    for n in names:
        d = A[A.motor == n]; m = M[n]
        x, _ = from_raw(sp, d.Kp_q.values, d.Ki_q.values, m.lq, m.rs, Ts)
        ax.scatter(np.log10(x), np.log10(d.obj_q), s=6, alpha=.6, color=COL[n], label=n)
    ax.set_title(title, fontsize=10); ax.set_xlabel(xl)
axs[0].set_ylabel("log10 IAE_q  (lower = better tracking)"); axs[0].legend(fontsize=7, markerscale=2)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "C1_collapse.png"), dpi=130); plt.close(fig)

# C2: contour maps, 3 spaces x 6 motors
fig, axs = plt.subplots(3, len(names), figsize=(2.6 * len(names), 8.2), squeeze=False)
vmin = np.log10(B.obj_q.min())
for r, (sp, title, xl, yl) in enumerate(SP):
    for c, n in enumerate(names):
        d = B[(B.motor == n) & (B.space == sp)]
        Z = d.pivot(index="iy", columns="ix", values="obj_q").values
        X = np.sort(d.lx.unique()); Y = np.sort(d.ly.unique()); ax = axs[r, c]
        cs = ax.contourf(X, Y, np.log10(Z), levels=np.linspace(vmin, 0, 15), cmap="viridis_r")
        k = d.obj_q.idxmin(); ax.plot(d.loc[k, "lx"], d.loc[k, "ly"], "r*", ms=9)
        if r == 0: ax.set_title(n, fontsize=9)
        if c == 0: ax.set_ylabel(f"{title}\n{yl}", fontsize=7.5)
        ax.set_xlabel(xl, fontsize=7); ax.tick_params(labelsize=7)
fig.colorbar(cs, ax=axs, shrink=0.5, label="log10 IAE_q")
fig.savefig(os.path.join(FIG, "C2_contours.png"), dpi=120, bbox_inches="tight"); plt.close(fig)

# C3 / table: similarity summary per space
rows = []
for sp, title, _, _ in SP:
    grids = {n: np.log10(B[(B.motor == n) & (B.space == sp)].sort_values(["ix", "iy"]).obj_q.values) for n in names}
    for a_, b_ in itertools.combinations(names, 2):
        g1, g2 = grids[a_], grids[b_]
        rows.append(dict(space=title, pair=f"{a_}–{b_}", spearman=spearmanr(g1, g2).correlation,
                         regret_pct=100 * (10 ** (g2[np.argmin(g1)] - g2.min()) - 1)))
SIM_ = pd.DataFrame(rows); SIM_.to_csv(os.path.join(TAB, "similarity_pairs.csv"), index=False)
summ = SIM_.groupby("space", sort=False).agg(spearman_mean=("spearman", "mean"), spearman_min=("spearman", "min"),
                                             regret_median=("regret_pct", "median"), regret_max=("regret_pct", "max")).reset_index()
# optimum spread (design A, minimax optimum): max/min ratio of best q-axis gain coordinate across motors
best = []
for n in names:
    d = A[A.motor == n].copy(); d["F"] = np.maximum(d.iae_d.fillna(1).clip(upper=1), d.obj_q); r = d.loc[d.F.idxmin()]; m = M[n]
    best.append({sp: from_raw(sp, r.Kp_q, r.Ki_q, m.lq, m.rs, Ts) for sp, *_ in SP} | {"motor": n})
summ["best_Kp_ratio"] = [max(b[sp][0] for b in best) / min(b[sp][0] for b in best) for sp, *_ in SP]
summ["best_Ki_ratio"] = [max(b[sp][1] for b in best) / min(b[sp][1] for b in best) for sp, *_ in SP]
summ.to_csv(os.path.join(TAB, "similarity_summary.csv"), index=False)
BEST = pd.DataFrame([{"motor": b["motor"], **{f"{sp}_Kp": b[sp][0] for sp, *_ in SP}, **{f"{sp}_Ki": b[sp][1] for sp, *_ in SP}} for b in best])
BEST.to_csv(os.path.join(TAB, "best_gains.csv"), index=False)

fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
titles = [t for _, t, _, _ in SP]
data_s = [SIM_[SIM_.space == t].spearman for t in titles]; data_r = [SIM_[SIM_.space == t].regret_pct for t in titles]
for ax, data, yl in [(axs[0], data_s, "pairwise Spearman ρ of IAE_q maps (↑ = more alike)"), (axs[1], data_r, "regret of copying another motor's best gain [%] (↓)")]:
    ax.boxplot(data, showfliers=False); ax.set_xticks([1, 2, 3]); ax.set_xticklabels(titles, fontsize=8)
    for i, d in enumerate(data):
        ax.scatter(np.full(len(d), i + 1) + np.random.default_rng(i).normal(0, .05, len(d)), d, s=10, c="k", alpha=.5)
    ax.set_ylabel(yl, fontsize=8)
axs[1].set_yscale("symlog", linthresh=10)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "C3_similarity.png"), dpi=130); plt.close(fig)
print(summ.round(3).to_string())
