"""Q2 figure + tables. Usage: python -I src/exp_q2_figs.py <q2_dir> <exp_s_dir> <outputs_dir>"""
import sys, os, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
from scipy.stats import wilcoxon

Q, E, OUT = sys.argv[1:4]
FIG = os.path.join(OUT, "figs_exp"); TAB = os.path.join(OUT, "tables_exp")
plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
R = pd.read_csv(os.path.join(Q, "q2.csv")); H3 = pd.read_csv(os.path.join(E, "h3.csv"))
ST = [("S0-BO", "GP only + sequential BO", "#8a939c", "o"), ("S4-RND", "physics + residual GP, random points", "#e9a03b", "s"),
      ("S4-LOC", "physics + residual GP, points around model optimum", "#2a9d8f", "^"), ("S4-BO", "physics + residual GP, sequential BO", "#1f5aa6", "D")]
NS = [5, 10, 20]
g = R.groupby(["strategy", "N"]).regret_pct
T = pd.DataFrame({"median_regret": g.median(), "q25": g.quantile(.25), "q75": g.quantile(.75),
                  "share_le5": g.apply(lambda v: 100 * (v <= 5).mean()), "median_regret_best_measured": R.groupby(["strategy", "N"]).regret_best_pct.median()}).reset_index()
T.to_csv(os.path.join(TAB, "q2_summary.csv"), index=False)
S = {"median": T.pivot(index="strategy", columns="N", values="median_regret").round(1).to_dict(),
     "share_le5": T.pivot(index="strategy", columns="N", values="share_le5").round(1).to_dict()}
s4n0 = float(H3[(H3.model == "S4") & (H3.N == 0)].regret_pct.median()); S["S4_zero_shot"] = s4n0
nat = {}
for thr in [5, 10]:
    for k, *_ in ST:
        d = T[T.strategy == k].set_index("N").median_regret; ok = [n for n in NS if d[n] <= thr]; nat[f"{k}@{thr}"] = min(ok) if ok else None
S["N_at"] = nat
rows = []
for n in NS:
    a = R[(R.strategy == "S4-BO") & (R.N == n)].set_index(["real", "speed", "udc", "rep"]).regret_pct
    for k in ["S0-BO", "S4-RND", "S4-LOC"]:
        b = R[(R.strategy == k) & (R.N == n)].set_index(["real", "speed", "udc", "rep"]).regret_pct.loc[a.index]
        rows.append(dict(N=n, vs=k, S4BO_better_share=100 * (a < b).mean(), p_value=wilcoxon(a, b).pvalue))
WX = pd.DataFrame(rows); WX.to_csv(os.path.join(TAB, "q2_wilcoxon.csv"), index=False); S["wilcoxon"] = WX.round(5).to_dict(orient="records")

fig, axs = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw=dict(width_ratios=[1.25, 1]))
ax = axs[0]
for k, lab, c, mk in ST:
    d = T[T.strategy == k].sort_values("N")
    ax.plot(d.N, d.median_regret, marker=mk, color=c, lw=2, label=lab)
ax.axhline(s4n0, color="k", ls="--", lw=1.1, label="physics + residual GP, 0 runs"); ax.axhline(5, color="#c33", lw=.8, alpha=.6); ax.text(5.1, 5.3, "5% target", color="#c33", fontsize=8)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(3, 130); ax.xaxis.set_minor_locator(NullLocator()); ax.yaxis.set_minor_locator(NullLocator())
ax.set_xticks(NS); ax.set_xticklabels(NS); ax.set_yticks([5, 10, 20, 50, 100]); ax.set_yticklabels(["5", "10", "20", "50", "100"])
ax.set_xlabel("experiments on the new motor (n)"); ax.set_ylabel("performance loss [%] (median, ↓)"); ax.legend(fontsize=7.5)
ax = axs[1]
for k, lab, c, mk in ST:
    d = T[T.strategy == k].sort_values("N"); ax.plot(d.N, d.share_le5, marker=mk, color=c, lw=2, label={"S0-BO": "GP only + BO", "S4-RND": "random", "S4-LOC": "around optimum", "S4-BO": "sequential BO"}[k])
ax.set_xscale("log"); ax.xaxis.set_minor_locator(NullLocator()); ax.set_xticks(NS); ax.set_xticklabels(NS); ax.set_ylim(0, 100)
ax.set_xlabel("experiments on the new motor (n)"); ax.set_ylabel("cases with loss ≤ 5% [%] (↑)"); ax.legend(fontsize=7.5)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "Q2_selection.png"), dpi=140); plt.close(fig)
json.dump(S, open(os.path.join(OUT, "summary_q2.json"), "w"), indent=1, default=float)
print(T.round(1)); print(nat); print(WX.round(4))
