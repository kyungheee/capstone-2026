"""Figures/tables for the S0/S1/S2/S4 comparison on mismatched real plants.
Usage: python -I src/exp_s_figs.py <exp_dir> <outputs_dir>"""
import sys, os, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
from scipy.stats import wilcoxon

E, OUT = sys.argv[1:3]
FIG = os.path.join(OUT, "figs_exp"); TAB = os.path.join(OUT, "tables_exp"); os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
H2 = pd.read_csv(os.path.join(E, "h2.csv")); H3 = pd.read_csv(os.path.join(E, "h3.csv"))
MOD = [("S0", "S0 Independent GP", "#8a939c", "o"), ("S1", "S1 Mean-function transfer", "#e9a03b", "s"),
       ("S2", "S2 Multi-task GP", "#2a9d8f", "^"), ("S4", "S3 Physics task-kernel", "#1f5aa6", "D")]
NS = [0, 5, 10, 20, 50]; S = {}
xpos = lambda n: np.where(np.asarray(n) == 0, 2, n)


def axfmt(ax):
    ax.set_xscale("log"); ax.xaxis.set_minor_locator(NullLocator()); ax.set_xticks([2, 5, 10, 20, 50]); ax.set_xticklabels(["0", "5", "10", "20", "50"])
    ax.set_xlabel("experiments on the new motor (n)")


# summary table
g3 = H3.groupby(["model", "N"]).regret_pct
T = pd.DataFrame({"median_regret": g3.median(), "q25": g3.quantile(.25), "q75": g3.quantile(.75), "share_le5": g3.apply(lambda v: 100 * (v <= 5).mean()),
                  "share_le10": g3.apply(lambda v: 100 * (v <= 10).mean())}).reset_index()
T = T.merge(H2.groupby(["model", "N"]).rmse_logF.mean().rename("rmse_logF").reset_index(), on=["model", "N"], how="left")
T.to_csv(os.path.join(TAB, "summary.csv"), index=False)
S["median"] = T.pivot(index="model", columns="N", values="median_regret").round(1).to_dict()
S["share_le5"] = T.pivot(index="model", columns="N", values="share_le5").round(1).to_dict()
S["rmse"] = T.pivot(index="model", columns="N", values="rmse_logF").round(3).to_dict()

# N@ thresholds (median regret <= thr) and cost reduction vs S0
rows = []
for thr in [5, 10, 15]:
    for k, *_ in MOD:
        d = T[(T.model == k)].set_index("N").median_regret
        ok = [n for n in NS if n in d.index and d[n] <= thr]
        rows.append(dict(threshold_pct=thr, model=k, N_at=min(ok) if ok else np.nan))
NT = pd.DataFrame(rows); NT.to_csv(os.path.join(TAB, "n_at_threshold.csv"), index=False)
S["N_at"] = {f"{r.model}@{r.threshold_pct}": (None if np.isnan(r.N_at) else int(r.N_at)) for r in NT.itertuples()}

# paired Wilcoxon: S4 vs each, per n (pairs = same real motor, condition, repeat)
rows = []
for n in NS:
    a = H3[(H3.model == "S4") & (H3.N == n)].set_index(["real", "speed", "udc", "rep"]).regret_pct
    for k in ["S0", "S1", "S2"]:
        b = H3[(H3.model == k) & (H3.N == n)].set_index(["real", "speed", "udc", "rep"]).regret_pct
        j = a.index.intersection(b.index)
        if len(j) > 10:
            st = wilcoxon(a.loc[j], b.loc[j]); rows.append(dict(N=n, vs=k, n_pairs=len(j), S4_better_share=100 * (a.loc[j] < b.loc[j]).mean(),
                                                               median_diff=float(np.median(a.loc[j] - b.loc[j])), p_value=st.pvalue))
WX = pd.DataFrame(rows); WX.to_csv(os.path.join(TAB, "wilcoxon_s4.csv"), index=False)

# E1 / E2
fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
for k, lab, c, mk in MOD:
    d = T[T.model == k].sort_values("N")
    axs[0].plot(xpos(d.N), d.rmse_logF, marker=mk, color=c, lw=2, label=lab)
    axs[1].plot(xpos(d.N), d.median_regret, marker=mk, color=c, lw=2, label=lab)
for ref, ls, lab in [("PHI", "--", "Φ-only (physics model, 0 runs)"), ("RULE", "-.", "textbook rule (0 runs)")]:
    axs[1].axhline(H3[H3.model == ref].regret_pct.median(), color="k", ls=ls, lw=1.1, label=lab)
d = T[T.model == "RS"].sort_values("N"); axs[1].plot(xpos(d.N), d.median_regret, ":", marker=".", color="#999", label="best of n random runs")
axs[1].axhline(5, color="#c33", lw=.8, alpha=.6); axs[1].text(2.05, 5.3, "5% target", color="#c33", fontsize=8)
axfmt(axs[0]); axfmt(axs[1]); axs[0].set_ylabel("prediction error on new motor\n(RMSE of log10 objective, ↓)")
axs[1].set_yscale("log"); axs[1].yaxis.set_minor_locator(NullLocator()); axs[1].set_yticks([2, 5, 10, 20, 50, 100]); axs[1].set_yticklabels(["2", "5", "10", "20", "50", "100"])
axs[1].set_ylabel("performance loss vs best known gains [%]\n(median, ↓)"); axs[0].legend(fontsize=8); axs[1].legend(fontsize=7.5)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "E1_curves.png"), dpi=140); plt.close(fig)

# E3 share of cases within 5%
fig, ax = plt.subplots(figsize=(6.4, 3.8))
for k, lab, c, mk in MOD:
    d = T[T.model == k].sort_values("N"); ax.plot(xpos(d.N), d.share_le5, marker=mk, color=c, lw=2, label=lab)
ax.axhline(100 * (H3[H3.model == "PHI"].regret_pct <= 5).mean(), color="k", ls="--", lw=1.1, label="Φ-only")
axfmt(ax); ax.set_ylabel("cases with loss ≤ 5% [%] (↑)"); ax.legend(fontsize=7.5); ax.set_ylim(0, 100)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "E3_share_le5.png"), dpi=140); plt.close(fig)

# E4 per-condition median regret at n = 10
n0 = 10
C = H3[H3.N.isin([n0])].copy(); C["cond"] = C.speed.map(lambda v: f"{v:.1f}n") + " " + C.udc.map(lambda v: f"{v:.1f}U")
P = C.groupby(["model", "cond"]).regret_pct.median().unstack().reindex([m for m, *_ in MOD] + ["RS"])
P.loc["PHI"] = H3[H3.model == "PHI"].assign(cond=lambda d: d.speed.map(lambda v: f"{v:.1f}n") + " " + d.udc.map(lambda v: f"{v:.1f}U")).groupby("cond").regret_pct.median()
P.round(1).to_csv(os.path.join(TAB, "by_condition_n10.csv"))
fig, ax = plt.subplots(figsize=(9, 3.4))
im = ax.imshow(np.log10(P.values.clip(0.5)), cmap="RdYlGn_r", vmin=0, vmax=2, aspect="auto")
ax.set_xticks(range(P.shape[1])); ax.set_xticklabels(P.columns, rotation=30, fontsize=8); ax.set_yticks(range(P.shape[0])); ax.set_yticklabels([f"{i.replace('S4', 'S3')} (n={n0})" if i not in ("PHI",) else "Φ-only (n=0)" for i in P.index], fontsize=8)
for i in range(P.shape[0]):
    for j in range(P.shape[1]): ax.text(j, i, f"{P.values[i, j]:.0f}", ha="center", va="center", fontsize=7.5)
fig.colorbar(im, ax=ax, label="log10 loss [%]"); ax.set_title("median loss [%] by operating condition (n = speed / nominal, U = Udc / nominal)", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "E4_by_condition.png"), dpi=140); plt.close(fig)
S["phi_median"] = float(H3[H3.model == "PHI"].regret_pct.median()); S["rule_median"] = float(H3[H3.model == "RULE"].regret_pct.median())
S["phi_share_le5"] = float(100 * (H3[H3.model == "PHI"].regret_pct <= 5).mean())
S["wilcoxon"] = WX.round(4).to_dict(orient="records")
json.dump(S, open(os.path.join(OUT, "summary_exp.json"), "w"), indent=1, default=float)
print(T.pivot(index="model", columns="N", values="median_regret").round(1)); print(T.pivot(index="model", columns="N", values="share_le5").round(0)); print(NT.pivot(index="model", columns="threshold_pct", values="N_at")); print(WX.round(4))
