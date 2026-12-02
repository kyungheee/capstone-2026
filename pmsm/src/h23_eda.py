"""Figures/tables for H2 (surrogate accuracy) and H3 (optimisation regret).
Usage: python -I src/h23_eda.py <h23_dir> <out_dir>"""
import sys, os, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

H, OUT = sys.argv[1], sys.argv[2]
FIG = os.path.join(OUT, "figs"); TAB = os.path.join(OUT, "tables"); os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
H2 = pd.read_csv(os.path.join(H, "h2_raw.csv")); H3 = pd.read_csv(os.path.join(H, "h3_raw.csv")); BS = pd.read_csv(os.path.join(H, "h3_baselines.csv"))
MODELS = ["IND", "TR-raw", "TR-M4", "TR-M5", "TR-M5+Pi"]
LAB = {"IND": "Independent GP (target only)", "TR-raw": "Transfer GP, raw gains", "TR-M4": "Transfer GP, τe-normalised",
       "TR-M5": "Transfer GP, Ts-normalised", "TR-M5+Pi": "Transfer GP, Ts-normalised + motor features (proposed)", "RS-best": "Best of N random runs"}
COL = {"IND": "#5b6770", "TR-raw": "#e9a03b", "TR-M4": "#d1495b", "TR-M5": "#6c9bd2", "TR-M5+Pi": "#1f5aa6", "RS-best": "#2a9d8f"}
NS = sorted(H2.N.unique()); S = {}

# ---------------- H2
g = H2.groupby(["model", "N"])
TH2 = g.agg(rmse_logF_mean=("rmse_logF", "mean"), rmse_logF_sd=("rmse_logF", "std"), spearman_mean=("spearman_F", "mean")).reset_index()
TH2.to_csv(os.path.join(TAB, "H2_summary.csv"), index=False)
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
for m in MODELS:
    d = TH2[TH2.model == m].sort_values("N"); x = d.N.replace(0, 2)  # N=0 drawn at x=2 on the log axis
    axs[0].errorbar(x, d.rmse_logF_mean, yerr=d.rmse_logF_sd, marker="o", ms=4, capsize=2, color=COL[m], label=LAB[m])
    axs[1].plot(x, d.spearman_mean, marker="o", ms=4, color=COL[m])
for ax, yl in zip(axs, ["RMSE of log10 F on target test set (↓)", "Spearman ρ(F̂, F) on target test set (↑)"]):
    ax.set_xscale("log"); ax.set_xticks([2, 5, 10, 20, 50]); ax.set_xticklabels(["0", "5", "10", "20", "50"])
    ax.set_xlabel("target-motor simulations N"); ax.set_ylabel(yl)
axs[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "H2_learning_curves.png"), dpi=130); plt.close(fig)
piv = TH2.pivot(index="model", columns="N", values="rmse_logF_mean")
S["H2_rmse"] = piv.round(3).to_dict()
S["H2_ind_N50"] = float(piv.loc["IND", 50]); S["H2_prop_N0"] = float(piv.loc["TR-M5+Pi", 0]); S["H2_prop_N50"] = float(piv.loc["TR-M5+Pi", 50])
ind = piv.loc["IND"].dropna()
S["H2_ind_N_to_match_prop0"] = int(ind[ind <= piv.loc["TR-M5+Pi", 0]].index.min()) if (ind <= piv.loc["TR-M5+Pi", 0]).any() else None
per_t = H2.groupby(["target", "model", "N"]).rmse_logF.mean().unstack("N")
per_t.round(3).to_csv(os.path.join(TAB, "H2_by_target.csv"))

# ---------------- H3
TH3 = H3.groupby(["model", "N"]).regret_pct.agg(median="median", q25=lambda v: v.quantile(.25), q75=lambda v: v.quantile(.75),
                                                  mean="mean", share_le10=lambda v: 100 * (v <= 10).mean()).reset_index()
TH3.to_csv(os.path.join(TAB, "H3_summary.csv"), index=False)
TB = BS.groupby(["method", "target"]).regret_pct.mean().unstack()
TB.round(1).to_csv(os.path.join(TAB, "H3_baselines_by_target.csv"))
TBs = BS.groupby("method").regret_pct.agg(median="median", mean="mean", share_le10=lambda v: 100 * (v <= 10).mean())
TBs.round(2).to_csv(os.path.join(TAB, "H3_baselines_summary.csv"))
fig, ax = plt.subplots(figsize=(8.5, 4.3))
for m in MODELS + ["RS-best"]:
    d = TH3[TH3.model == m].sort_values("N"); x = d.N.replace(0, 2)
    ax.plot(x, d["median"], marker="o", ms=4, color=COL[m], label=LAB[m])
    ax.fill_between(x, d.q25, d.q75, color=COL[m], alpha=.10)
for meth, ls in [("B1-raw", ":"), ("B1-M5", "--"), ("B2-tech-opt", "-.")]:
    ax.axhline(TBs.loc[meth, "median"], color="k", ls=ls, lw=1, label={"B1-raw": "B1 copy source optimum (raw gains)", "B1-M5": "B1' copy source optimum (Ts-normalised)", "B2-tech-opt": "B2 technical optimum (Kp=L/3Ts, Ki=Kp·R/L)"}[meth])
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks([2, 5, 10, 20, 50]); ax.set_xticklabels(["0", "5", "10", "20", "50"])
ax.set_xlabel("target-motor simulations N"); ax.set_ylabel("decision regret  F_sim(x̂)/F_ref − 1  [%]  (median, IQR band)")
ax.legend(fontsize=7, loc="upper right", ncol=1)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "H3_regret_curves.png"), dpi=130); plt.close(fig)
p3 = TH3.pivot(index="model", columns="N", values="median")
S["H3_median"] = p3.round(1).to_dict(); S["H3_baseline_median"] = TBs["median"].round(1).to_dict()

# per-target heatmap at N = 0 and 20
rows = []
for N in [0, 20]:
    d = H3[H3.N == N].groupby(["model", "target"]).regret_pct.median().unstack()
    d.index = [f"{i} (N={N})" for i in d.index]; rows.append(d)
TT = pd.concat(rows + [TB.rename(index=lambda i: f"{i}")])
NM = {"IND": "Independent GP", "TR-raw": "Transfer·raw", "TR-M4": "Transfer·τe-norm", "TR-M5": "Transfer·Ts-norm", "TR-M5+Pi": "Transfer·Ts-norm+feat", "RS-best": "Best of N random", "B1-raw": "B1 copy (raw)", "B1-M5": "B1' copy (Ts-norm)", "B2-tech-opt": "B2 technical optimum"}
order = [f"{m} (N=0)" for m in ["TR-raw", "TR-M4", "TR-M5", "TR-M5+Pi"]] + [f"{m} (N=20)" for m in ["IND", "TR-M5", "TR-M5+Pi", "RS-best"]] + ["B1-raw", "B1-M5", "B2-tech-opt"]
TT = TT.reindex([o for o in order if o in TT.index])
TT.index = [NM.get(i.split(" (")[0], i) + (" (" + i.split(" (")[1] if " (" in i else "") for i in TT.index]
TT.round(1).to_csv(os.path.join(TAB, "H3_by_target.csv"))
fig, ax = plt.subplots(figsize=(8.5, 4.6))
im = ax.imshow(np.log10(TT.values.clip(0.1)), cmap="RdYlGn_r", vmin=0, vmax=3, aspect="auto")
ax.set_xticks(range(TT.shape[1])); ax.set_xticklabels(TT.columns, rotation=30, fontsize=8)
ax.set_yticks(range(TT.shape[0])); ax.set_yticklabels(TT.index, fontsize=8)
for i in range(TT.shape[0]):
    for j in range(TT.shape[1]):
        ax.text(j, i, f"{TT.values[i, j]:.0f}", ha="center", va="center", fontsize=7)
fig.colorbar(im, ax=ax, label="log10 regret [%]")
ax.set_title("decision regret [%] by target motor (median over 10 repeats)", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "H3_regret_by_target.png"), dpi=130); plt.close(fig)

json.dump(S, open(os.path.join(OUT, "summary_h23.json"), "w"), indent=1, default=float)
print(json.dumps(S, indent=1, default=float))
