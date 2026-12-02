"""One ablation view (same protocol: leave-one-family-out, random few-shot runs, 5 repeats).
Merges exp_structures (h2/h3) and exp_kernel results; physics + g(kappa, s) is identical in both (checked).
Usage: python -I src/ablation_figs.py <exp_s_dir> <exp_kernel_dir> <outputs_dir>"""
import sys, os, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator

E, K, OUT = sys.argv[1:4]
FIG = os.path.join(OUT, "figs_exp"); TAB = os.path.join(OUT, "tables_exp")
plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
H2 = pd.read_csv(os.path.join(E, "h2.csv")); H3 = pd.read_csv(os.path.join(E, "h3.csv")); KR = pd.read_csv(os.path.join(K, "kernel.csv"))
k50 = os.path.join(K + "50", "kernel.csv")
if os.path.exists(k50): KR = pd.concat([KR, pd.read_csv(k50)], ignore_index=True)
a = H3[H3.model.isin(["S0", "S1", "S2", "S4"])].groupby(["model", "N"]).regret_pct.median().rename("loss")
b = H2.groupby(["model", "N"]).rmse_logF.mean().rename("rmse")
A = pd.concat([a, b], axis=1).reset_index().rename(columns={"model": "key"})
B = KR.groupby(["variant", "N"]).agg(loss=("regret_pct", "median"), rmse=("rmse_logF", "mean")).reset_index().rename(columns={"variant": "key"})
nn = sorted(set(A[A.key == "S4"].N) & set(B[B.key == "GKS"].N))
chk = A[A.key == "S4"].set_index("N").loss.loc[nn].values - B[B.key == "GKS"].set_index("N").loss.loc[nn].values
assert np.allclose(chk, 0, atol=1e-6), chk
T = pd.concat([A, B[B.key != "GKS"]]).replace({"key": {"S4": "PHYS_GKS"}})
NAME = {"S0": "GP only (no physics, no transfer)", "S1": "transfer GP, no physics", "S2": "multi-task GP, no physics",
        "G0": "physics + constant correction", "GK": "physics + residual GP g(κ)", "PHYS_GKS": "physics + residual GP g(κ, s)  (this work)"}
COL = {"S0": "#8a939c", "S1": "#e9a03b", "S2": "#2a9d8f", "G0": "#bbb", "GK": "#6baed6", "PHYS_GKS": "#1f5aa6"}
MK = {"S0": "o", "S1": "s", "S2": "^", "G0": "o", "GK": "s", "PHYS_GKS": "D"}
T.to_csv(os.path.join(TAB, "ablation.csv"), index=False)
phi = float(H3[H3.model == "PHI"].regret_pct.median())
xpos = lambda n: np.where(np.asarray(n) == 0, 2, n)
fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.2), sharey=True)
for ax, keys, title in [(axs[0], ["S0", "S1", "S2", "PHYS_GKS"], "(a) with vs without the physics model"),
                        (axs[1], ["G0", "GK", "PHYS_GKS"], "(b) how the residual is borrowed from other motors")]:
    for k in keys:
        d = T[T.key == k].sort_values("N"); ax.plot(xpos(d.N), d.loss, marker=MK[k], color=COL[k], lw=2.2 if k == "PHYS_GKS" else 1.6, label=NAME[k])
    ax.axhline(phi, color="k", ls="--", lw=1, label="physics model only (0 runs)")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.xaxis.set_minor_locator(NullLocator()); ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xticks([2, 5, 10, 20, 50]); ax.set_xticklabels(["0", "5", "10", "20", "50"]); ax.set_xlabel("experiments on the new motor (n)")
    ax.set_yticks([5, 10, 20, 50, 100]); ax.set_yticklabels(["5", "10", "20", "50", "100"]); ax.set_title(title, fontsize=9.5); ax.legend(fontsize=7.5)
axs[0].set_ylabel("performance loss [%] (median, ↓)")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "R1_ablation.png"), dpi=140); plt.close(fig)
print(T.pivot(index="key", columns="N", values="loss").round(1)); print(T.pivot(index="key", columns="N", values="rmse").round(3))
