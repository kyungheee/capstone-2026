"""H4 figure + tables. Usage: python -I src/exp_kernel_figs.py <kernel_dir> <outputs_dir>"""
import sys, os, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
from scipy.stats import wilcoxon

K, OUT = sys.argv[1:3]
FIG = os.path.join(OUT, "figs_exp"); TAB = os.path.join(OUT, "tables_exp")
plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
R = pd.read_csv(os.path.join(K, "kernel.csv"))
V = [("G0", "constant correction (mean residual)", "#bbb", "o"), ("GK", "g(κ): generic kernel, all motors equal", "#6baed6", "s"),
     ("GKS", "g(κ, s): physics kernel (S3)", "#1f5aa6", "D")]
NS = [0, 5, 10, 20]; xpos = lambda n: np.where(np.asarray(n) == 0, 2, n)
g = R.groupby(["variant", "N"])
T = pd.DataFrame({"median_regret": g.regret_pct.median(), "share_le5": g.regret_pct.apply(lambda v: 100 * (v <= 5).mean()),
                  "rmse_logF": g.rmse_logF.mean()}).reset_index()
T.to_csv(os.path.join(TAB, "kernel_summary.csv"), index=False)
key = ["real", "speed", "udc", "rep"]; rows = []
for n in NS:
    a = R[(R.variant == "GKS") & (R.N == n)].set_index(key)
    for k in ["G0", "GK"]:
        b = R[(R.variant == k) & (R.N == n)].set_index(key).loc[a.index]
        for met in ["rmse_logF", "regret_pct"]:
            d = a[met] - b[met]
            rows.append(dict(N=n, vs=k, metric=met, GKS_better_share=100 * (d < 0).mean(), median_diff=float(d.median()),
                             p_value=float(wilcoxon(a[met], b[met]).pvalue) if (d != 0).any() else 1.0))
WX = pd.DataFrame(rows); WX.to_csv(os.path.join(TAB, "kernel_wilcoxon.csv"), index=False)
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
for k, lab, c, mk in V:
    d = T[T.variant == k].sort_values("N")
    axs[0].plot(xpos(d.N), d.rmse_logF, marker=mk, color=c, lw=2, label=lab); axs[1].plot(xpos(d.N), d.median_regret, marker=mk, color=c, lw=2, label=lab)
for ax in axs:
    ax.set_xscale("log"); ax.xaxis.set_minor_locator(NullLocator()); ax.set_xticks([2, 5, 10, 20]); ax.set_xticklabels(["0", "5", "10", "20"]); ax.set_xlabel("experiments on the new motor (n)")
axs[0].set_ylabel("prediction error on new motor (RMSE log10 F, ↓)"); axs[1].set_ylabel("performance loss [%] (median, ↓)"); axs[0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "K1_kernel.png"), dpi=140); plt.close(fig)
S = {"median": T.pivot(index="variant", columns="N", values="median_regret").round(2).to_dict(),
     "rmse": T.pivot(index="variant", columns="N", values="rmse_logF").round(4).to_dict(),
     "share_le5": T.pivot(index="variant", columns="N", values="share_le5").round(1).to_dict(), "wilcoxon": WX.round(5).to_dict(orient="records")}
json.dump(S, open(os.path.join(OUT, "summary_kernel.json"), "w"), indent=1, default=float)
print(T.round(3)); print(WX.round(4))
