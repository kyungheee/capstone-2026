"""How many runs on the new motor to reach loss <= 10%: GP only vs physics + residual GP, for random and sequential-BO run selection.
Usage: python -I src/cost_fig.py <exp_s_dir> <exp_q2_dir> <outputs_dir>"""
import sys, os, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator

E, Q, OUT = sys.argv[1:4]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
H3 = pd.read_csv(os.path.join(E, "h3.csv")); Q2 = pd.read_csv(os.path.join(Q, "q2.csv"))
THR = 10
stat = lambda d: d.groupby("N").regret_pct.agg(med="median", q25=lambda v: v.quantile(.25), q75=lambda v: v.quantile(.75)).reset_index()
panels = [("(a) runs chosen at random", stat(H3[H3.model == "S0"]), stat(H3[H3.model == "S4"])),
          ("(b) runs chosen by sequential BO", stat(Q2[Q2.strategy == "S0-BO"]), stat(Q2[Q2.strategy == "S4-BO"]))]
fig, axs = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True); S = {}
xpos = lambda n: np.where(np.asarray(n) == 0, 2, n)
for ax, (title, a, b) in zip(axs, panels):
    for d, lab, c, mk in [(a, "GP only (no physics, no transfer)", "#8a939c", "o"), (b, "physics + residual GP (transfer)", "#1f5aa6", "D")]:
        ax.fill_between(xpos(d.N), d.q25.clip(lower=.5), d.q75, color=c, alpha=.12, lw=0)
        ax.plot(xpos(d.N), d.med, marker=mk, color=c, lw=2.2, ms=6, label=f"{lab}")
    ax.axhline(THR, color="#c33", lw=1.2, ls="--"); ax.text(28, THR * 1.07, "target: loss ≤ 10%", color="#c33", fontsize=9)
    na = int(a[a.med <= THR].N.min()); nb = int(b[b.med <= THR].N.min()); S[title] = dict(gp_only=na, transfer=nb, saving_pct=100 * (1 - nb / na))
    for n, c in [(na, "#8a939c"), (nb, "#1f5aa6")]:
        ax.axvline(n, color=c, lw=1, ls=":"); ax.annotate(f"{n} runs", (n, 3.2), color=c, fontsize=10, ha="center", weight="bold")
    ax.annotate("", xy=(nb, 5.0), xytext=(na, 5.0), arrowprops=dict(arrowstyle="->", color="k", lw=1.5))
    ax.text(np.sqrt(na * nb), 5.4, f"{na} → {nb} runs  (−{100 * (1 - nb / na):.0f}%)", ha="center", fontsize=10.5, weight="bold")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.xaxis.set_minor_locator(NullLocator()); ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xticks([2, 5, 10, 20, 50]); ax.set_xticklabels(["0", "5", "10", "20", "50"]); ax.set_yticks([3, 5, 10, 20, 50, 100, 200])
    ax.set_yticklabels(["3", "5", "10", "20", "50", "100", "200"]); ax.set_ylim(2.8, 260); ax.set_xlim(1.8, 60)
    ax.set_xlabel("experiments on the new motor (n)"); ax.set_title(title, fontsize=10.5); ax.legend(fontsize=8.5, loc="upper right", title="line = median, band = middle 50% of cases", title_fontsize=8)
axs[0].set_ylabel("performance loss of the chosen gains [%]  (↓)")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "figs_exp", "C1_cost_reduction.png"), dpi=140); plt.close(fig)
json.dump(S, open(os.path.join(OUT, "summary_cost.json"), "w"), indent=1); print(S)
