"""Simplified key figures for the short report.
S0: same raw gains vs same Ts-normalised gains -> q-axis step responses of 6 motors overlaid
S2: H2 learning curve (3 models), S3: H3 regret (3 models + 2 rule baselines)
Usage: python -I src/simple_figs.py <motors.json> <outputs_dir>"""
import sys, os, json, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import Motor, make_env, run_episode, metrics

warnings.filterwarnings("ignore")
MJ, OUT = sys.argv[1], sys.argv[2]
FIG = os.path.join(OUT, "figs_simple"); TAB = os.path.join(OUT, "tables_simple"); os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
motors = [Motor(**d) for d in json.load(open(MJ))]; names = [m.name for m in motors]
COL = dict(zip(names, ["#1f5aa6", "#d1495b", "#2a9d8f", "#e9a03b", "#6c4ab6", "#5b6770"]))
Ts = 1e-4

# ---------------- S0
rows = []
fig, axs = plt.subplots(2, 1, figsize=(7.5, 6.2), sharex=True)
cases = [("same raw gains  (Kp = 5 V/A, Ki = 5000 V/(A·s))", lambda m: (5.0, 5000.0)),
         ("same Ts-normalised gains  (Kp·Ts/L = 0.3, Ki/Kp = R/L)", lambda m: (0.3 * m.lq / Ts, 0.3 * m.lq / Ts * m.rs / m.lq))]
for ax, (title, gfun) in zip(axs, cases):
    for m in motors:
        om = 0.5 * m.n_nom * np.pi / 30; env = make_env(m, om, Ts)
        kq, iq_ = gfun(m)
        kd, id_ = (kq, iq_) if "raw" in title else (0.3 * m.ld / Ts, 0.3 * m.rs / Ts)
        ep = run_episode(m, (kd, id_, kq, iq_), om, tau=Ts, env=env); r = metrics(ep, m, tau=Ts)
        t = ep["t"] * 1e3; w = t >= 11
        ax.plot(t[w] - 12, ep["iq"][w] / m.i_max, color=COL[m.name], lw=1.4, label=m.name)
        rows.append(dict(case="raw" if "raw" in title else "Ts-normalised", motor=m.name, iae_q=r["iae_q"], overshoot_q=r["overshoot_q"], diverged=r["diverged"]))
    ax.plot([-1, 0, 0, 10], [0, 0, .5, .5], "k--", lw=1, label="reference iq*")
    ax.set_title(title, fontsize=10); ax.set_ylabel("iq / Imax"); ax.set_ylim(-0.2, 1.0)
axs[1].set_xlabel("time after q-axis step [ms]"); axs[0].legend(fontsize=7.5, ncol=2, loc="upper right")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "S0_same_gain_responses.png"), dpi=140); plt.close(fig)
S0 = pd.DataFrame(rows); S0.to_csv(os.path.join(TAB, "S0_responses.csv"), index=False)

# ---------------- S2 / S3
H2 = pd.read_csv(os.path.join(OUT, "tables", "H2_summary.csv")); H3 = pd.read_csv(os.path.join(OUT, "tables", "H3_summary.csv"))
BS = pd.read_csv(os.path.join(OUT, "tables", "H3_baselines_summary.csv")).set_index("method")
SEL = [("IND", "Independent GP (new motor data only)", "#8a939c", "o"),
       ("TR-raw", "Transfer GP, raw gains", "#e9a03b", "s"),
       ("TR-M5+Pi", "Transfer GP, Ts-normalised (proposed)", "#1f5aa6", "D")]
def axfmt(ax):
    ax.set_xscale("log"); ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticks([2, 5, 10, 20, 50]); ax.set_xticklabels(["0", "5", "10", "20", "50"]); ax.set_xlabel("simulations on the new motor (N)")
fig, ax = plt.subplots(figsize=(6.4, 3.9))
for k, lab, c, mk in SEL:
    d = H2[H2.model == k].sort_values("N"); ax.plot(d.N.replace(0, 2), d.rmse_logF_mean, marker=mk, color=c, lw=2, label=lab)
axfmt(ax); ax.set_ylabel("prediction error on new motor\n(RMSE of log10 objective, ↓)"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "S2_H2.png"), dpi=140); plt.close(fig)
fig, ax = plt.subplots(figsize=(6.4, 3.9))
for k, lab, c, mk in SEL:
    d = H3[H3.model == k].sort_values("N"); ax.plot(d.N.replace(0, 2), d["median"], marker=mk, color=c, lw=2, label=lab)
ax.axhline(BS.loc["B1-raw", "median"], color="k", ls=":", lw=1.2, label="copy an old motor's best gains")
ax.axhline(BS.loc["B2-tech-opt", "median"], color="k", ls="-.", lw=1.2, label="textbook rule (Kp = L/3Ts, Ki = Kp·R/L)")
axfmt(ax); ax.set_yscale("log"); ax.yaxis.set_minor_locator(NullLocator())
ax.set_yticks([5, 10, 20, 50, 100, 200]); ax.set_yticklabels(["5", "10", "20", "50", "100", "200"])
ax.set_ylabel("performance loss vs best known gains [%]\n(median over motors × repeats, ↓)"); ax.legend(fontsize=7.5)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "S3_H3.png"), dpi=140); plt.close(fig)
print(S0.pivot(index="motor", columns="case", values="iae_q").round(4))
