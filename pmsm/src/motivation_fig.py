"""Problem-definition figure: physical characteristics move the objective landscape and the optimal gain x*.
(a) q-axis objective landscapes in raw gains for three motors, x* marked;
(b) optimal raw gains of all 6 motors vs Lq (Kp*) and Rs (Ki*);
(c) loss when one motor's optimal raw gains are copied to another motor.
Usage: python -I src/motivation_fig.py <motors.json> <outputs_dir> <sim_dir>"""
import sys, os, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import Motor

MJ, OUT, SIM = sys.argv[1:4]
FIG = os.path.join(OUT, "figs_motivation"); TAB = os.path.join(OUT, "tables_motivation"); os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
motors = [Motor(**d) for d in json.load(open(MJ))]; M = {m.name: m for m in motors}; names = [m.name for m in motors]
COL = dict(zip(names, ["#1f5aa6", "#d1495b", "#2a9d8f", "#e9a03b", "#6c4ab6", "#5b6770"]))
B = pd.read_csv(os.path.join(SIM, "designB_step_s0.5.csv")); B["obj_q"] = B.iae_q.fillna(1).clip(upper=1)
A = pd.read_csv(os.path.join(SIM, "designA_step_s0.5.csv"))
A["F"] = np.maximum(A.iae_d.fillna(1).clip(upper=1), A.iae_q.fillna(1).clip(upper=1))
BS = pd.read_csv(os.path.join(OUT, "h23", "h3_baselines.csv"))
S = {}

fig = plt.figure(figsize=(13, 7.4))
gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05], hspace=0.45, wspace=0.32)
# (a) landscapes, three contrasting motors, same raw axes
show = ["BLY171D", "McMaster12kW", "Prius2004"]
R = B[B.space == "raw"]
for j, n in enumerate(show):
    ax = fig.add_subplot(gs[0, j]); d = R[R.motor == n]
    Z = d.pivot(index="iy", columns="ix", values="obj_q").values; X = np.sort(d.lx.unique()); Y = np.sort(d.ly.unique())
    cs = ax.contourf(X, Y, np.log10(Z), levels=np.linspace(np.log10(R.obj_q.min()), 0, 14), cmap="viridis_r")
    for m in show:  # every motor's optimum, to show the shift
        dm = R[R.motor == m]; k = dm.obj_q.idxmin()
        ax.plot(dm.loc[k, "lx"], dm.loc[k, "ly"], marker="*" if m == n else "o", ms=13 if m == n else 6,
                color="red" if m == n else "white", mec="k", mew=.6)
    m = M[n]
    ax.set_title(f"{n}\nR={m.rs:g} Ω, Lq={m.lq*1e3:g} mH, ψ={m.psi*1e3:g} mWb", fontsize=9)
    ax.set_xlabel("log10 Kp_q [V/A]"); ax.set_ylabel("log10 Ki_q [V/(A·s)]" if j == 0 else "")
cb = fig.colorbar(cs, ax=fig.axes[:3], shrink=.85, pad=.01); cb.set_label("log10 IAE_q (lower = better)")
fig.text(0.01, 0.97, "(a) objective landscape and optimum x* (red star) move with the motor; white dots = the other two motors' optima", fontsize=10, weight="bold")

# (b) optimal raw gains vs physics
best = A.loc[A.groupby("motor").F.idxmin()].set_index("motor").reindex(names)
best["Lq_mH"] = [M[n].lq * 1e3 for n in names]; best["Rs"] = [M[n].rs for n in names]; best["tau_ms"] = [M[n].tau_q * 1e3 for n in names]
best[["Lq_mH", "Rs", "tau_ms", "Kp_q", "Ki_q", "Kp_d", "Ki_d", "F"]].to_csv(os.path.join(TAB, "optimal_raw_gains.csv"))
ax1 = fig.add_subplot(gs[1, 0]); ax2 = fig.add_subplot(gs[1, 1])
for n in names:
    ax1.scatter(best.loc[n, "Lq_mH"], best.loc[n, "Kp_q"], s=60, color=COL[n], label=n)
    ax2.scatter(best.loc[n, "Rs"], best.loc[n, "Ki_q"], s=60, color=COL[n])
for ax, xl, yl in [(ax1, "Lq [mH]", "optimal Kp_q* [V/A]"), (ax2, "Rs [Ω]", "optimal Ki_q* [V/(A·s)]")]:
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel(xl); ax.set_ylabel(yl)
    from matplotlib.ticker import NullFormatter
    ax.xaxis.set_minor_formatter(NullFormatter()); ax.yaxis.set_minor_formatter(NullFormatter())
ax1.legend(fontsize=7.5, loc="upper left")
S["Kp_ratio"] = float(best.Kp_q.max() / best.Kp_q.min()); S["Ki_ratio"] = float(best.Ki_q.max() / best.Ki_q.min())
S["corr_logL_logKp"] = float(np.corrcoef(np.log(best.Lq_mH), np.log(best.Kp_q))[0, 1])
S["corr_logR_logKi"] = float(np.corrcoef(np.log(best.Rs), np.log(best.Ki_q))[0, 1])
ax1.set_title(f"(b) Kp* spans {S['Kp_ratio']:.0f}×, follows L (r = {S['corr_logL_logKp']:.2f}, log)", fontsize=9.5, loc="left", weight="bold")
ax2.set_title(f"Ki* spans {S['Ki_ratio']:.0f}× (r with R = {S['corr_logR_logKi']:.2f}, log)", fontsize=9.5, loc="left", weight="bold")

# (c) copy one motor's optimal raw gains to another
C = BS[BS.method == "B1-raw"].pivot_table(index="source", columns="target", values="regret_pct").reindex(index=names, columns=names)
C.round(1).to_csv(os.path.join(TAB, "copy_regret_matrix.csv"))
off = C.values[~np.isnan(C.values)]
S["copy_regret_median"] = float(np.median(off)); S["copy_share_gt50"] = float(100 * (off > 50).mean()); S["copy_regret_max"] = float(off.max())
ax3 = fig.add_subplot(gs[1, 2])
im = ax3.imshow(np.log10(np.clip(C.values, 1, None)), cmap="RdYlGn_r", vmin=0, vmax=3.3)
ax3.set_xticks(range(len(names))); ax3.set_xticklabels(names, rotation=40, ha="right", fontsize=7.5)
ax3.set_yticks(range(len(names))); ax3.set_yticklabels(names, fontsize=7.5)
for i in range(len(names)):
    for j in range(len(names)):
        v = C.values[i, j]; ax3.text(j, i, "—" if np.isnan(v) else f"{v:.0f}", ha="center", va="center", fontsize=7)
ax3.set_xlabel("applied to (new motor)"); ax3.set_ylabel("optimal gains taken from")
ax3.set_title(f"(c) loss of copying x* [%], median {S['copy_regret_median']:.0f}%", fontsize=9.5, loc="left", weight="bold")
fig.savefig(os.path.join(FIG, "P1_motivation.png"), dpi=140, bbox_inches="tight"); plt.close(fig)
json.dump(S, open(os.path.join(OUT, "summary_motivation.json"), "w"), indent=1)
print(json.dumps(S, indent=1)); print(C.round(0))
