"""Pilot EDA: figures (outputs/figs/*.png) + statistics tables (outputs/tables/*.csv) + summary JSON.
Usage: python -I src/eda.py <motors.json> <sim_dir> <out_dir> [--ref step --speed 0.5]
Every number used in the HTML report is written to <out_dir>/summary.json or a table CSV by this script.
"""
import sys, os, json, argparse, itertools, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from SALib.sample import sobol as sobol_sample
from SALib.analyze import sobol

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import Motor, make_env, run_episode, metrics
from normalize import from_raw, to_raw, SPACES

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("motors"); ap.add_argument("sim"); ap.add_argument("out")
ap.add_argument("--ref", default="step"); ap.add_argument("--speed", type=float, default=0.5)
ap.add_argument("--Ts", type=float, default=1e-4)
a = ap.parse_args()
FIG = os.path.join(a.out, "figs"); TAB = os.path.join(a.out, "tables")
os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
Ts = a.Ts
motors = [Motor(**d) for d in json.load(open(a.motors))]
M = {m.name: m for m in motors}
names = [m.name for m in motors]
COL = dict(zip(names, ["#1f5aa6", "#d1495b", "#2a9d8f", "#e9a03b", "#6c4ab6", "#5b6770", "#8c564b"]))
SPACE_LABEL = {"raw": "M1 raw  (Kp, Ki)", "M3": "M3 bandwidth  (Kp/(L·ωb), Ki/(R·ωb))",
               "M4": "M4 continuous  (Kp/R, Ki·L/R²)", "M5": "M5 discrete  (Kp·Ts/L, Ki·Ts²/L)"}
AXLAB = {"raw": ("log10 Kp_q [V/A]", "log10 Ki_q [V/(A·s)]"), "M3": ("log10 Kp/(Lq·ωb)", "log10 Ki/(Rs·ωb)"),
         "M4": ("log10 a = Kp/Rs", "log10 b = Ki·Lq/Rs²"), "M5": ("log10 κp = Kp·Ts/Lq", "log10 κi = Ki·Ts²/Lq")}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 110})
S = {}  # summary numbers
CAP = 1.0  # objective assigned to diverged runs (time-averaged |e|/Imax)

A = pd.read_csv(os.path.join(a.sim, f"designA_{a.ref}_s{a.speed}.csv"))
B = pd.read_csv(os.path.join(a.sim, f"designB_{a.ref}_s{a.speed}.csv"))
for D in (A, B):
    for ax in "dq":
        D[f"obj_{ax}"] = D[f"iae_{ax}"].fillna(CAP).clip(upper=CAP)
    D["obj_mm"] = np.maximum(D.obj_d, D.obj_q)


def save(fig, name):
    fig.tight_layout(); fig.savefig(os.path.join(FIG, name), dpi=130); plt.close(fig)


# ---------------------------------------------------------------- T1 / F1 motor overview
rows = []
for m in motors:
    om = a.speed * m.n_nom * np.pi / 30; we = m.p * om
    rows.append(dict(motor=m.name, p=m.p, Rs_ohm=m.rs, Ld_mH=m.ld * 1e3, Lq_mH=m.lq * 1e3, psi_mWb=m.psi * 1e3,
                     Imax_A=m.i_max, Udc_V=m.u_dc, n_nom_rpm=m.n_nom,
                     tau_d_ms=m.tau_d * 1e3, tau_q_ms=m.tau_q * 1e3, Ts_over_tau_q=Ts / m.tau_q,
                     saliency_Lq_Ld=m.lq / m.ld, we_tau_q=we * m.tau_q,
                     emf_over_umax=we * m.psi / (m.u_dc / 2),
                     step_volt_margin=(m.u_dc / 2 - we * m.psi) / (m.lq * 0.5 * m.i_max / Ts),
                     source=m.source))
T1 = pd.DataFrame(rows); T1.to_csv(os.path.join(TAB, "T1_motors.csv"), index=False)
fig, axs = plt.subplots(1, 4, figsize=(13, 3.2))
for axx, col, lab, lg in zip(axs, ["tau_q_ms", "Ts_over_tau_q", "saliency_Lq_Ld", "emf_over_umax"],
                             ["τq = Lq/Rs [ms]", "Ts/τq", "saliency Lq/Ld", "back-EMF / (Udc/2) at test speed"],
                             [True, True, False, False]):
    axx.bar(T1.motor, T1[col], color=[COL[n] for n in T1.motor])
    if lg: axx.set_yscale("log")
    axx.set_title(lab); axx.tick_params(axis="x", rotation=35)
save(fig, "F01_motor_overview.png")

# ---------------------------------------------------------------- F2 example time series
fig, axs = plt.subplots(len(motors), 3, figsize=(13, 2.3 * len(motors)), sharex=True)
ex_rows = []
for i, m in enumerate(motors):
    om = a.speed * m.n_nom * np.pi / 30; env = make_env(m, om, Ts)
    for j, kp in enumerate([0.02, 0.1, 0.5]):
        g = (kp * m.ld / Ts, kp * m.rs / Ts, kp * m.lq / Ts, kp * m.rs / Ts)  # PI zero cancels plant pole
        ep = run_episode(m, g, om, ref=a.ref, tau=Ts, env=env); r = metrics(ep, m, tau=Ts)
        ex_rows.append(dict(motor=m.name, kappa_p=kp, **{k: r[k] for k in ["iae_d", "iae_q", "overshoot_q", "settle_q", "sat_ratio", "diverged"]}))
        ax = axs[i, j]; t = ep["t"] * 1e3
        ax.plot(t, ep["idr"] / m.i_max, "k--", lw=0.8); ax.plot(t, ep["id"] / m.i_max, color="#1f5aa6", lw=1, label="id")
        ax.plot(t, ep["iqr"] / m.i_max, "k:", lw=0.8); ax.plot(t, ep["iq"] / m.i_max, color="#d1495b", lw=1, label="iq")
        ax.set_title(f"{m.name}  κp={kp}  IAE d/q={r['iae_d']:.3f}/{r['iae_q']:.3f}", fontsize=8)
        if j == 0: ax.set_ylabel("i / Imax")
        if i == len(motors) - 1: ax.set_xlabel("t [ms]")
axs[0, 0].legend(fontsize=7)
save(fig, "F02_timeseries_examples.png")
pd.DataFrame(ex_rows).to_csv(os.path.join(TAB, "T2_timeseries_examples.csv"), index=False)

# ---------------------------------------------------------------- F3 / T3 metric sensitivity to gains (Peak check)
mets = ["peak", "p99", "rmse", "iae"]
rows = []
for m in names:
    d = A[(A.motor == m) & (~A.diverged)]
    for ax in "dq":
        for k in mets:
            v = d[f"{k}_{ax}"].dropna()
            rows.append(dict(motor=m, axis=ax, metric=k, n=len(v), mean=v.mean(), std=v.std(), cv=v.std() / v.mean(),
                             q05=v.quantile(.05), q50=v.median(), q95=v.quantile(.95), ratio_q95_q05=v.quantile(.95) / v.quantile(.05)))
T3 = pd.DataFrame(rows); T3.to_csv(os.path.join(TAB, "T3_metric_sensitivity.csv"), index=False)
fig, axs = plt.subplots(2, 4, figsize=(13, 5.5))
for r_, ax in enumerate("dq"):
    for c, k in enumerate(mets):
        axx = axs[r_, c]
        data = [A[(A.motor == m) & (~A.diverged)][f"{k}_{ax}"].dropna() for m in names]
        bp = axx.boxplot(data, patch_artist=True, showfliers=False)
        for patch, m in zip(bp["boxes"], names): patch.set_facecolor(COL[m]); patch.set_alpha(.6)
        axx.set_xticks(range(1, len(names) + 1)); axx.set_xticklabels(names, rotation=35, fontsize=7)
        axx.set_title(f"{k.upper()} error, {ax}-axis"); axx.set_yscale("log")
save(fig, "F03_metric_sensitivity_boxplots.png")
pk = T3[T3.metric == "peak"]
S["peak_cv_max"] = float(pk.cv.max()); S["iae_cv_min"] = float(T3[T3.metric == "iae"].cv.min())

# ---------------------------------------------------------------- F4 / T4 objective distributions
rows = []
fig, axs = plt.subplots(1, 3, figsize=(13, 3.4))
for m in names:
    d = A[A.motor == m]
    for c, key in enumerate(["obj_d", "obj_q", "obj_mm"]):
        v = np.log10(d[key]); axs[c].hist(v, bins=30, histtype="step", lw=1.6, color=COL[m], label=m, density=True)
    rows.append(dict(motor=m, n=len(d), diverged_pct=100 * d.diverged.mean(), sat_ratio_mean=d.sat_ratio.mean(),
                     iae_d_min=d.obj_d.min(), iae_d_median=d.obj_d.median(), iae_q_min=d.obj_q.min(),
                     iae_q_median=d.obj_q.median(), minimax_min=d.obj_mm.min(), minimax_median=d.obj_mm.median()))
for c, lab in enumerate(["log10 IAE_d / Imax", "log10 IAE_q / Imax", "log10 max(IAE_d, IAE_q)"]):
    axs[c].set_xlabel(lab); axs[c].set_ylabel("density")
axs[0].legend(fontsize=7)
save(fig, "F04_objective_distributions.png")
T4 = pd.DataFrame(rows); T4.to_csv(os.path.join(TAB, "T4_objective_stats.csv"), index=False)
S["diverged_pct_by_motor"] = dict(zip(T4.motor, T4.diverged_pct.round(1)))

# ---------------------------------------------------------------- F5 contours (design B)
fig, axs = plt.subplots(len(SPACES), len(names), figsize=(2.7 * len(names), 2.9 * len(SPACES)), squeeze=False)
vmin, vmax = np.log10(B.obj_q.min()), 0.0
for r_, sp in enumerate(SPACES):
    for c, m in enumerate(names):
        d = B[(B.motor == m) & (B.space == sp)]
        Z = d.pivot(index="iy", columns="ix", values="obj_q").values
        X = np.sort(d.lx.unique()); Y = np.sort(d.ly.unique())
        axx = axs[r_, c]
        cs = axx.contourf(X, Y, np.log10(Z), levels=np.linspace(vmin, vmax, 15), cmap="viridis_r")
        k = d.obj_q.idxmin(); axx.plot(d.loc[k, "lx"], d.loc[k, "ly"], "r*", ms=9)
        if r_ == 0: axx.set_title(m)
        if c == 0: axx.set_ylabel(f"{sp}\n{AXLAB[sp][1]}", fontsize=7)
        if r_ == len(SPACES) - 1 or True: axx.set_xlabel(AXLAB[sp][0], fontsize=7)
fig.colorbar(cs, ax=axs, shrink=0.6, label="log10 IAE_q / Imax")
fig.savefig(os.path.join(FIG, "F05_contours_by_space.png"), dpi=120, bbox_inches="tight"); plt.close(fig)

# ---------------------------------------------------------------- F6 / T5 optimum spread per space, F7 similarity
opt_rows, sim_rows = [], []
fig6, axs6 = plt.subplots(1, len(SPACES), figsize=(3.3 * len(SPACES), 3.2))
for c, sp in enumerate(SPACES):
    grids = {}
    for m in names:
        d = B[(B.motor == m) & (B.space == sp)].sort_values(["ix", "iy"])
        k = d.obj_q.idxmin()
        opt_rows.append(dict(space=sp, motor=m, lx_opt=d.loc[k, "lx"], ly_opt=d.loc[k, "ly"], iae_q_opt=d.loc[k, "obj_q"],
                             frac_good=(d.obj_q <= 1.2 * d.obj_q.min()).mean()))
        grids[m] = np.log10(d.obj_q.values)
        axs6[c].plot(d.loc[k, "lx"], d.loc[k, "ly"], "o", ms=9, color=COL[m], label=m)
    axs6[c].set_title(SPACE_LABEL[sp], fontsize=8); axs6[c].set_xlabel(AXLAB[sp][0], fontsize=7); axs6[c].set_ylabel(AXLAB[sp][1], fontsize=7)
    x0, x1 = B[B.space == sp].lx.min(), B[B.space == sp].lx.max(); y0, y1 = B[B.space == sp].ly.min(), B[B.space == sp].ly.max()
    axs6[c].set_xlim(x0, x1); axs6[c].set_ylim(y0, y1)
    for m1, m2 in itertools.combinations(names, 2):
        g1, g2 = grids[m1], grids[m2]
        rho = spearmanr(g1, g2).correlation
        z1 = (g1 - g1.mean()) / g1.std(); z2 = (g2 - g2.mean()) / g2.std()
        # regret of transferring m1's grid optimum to m2 (on the common grid), in log10 units
        reg = g2[np.argmin(g1)] - g2.min()
        sim_rows.append(dict(space=sp, m1=m1, m2=m2, spearman=rho, rmse_z=np.sqrt(np.mean((z1 - z2) ** 2)),
                             rmse_log=np.sqrt(np.mean((g1 - g2) ** 2)), transfer_regret_log10=reg))
axs6[0].legend(fontsize=7)
save(fig6, "F06_optimum_location_by_space.png")
T5o = pd.DataFrame(opt_rows); T5o.to_csv(os.path.join(TAB, "T5_optimum_by_space.csv"), index=False)
spread = T5o.groupby("space").agg(lx_std=("lx_opt", "std"), ly_std=("ly_opt", "std"), lx_range=("lx_opt", lambda v: v.max() - v.min()),
                                  ly_range=("ly_opt", lambda v: v.max() - v.min())).reindex(SPACES)
spread.to_csv(os.path.join(TAB, "T6_optimum_spread.csv"))
T7 = pd.DataFrame(sim_rows); T7.to_csv(os.path.join(TAB, "T7_pairwise_similarity.csv"), index=False)
T7s = T7.groupby("space")[["spearman", "rmse_z", "rmse_log", "transfer_regret_log10"]].agg(["mean", "min", "max"]).reindex(SPACES)
T7s.columns = ["_".join(c) for c in T7s.columns]; T7s.to_csv(os.path.join(TAB, "T8_similarity_summary.csv"))
S["similarity_summary"] = T7s.round(3).reset_index().to_dict(orient="records")
S["optimum_spread"] = spread.round(3).reset_index().to_dict(orient="records")

fig, axs = plt.subplots(1, len(SPACES), figsize=(3.4 * len(SPACES), 3.1))
for c, sp in enumerate(SPACES):
    Mx = np.eye(len(names))
    for _, r in T7[T7.space == sp].iterrows():
        i, j = names.index(r.m1), names.index(r.m2); Mx[i, j] = Mx[j, i] = r.spearman
    im = axs[c].imshow(Mx, vmin=-1, vmax=1, cmap="RdBu")
    axs[c].set_xticks(range(len(names))); axs[c].set_xticklabels(names, rotation=45, fontsize=7)
    axs[c].set_yticks(range(len(names))); axs[c].set_yticklabels(names, fontsize=7)
    for i in range(len(names)):
        for j in range(len(names)): axs[c].text(j, i, f"{Mx[i, j]:.2f}", ha="center", va="center", fontsize=6)
    axs[c].set_title(f"{sp}: Spearman ρ of log IAE_q", fontsize=8)
fig.colorbar(im, ax=axs, shrink=0.8)
fig.savefig(os.path.join(FIG, "F07_similarity_heatmaps.png"), dpi=120, bbox_inches="tight"); plt.close(fig)

fig, axx = plt.subplots(1, 2, figsize=(10, 3.3))
for k, (col, lab) in enumerate([("spearman", "pairwise Spearman ρ (↑ similar)"), ("transfer_regret_log10", "transfer regret, log10 IAE (↓ better)")]):
    data = [T7[T7.space == sp][col] for sp in SPACES]
    axx[k].boxplot(data, showfliers=True); axx[k].set_xticks(range(1, len(SPACES) + 1)); axx[k].set_xticklabels(SPACES)
    for i, dd in enumerate(data): axx[k].scatter(np.full(len(dd), i + 1) + np.random.default_rng(i).normal(0, .04, len(dd)), dd, s=10, c="k", alpha=.5)
    axx[k].set_title(lab)
save(fig, "F08_similarity_by_space.png")

# ---------------------------------------------------------------- F9 profile functions (design B)
fig, axs = plt.subplots(1, len(SPACES), figsize=(3.3 * len(SPACES), 3.0), sharey=True)
for c, sp in enumerate(SPACES):
    for m in names:
        d = B[(B.motor == m) & (B.space == sp)]
        prof = d.groupby("lx").obj_q.min()
        axs[c].plot(prof.index, np.log10(prof.values), "-o", ms=3, color=COL[m], label=m)
    axs[c].set_xlabel(AXLAB[sp][0], fontsize=7); axs[c].set_title(sp)
axs[0].set_ylabel("profile: min over Ki of log10 IAE_q"); axs[0].legend(fontsize=7)
save(fig, "F09_profile_functions.png")

# ---------------------------------------------------------------- F10 design A scatter: objective vs normalised Kp_q
fig, axs = plt.subplots(1, len(SPACES), figsize=(3.3 * len(SPACES), 3.0), sharey=True)
for c, sp in enumerate(SPACES):
    for m in names:
        d = A[A.motor == m]; mm = M[m]
        x, _ = from_raw(sp, d.Kp_q.values, d.Ki_q.values, mm.lq, mm.rs, Ts)
        axs[c].scatter(np.log10(x), np.log10(d.obj_q), s=6, alpha=.6, color=COL[m], label=m)
    axs[c].set_xlabel(AXLAB[sp][0], fontsize=7); axs[c].set_title(sp)
axs[0].set_ylabel("log10 IAE_q / Imax"); axs[0].legend(fontsize=7, markerscale=2)
save(fig, "F10_designA_scatter_by_space.png")

# ---------------------------------------------------------------- F11 / T9 Sobol indices (RF surrogate, design A, M5 coords)
rows = []
prob = dict(num_vars=4, names=["log κp_d", "log κi_d", "log κp_q", "log κi_q"],
            bounds=[[-2, 0], [-5, -1], [-2, 0], [-5, -1]])
X0 = sobol_sample.sample(prob, 1024, calc_second_order=False, seed=1)
for m in names:
    d = A[A.motor == m]; mm = M[m]
    X = np.column_stack([np.log10(d.Kp_d * Ts / mm.ld), np.log10(d.Ki_d * Ts**2 / mm.ld),
                         np.log10(d.Kp_q * Ts / mm.lq), np.log10(d.Ki_q * Ts**2 / mm.lq)])
    for key in ["obj_d", "obj_q", "obj_mm"]:
        rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=0).fit(X, np.log10(d[key]))
        Si = sobol.analyze(prob, rf.predict(X0), calc_second_order=False, seed=1)
        for nm, s1, st in zip(prob["names"], Si["S1"], Si["ST"]):
            rows.append(dict(motor=m, objective=key, var=nm, S1=s1, ST=st, rf_oob_like_r2=rf.score(X, np.log10(d[key]))))
T9 = pd.DataFrame(rows); T9.to_csv(os.path.join(TAB, "T9_sobol.csv"), index=False)
fig, axs = plt.subplots(1, 3, figsize=(13, 3.3), sharey=True)
w = 0.8 / len(names)
for c, key in enumerate(["obj_d", "obj_q", "obj_mm"]):
    for i, m in enumerate(names):
        d = T9[(T9.motor == m) & (T9.objective == key)]
        axs[c].bar(np.arange(4) + i * w, d.ST, w, color=COL[m], label=m)
    axs[c].set_xticks(np.arange(4) + 0.4 - w / 2); axs[c].set_xticklabels(prob["names"], fontsize=7)
    axs[c].set_title(f"Sobol total index S_T — {key}")
axs[0].legend(fontsize=7)
save(fig, "F11_sobol_total.png")

# ---------------------------------------------------------------- F12 / T10 Pareto fronts (design A)
def pareto(df):
    v = df[["obj_d", "obj_q"]].values; keep = np.ones(len(v), bool)
    for i in range(len(v)):
        if keep[i]:
            dom = np.all(v <= v[i], axis=1) & np.any(v < v[i], axis=1)
            if dom.any(): keep[i] = False
    return df[keep].sort_values("obj_d")
rows = []
fig, axx = plt.subplots(figsize=(6, 4.3))
for m in names:
    d = A[A.motor == m]; P = pareto(d)
    axx.scatter(d.obj_d, d.obj_q, s=5, alpha=.25, color=COL[m])
    axx.plot(P.obj_d, P.obj_q, "-o", ms=3, color=COL[m], label=f"{m} ({len(P)} pts)")
    rows.append(dict(motor=m, n_pareto=len(P), best_d=d.obj_d.min(), best_q=d.obj_q.min(), best_minimax=d.obj_mm.min(),
                     corr_d_q_spearman=spearmanr(d.obj_d, d.obj_q).correlation))
axx.set_xscale("log"); axx.set_yscale("log"); axx.set_xlabel("IAE_d / Imax"); axx.set_ylabel("IAE_q / Imax"); axx.legend(fontsize=7)
save(fig, "F12_pareto_dq.png")
T10 = pd.DataFrame(rows); T10.to_csv(os.path.join(TAB, "T10_pareto.csv"), index=False)

# ---------------------------------------------------------------- F13 / T11 physics vs optimal gains (design A best minimax)
rows = []
for m in names:
    d = A[A.motor == m]; k = d.obj_mm.idxmin(); mm = M[m]
    rows.append(dict(motor=m, tau_q_ms=mm.tau_q * 1e3, Lq_mH=mm.lq * 1e3, Rs_ohm=mm.rs,
                     Kp_q_opt=d.loc[k, "Kp_q"], Ki_q_opt=d.loc[k, "Ki_q"], Kp_d_opt=d.loc[k, "Kp_d"], Ki_d_opt=d.loc[k, "Ki_d"],
                     kp_q_M5=d.loc[k, "Kp_q"] * Ts / mm.lq, a_q_M4=d.loc[k, "Kp_q"] / mm.rs,
                     zero_over_pole_q=(d.loc[k, "Ki_q"] / d.loc[k, "Kp_q"]) / (mm.rs / mm.lq), minimax=d.loc[k, "obj_mm"]))
T11 = pd.DataFrame(rows); T11.to_csv(os.path.join(TAB, "T11_physics_vs_optimum.csv"), index=False)
fig, axs = plt.subplots(1, 3, figsize=(12, 3.3))
for m in names:
    r = T11[T11.motor == m].iloc[0]
    axs[0].scatter(r.Lq_mH, r.Kp_q_opt, s=50, color=COL[m], label=m)
    axs[1].scatter(r.tau_q_ms, r.a_q_M4, s=50, color=COL[m]); axs[2].scatter(r.tau_q_ms, r.kp_q_M5, s=50, color=COL[m])
for axx, (xl, yl) in zip(axs, [("Lq [mH]", "best Kp_q [V/A]"), ("τq [ms]", "best a_q = Kp/Rs (M4)"), ("τq [ms]", "best κp_q = Kp·Ts/Lq (M5)")]):
    axx.set_xscale("log"); axx.set_yscale("log"); axx.set_xlabel(xl); axx.set_ylabel(yl)
axs[0].legend(fontsize=7)
save(fig, "F13_physics_vs_optimal_gain.png")
S["corr_log_tau_vs_log_aM4"] = float(np.corrcoef(np.log(T11.tau_q_ms), np.log(T11.a_q_M4))[0, 1])
S["corr_log_tau_vs_log_kpM5"] = float(np.corrcoef(np.log(T11.tau_q_ms), np.log(T11.kp_q_M5))[0, 1])
S["corr_log_L_vs_log_Kp_raw"] = float(np.corrcoef(np.log(T11.Lq_mH), np.log(T11.Kp_q_opt))[0, 1])


# ---------------------------------------------------------------- F15 non-ideal groups that normalisation does not remove
T1i = T1.set_index("motor"); T11i = T11.set_index("motor"); T4i = T4.set_index("motor")
fig, axs = plt.subplots(1, 2, figsize=(10, 3.5))
for m in names:
    axs[0].scatter(T1i.loc[m, "step_volt_margin"], T4i.loc[m, "iae_q_min"], s=60, color=COL[m], label=m)
    axs[1].scatter(T1i.loc[m, "tau_q_ms"] * 1e-3 / Ts, T11i.loc[m, "zero_over_pole_q"], s=60, color=COL[m])
axs[0].set_xscale("log"); axs[0].set_yscale("log")
axs[0].set_xlabel("voltage margin for q step: (Udc/2 − ωe·ψ) / (Lq·0.5·Imax/Ts)"); axs[0].set_ylabel("best IAE_q / Imax (design A)")
axs[1].set_xscale("log"); axs[1].set_yscale("log"); axs[1].axhline(1, color="k", ls=":", lw=.8)
axs[1].set_xlabel("τq / Ts"); axs[1].set_ylabel("best (Ki/Kp) / (Rs/Lq)   (1 = pole-zero cancel)")
axs[0].legend(fontsize=7)
from matplotlib.ticker import NullFormatter
for axx in axs: axx.xaxis.set_minor_formatter(NullFormatter()); axx.yaxis.set_minor_formatter(NullFormatter())
save(fig, "F15_nonideal_groups.png")
S["corr_log_voltmargin_vs_log_best_iae_q"] = float(np.corrcoef(np.log(T1.step_volt_margin), np.log(T4.iae_q_min))[0, 1])
S["corr_log_tauTs_vs_log_zero_ratio"] = float(np.corrcoef(np.log(T1.tau_q_ms), np.log(T11.zero_over_pole_q))[0, 1])

# ---------------------------------------------------------------- F14 / T12 reference-type dependence (design A)
refs = [r for r in ["step", "ramp", "dynamic"] if os.path.exists(os.path.join(a.sim, f"designA_{r}_s{a.speed}.csv"))]
if len(refs) > 1:
    R = {}
    for r in refs:
        d = pd.read_csv(os.path.join(a.sim, f"designA_{r}_s{a.speed}.csv"))
        for ax in "dq": d[f"obj_{ax}"] = d[f"iae_{ax}"].fillna(CAP).clip(upper=CAP)
        d["obj_mm"] = np.maximum(d.obj_d, d.obj_q); R[r] = d
    rows = []
    fig, axs = plt.subplots(1, len(refs) - 1, figsize=(4.2 * (len(refs) - 1), 3.6), squeeze=False)
    for c, r in enumerate(refs[1:]):
        for m in names:
            x = R["step"][R["step"].motor == m].sort_values("idx"); y = R[r][R[r].motor == m].sort_values("idx")
            axs[0, c].scatter(np.log10(x.obj_mm), np.log10(y.obj_mm), s=5, alpha=.5, color=COL[m], label=m)
            rows.append(dict(motor=m, ref=r, spearman_vs_step=spearmanr(x.obj_mm, y.obj_mm).correlation,
                             same_best_idx=int(x.obj_mm.values.argmin() == y.obj_mm.values.argmin()),
                             step_best_rank_in_ref=int((y.obj_mm.values < y.obj_mm.values[x.obj_mm.values.argmin()]).sum()) + 1))
        axs[0, c].set_xlabel("log10 minimax obj — step"); axs[0, c].set_ylabel(f"log10 minimax obj — {r}")
    axs[0, 0].legend(fontsize=7, markerscale=2)
    save(fig, "F14_reference_type_dependence.png")
    T12 = pd.DataFrame(rows); T12.to_csv(os.path.join(TAB, "T12_reference_dependence.csv"), index=False)

json.dump(S, open(os.path.join(a.out, "summary.json"), "w"), indent=1, default=float)
print(json.dumps(S, indent=1, default=float))
