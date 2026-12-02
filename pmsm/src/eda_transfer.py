"""EDA on the mismatched real plants that motivates each part of the S3 transfer structure
    F_hat = Phi(kappa; s) + g(kappa, s) + delta(kappa).
T1 optimum spread raw vs kappa   -> coordinates (kappa, s)
T2 landscape overlap raw vs kappa -> shared objective in kappa
T3 accuracy ladder Phi / +g / +delta -> what each part buys
T4 residual r = log F_real - log Phi is systematic (condition, gains, motor) -> learnable g
T5 residual similarity vs s-distance -> g takes s as input (transfer across motors)
T6 what is left (delta) : size, link to nameplate error, smoothness in kappa -> few-shot delta
T7 optimum shift real vs model -> start search at the model optimum (Q2)
Usage: python -I src/eda_transfer.py <motors.json> <sim_real_dir> <exp_s_dir> <outputs_dir>
"""
import os, sys, json, zlib, warnings
from multiprocessing import Pool
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import Motor
from dimless_model import pi_groups, simulate
from exp_structures import gp_full, gp_delta, Sc, feats_s, LO, HI, Ts

warnings.filterwarnings("ignore")
MJ, SIM, EXS, OUT = sys.argv[1:5]
FIG = os.path.join(OUT, "figs_eda2"); TAB = os.path.join(OUT, "tables_eda2"); os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
MDS = json.load(open(MJ)); M = {d["name"]: Motor(**d) for d in MDS}; FAM = [d["name"] for d in MDS]
COL = dict(zip(FAM, ["#1f5aa6", "#e9a03b", "#2a9d8f", "#c0504d", "#7b5ea7", "#6b7b8c"]))
SPC = {0.2: "#9ecae1", 0.5: "#3182bd", 0.9: "#08306b"}
D = pd.read_csv(os.path.join(SIM, "real_conditions.csv")); MIS = json.load(open(os.path.join(SIM, "real_mismatch.json")))
ZC = ["z_kpd", "z_kid", "z_kpq", "z_kiq"]
L = D[D.kind == "lhs"].sort_values(["real", "speed", "udc", "idx"]).reset_index(drop=True)
Z200 = L[L.real == L.real.iloc[0]].query("speed == 0.5 and udc == 1.0")[ZC].values   # shared LHS design
CASES = L[["real", "motor", "speed", "udc"]].drop_duplicates().reset_index(drop=True)
box = lambda Z: (Z - LO) / (HI - LO)
S = {}


def logF(df): return np.log10(np.maximum(df.obj_d, df.obj_q).values)


def worker(fam):
    """LOFO source GP on the Phi residual (same sampling as the experiments) -> g on held-out cases; delta with 10 runs."""
    Dl = D[D.kind == "lhs"]
    src = Dl[Dl.motor != fam].groupby(["real", "speed", "udc"]).sample(n=10, random_state=1).reset_index(drop=True)
    Zs = src[ZC].values; Ss = np.vstack([feats_s(M[r.motor], r.speed, r.udc)[0] for r in src.itertuples()])
    PHs = np.zeros((len(src), 2))
    for (mo, sp, uf), idx in src.groupby(["motor", "speed", "udc"]).indices.items():
        PHs[idx] = np.log10(np.column_stack(simulate(pi_groups(M[mo], sp, uf), Zs[idx])))
    ys = np.log10(src[["obj_d", "obj_q"]].values); X1 = np.hstack([Zs, Ss]); sc1 = Sc(X1)
    G = [gp_full(sc1(X1), ys[:, a] - PHs[:, a]) for a in range(2)]
    out = {}
    rng = np.random.default_rng(0); cand = LO + rng.random((2000, 4)) * (HI - LO)
    for c in CASES[CASES.motor == fam].itertuples():
        s_vec, P = feats_s(M[fam], c.speed, c.udc)
        T = L[(L.real == c.real) & (L.speed == c.speed) & (L.udc == c.udc)]
        y = np.log10(T[["obj_d", "obj_q"]].values); ph = np.log10(np.column_stack(simulate(P, Z200)))
        g = np.column_stack([G[a].predict(sc1(np.hstack([Z200, np.tile(s_vec, (200, 1))]))) for a in range(2)])
        phc = np.log10(np.column_stack(simulate(P, cand)))
        gc = np.column_stack([G[a].predict(sc1(np.hstack([cand, np.tile(s_vec, (2000, 1))]))) for a in range(2)])
        d10 = []
        for rep in range(5):
            tr = np.random.default_rng(7919 * rep + 11).permutation(200)[:10]; te = np.setdiff1d(np.arange(200), tr)
            pr = np.zeros((200, 2))
            for a in range(2):
                h, off = gp_delta(box(Z200[tr]), y[tr, a] - ph[tr, a] - g[tr, a], 1e-3); pr[:, a] = ph[:, a] + g[:, a] + off + h.predict(box(Z200))
            d10.append((te, pr))
        out[(c.real, c.speed, c.udc)] = dict(y=y, ph=ph, g=g, d10=d10, z_phi=cand[phc.max(1).argmin()], z_phig=cand[(phc + gc).max(1).argmin()])
    return out


if __name__ == "__main__":
    with Pool(6) as pool: R = {}; [R.update(o) for o in pool.map(worker, FAM)]
    key = lambda c: (c.real, c.speed, c.udc)
    # ---------- assemble per-point table
    rows = []
    for c in CASES.itertuples():
        o = R[key(c)]; F = o["y"].max(1); Fp = o["ph"].max(1); Fg = (o["ph"] + o["g"]).max(1)
        rows.append(pd.DataFrame(dict(real=c.real, motor=c.motor, speed=c.speed, udc=c.udc, idx=np.arange(200), logF=F, logPhi=Fp, logPhiG=Fg,
                                      r=F - Fp, r_after_g=F - Fg, **{k: Z200[:, i] for i, k in enumerate(ZC)})))
    P = pd.concat(rows, ignore_index=True)
    sv = {key(c): feats_s(M[c.motor], c.speed, c.udc)[0] for c in CASES.itertuples()}

    # ---------- T1 optimum spread: raw gains vs kappa (real-plant optimum = best of all evaluated points)
    opt = []
    for c in CASES.itertuples():
        A = D[(D.real == c.real) & (D.speed == c.speed) & (D.udc == c.udc)]; b = A.loc[np.maximum(A.obj_d, A.obj_q).idxmin()]; m = M[c.motor]
        opt.append(dict(real=c.real, motor=c.motor, speed=c.speed, udc=c.udc, **{k: b[k] for k in ZC},
                        Kp_d=10 ** b.z_kpd * m.ld / Ts, Ki_d=10 ** b.z_kid * m.ld / Ts**2, Kp_q=10 ** b.z_kpq * m.lq / Ts, Ki_q=10 ** b.z_kiq * m.lq / Ts**2))
    O = pd.DataFrame(opt); O.to_csv(os.path.join(TAB, "optimum_real.csv"), index=False)
    pairs = [("Kp_q", "z_kpq", "Kp (q)"), ("Ki_q", "z_kiq", "Ki (q)"), ("Kp_d", "z_kpd", "Kp (d)"), ("Ki_d", "z_kid", "Ki (d)")]
    t1 = []
    fig, ax = plt.subplots(figsize=(10, 4)); x = 0; ticks = []
    for raw, zk, lab in pairs:
        for kind, v in [("raw", np.log10(O[raw])), ("κ", O[zk])]:
            v = v - v.median(); jit = np.random.default_rng(1).uniform(-.18, .18, len(v))
            for f in FAM:
                mk = O.motor == f; ax.scatter(x + jit[mk], v[mk], s=10, color=COL[f], alpha=.7, label=f if x == 0 else None)
            spread = 10 ** (v.quantile(.95) - v.quantile(.05)); t1.append(dict(gain=lab, coord=kind, spread_p95_p5=spread))
            ax.text(x, v.max() + .15, f"×{spread:.0f}" if spread >= 10 else f"×{spread:.1f}", ha="center", fontsize=8.5, weight="bold" if kind == "κ" else None)
            ticks.append(f"{lab}\n{'raw [SI]' if kind == 'raw' else 'κ (dimensionless)'}"); x += 1
        x += .5
    ax.set_xticks([0, 1, 2.5, 3.5, 5, 6, 7.5, 8.5]); ax.set_xticklabels(ticks, fontsize=8); ax.axhline(0, color="#999", lw=.6)
    ax.set_ylabel("log10( optimum / median )"); ax.set_title("real-plant optimal gains, 162 cases (18 motors × 9 conditions); ×N = 5–95% spread", fontsize=9.5)
    ax.legend(fontsize=7.5, ncol=6, loc="lower center", bbox_to_anchor=(.5, -.42)); fig.tight_layout(); fig.savefig(os.path.join(FIG, "T1_optimum_spread.png"), dpi=140); plt.close(fig)
    T1 = pd.DataFrame(t1); T1.to_csv(os.path.join(TAB, "T1_spread.csv"), index=False); S["T1"] = T1.round(2).to_dict(orient="records")

    # ---------- T2 landscape overlap at 0.5 n, 1.0 U, mismatch set #1
    C2 = P[(P.speed == 0.5) & (P.udc == 1.0) & P.real.str.endswith("#1")]
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    bins = np.linspace(-2, 0, 9); bc = (bins[1:] + bins[:-1]) / 2
    for f in FAM:
        d = C2[C2.motor == f]; m = M[f]; raw = d.z_kpq + np.log10(m.lq / Ts)
        rb = np.linspace(raw.min(), raw.max(), 9)
        axs[0].plot((rb[1:] + rb[:-1]) / 2, d.groupby(pd.cut(raw, rb)).logF.median().values, "-o", ms=3, color=COL[f], label=f)
        axs[1].plot(bc, d.groupby(pd.cut(d.z_kpq, bins)).logF.median().values, "-o", ms=3, color=COL[f])
        axs[2].plot(bc, d.groupby(pd.cut(d.z_kpq, bins)).logPhi.median().values, "--", color=COL[f])
    axs[0].set_xlabel("log10 Kp_q  [V/A]  (raw)"); axs[1].set_xlabel("log10 κp_q = Kp_q·Ts/Lq"); axs[2].set_xlabel("log10 κp_q")
    axs[0].set_ylabel("log10 objective F (bin median)"); axs[0].set_title("real motors, raw gain axis", fontsize=9.5); axs[1].set_title("real motors, κ axis", fontsize=9.5)
    axs[2].set_title("physics model Φ (nameplate), κ axis", fontsize=9.5); axs[0].legend(fontsize=7.5)
    # overlap metric: where each motor's bin-median curve is lowest (raw vs kappa axis)
    amin_raw, amin_k = [], []
    for f in FAM:
        d = C2[C2.motor == f]; raw = d.z_kpq + np.log10(M[f].lq / Ts); rb = np.linspace(raw.min(), raw.max(), 9)
        mr = d.groupby(pd.cut(raw, rb)).logF.median().values; amin_raw.append(((rb[1:] + rb[:-1]) / 2)[np.nanargmin(mr)])
        mk = d.groupby(pd.cut(d.z_kpq, bins)).logF.median().values; amin_k.append(bc[np.nanargmin(mk)])
    S["T2"] = dict(argmin_range_raw_dec=float(np.ptp(amin_raw)), argmin_range_kappa_dec=float(np.ptp(amin_k)))
    for a, v in zip(axs[:2], [amin_raw, amin_k]): a.axvspan(min(v), max(v), color="#f2c14e", alpha=.25, lw=0)
    axs[0].text(.02, .03, f"minima spread {np.ptp(amin_raw):.1f} decades", transform=axs[0].transAxes, fontsize=8.5)
    axs[1].text(.02, .03, f"minima spread {np.ptp(amin_k):.2f} decades", transform=axs[1].transAxes, fontsize=8.5)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "T2_landscape_overlap.png"), dpi=140); plt.close(fig)
    # ---------- T3 accuracy ladder on held-out motors
    lad = []
    for c in CASES.itertuples():
        o = R[key(c)]; F = o["y"].max(1)
        for rep, (te, pr) in enumerate(o["d10"]):
            for nm, pred in [("Φ only", o["ph"].max(1)), ("Φ + g", (o["ph"] + o["g"]).max(1)), ("Φ + g + δ (10 runs)", pr.max(1))]:
                lad.append(dict(real=c.real, speed=c.speed, udc=c.udc, rep=rep, part=nm, rmse=np.sqrt(np.mean((pred[te] - F[te]) ** 2)),
                                rho=spearmanr(pred[te], F[te])[0]))
    LD = pd.DataFrame(lad); T3 = LD.groupby(["part", "speed"])[["rmse", "rho"]].median().unstack(); T3.round(3).to_csv(os.path.join(TAB, "T3_ladder.csv"))
    T3a = LD.groupby("part")[["rmse", "rho"]].median(); S["T3"] = T3a.round(3).to_dict()
    parts = ["Φ only", "Φ + g", "Φ + g + δ (10 runs)"]; pc = ["#bbb", "#6baed6", "#1f5aa6"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
    for j, (met, lab) in enumerate([("rmse", "prediction error RMSE of log10 F (↓)"), ("rho", "rank correlation with real F (↑)")]):
        for i, p in enumerate(parts):
            v = [LD[(LD.part == p) & (LD.speed == sp)][met].median() for sp in [0.2, 0.5, 0.9]]
            axs[j].bar(np.arange(3) + (i - 1) * .27, v, .27, color=pc[i], label=p)
            for k, vv in enumerate(v): axs[j].text(k + (i - 1) * .27, vv, f"{vv:.2f}", ha="center", va="bottom", fontsize=7.5)
        axs[j].set_xticks(range(3)); axs[j].set_xticklabels(["speed 0.2", "0.5", "0.9 × nominal"]); axs[j].set_ylabel(lab)
    axs[1].set_ylim(.5, 1.02); axs[0].set_ylim(0, .29); axs[0].legend(fontsize=8, ncol=3, loc="upper center"); fig.suptitle("held-out real motors (leave-one-family-out), median over 162 cases", fontsize=9.5)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "T3_ladder.png"), dpi=140); plt.close(fig)

    # ---------- T4 residual is systematic
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.8))
    cond = [(sp, uf) for sp in [0.2, 0.5, 0.9] for uf in [0.8, 1.0, 1.2]]
    axs[0].boxplot([P[(P.speed == sp) & (P.udc == uf)].r for sp, uf in cond], showfliers=False, widths=.6)
    axs[0].set_xticks(range(1, 10)); axs[0].set_xticklabels([f"{sp}n\n{uf}U" for sp, uf in cond], fontsize=7.5); axs[0].axhline(0, color="#c33", lw=.8)
    axs[0].set_ylabel("residual r = log10 F_real − log10 Φ"); axs[0].set_title("(a) by operating condition", fontsize=9.5)
    for sp in [0.2, 0.5, 0.9]:
        d = P[P.speed == sp]; b = d.groupby(pd.cut(d.z_kiq, np.linspace(-5, -1, 9))).r
        axs[1].plot(np.linspace(-4.75, -1.25, 8), b.mean().values, "-o", ms=3, color=SPC[sp], label=f"speed {sp}")
    axs[1].axhline(0, color="#c33", lw=.8); axs[1].set_xlabel("log10 κi_q"); axs[1].set_ylabel("mean residual"); axs[1].set_title("(b) along the gain axis", fontsize=9.5); axs[1].legend(fontsize=8)
    axs[2].boxplot([P[P.motor == f].r for f in FAM], showfliers=False, widths=.6); axs[2].set_xticks(range(1, 7)); axs[2].set_xticklabels([f.replace("McMaster", "McM") for f in FAM], rotation=25, fontsize=8)
    axs[2].axhline(0, color="#c33", lw=.8); axs[2].set_title("(c) by motor family", fontsize=9.5)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "T4_residual_structure.png"), dpi=140); plt.close(fig)
    # variance of r explained by condition / gains / motor (one-way eta^2)
    tot = P.r.var(); eta = {}
    for nm, g in [("condition", ["speed", "udc"]), ("motor family", ["motor"]), ("real motor (mismatch set)", ["real"]), ("gain point", ["idx"]), ("case (motor × condition)", ["real", "speed", "udc"])]:
        eta[nm] = float(P.groupby(g).r.transform("mean").var() / tot)
    S["T4"] = dict(r_mean=float(P.r.mean()), r_std=float(P.r.std()), share_of_var=eta, r_std_after_g=float(P.r_after_g.std()))
    pd.Series(eta).round(3).to_csv(os.path.join(TAB, "T4_variance_share.csv"))

    # ---------- T5 residual similarity vs distance in s
    keys = [key(c) for c in CASES.itertuples()]; Rm = np.vstack([P[(P.real == k[0]) & (P.speed == k[1]) & (P.udc == k[2])].r.values for k in keys])
    Sv = np.vstack([sv[k] for k in keys]); Sv = (Sv - Sv.mean(0)) / (Sv.std(0) + 1e-9)
    Cm = np.corrcoef(Rm); iu = np.triu_indices(len(keys), 1); dist = np.linalg.norm(Sv[:, None] - Sv[None], axis=2)[iu]; cr = Cm[iu]
    fam = np.array([k[0].split("#")[0] for k in keys]); same = (fam[:, None] == fam[None])[iu]
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 3.9), gridspec_kw=dict(width_ratios=[1.3, 1]))
    axs[0].scatter(dist[~same], cr[~same], s=3, alpha=.15, color="#999", label="different motor family")
    axs[0].scatter(dist[same], cr[same], s=3, alpha=.3, color="#1f5aa6", label="same family (other mismatch / condition)")
    bb = np.quantile(dist, np.linspace(0, 1, 13)); mid = (bb[1:] + bb[:-1]) / 2; mb = [np.median(cr[(dist >= bb[i]) & (dist < bb[i + 1])]) for i in range(12)]
    axs[0].plot(mid, mb, "k-o", ms=4, lw=2, label="binned median"); axs[0].set_xlabel("distance between cases in s-space (standardised s₁…s₆)")
    axs[0].set_ylabel("correlation of residual patterns\nover the 200 shared gain points"); axs[0].legend(fontsize=7.5, markerscale=3)
    # nearest-neighbour transfer: predict a case's residual by the nearest OTHER-family case in s
    nn_err, mean_err, zero_err = [], [], []
    for i in range(len(keys)):
        oth = np.where(fam != fam[i])[0]; dd = np.linalg.norm(Sv[oth] - Sv[i], axis=1); j = oth[dd.argmin()]
        nn_err.append(np.sqrt(np.mean((Rm[i] - Rm[j]) ** 2))); mean_err.append(np.sqrt(np.mean((Rm[i] - Rm[oth].mean(0)) ** 2))); zero_err.append(np.sqrt(np.mean(Rm[i] ** 2)))
    g_err = [np.sqrt(np.mean(P[(P.real == k[0]) & (P.speed == k[1]) & (P.udc == k[2])].r_after_g.values ** 2)) for k in keys]
    v = [np.median(zero_err), np.median(mean_err), np.median(g_err)]
    axs[1].bar(range(3), v, color=["#bbb", "#9ecae1", "#1f5aa6"]); [axs[1].text(i, vv, f"{vv:.3f}", ha="center", va="bottom", fontsize=8.5) for i, vv in enumerate(v)]
    axs[1].set_xticks(range(3)); axs[1].set_xticklabels(["assume r = 0\n(Φ only)", "average r of\nall other motors", "shared GP g(κ, s)\nfrom other motors"], fontsize=8)
    axs[1].set_ylabel("error in residual (RMSE, ↓)"); axs[1].set_title("borrowing the residual from another motor family", fontsize=9.5)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "T5_residual_similarity.png"), dpi=140); plt.close(fig)
    S["T5"] = dict(corr_near=float(mb[0]), corr_far=float(mb[-1]), spearman_dist_corr=float(spearmanr(dist, cr)[0]), rmse_zero=v[0], rmse_mean=v[1], rmse_g=v[2], rmse_nn=float(np.median(nn_err)))

    # ---------- T6 what is left: delta = r - g
    P["delta"] = P.r_after_g
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.8))
    axs[0].hist(P.r, bins=60, range=(-1, 1), alpha=.55, color="#bbb", label=f"r = F − Φ   (sd {P.r.std():.3f})")
    axs[0].hist(P.delta, bins=60, range=(-1, 1), alpha=.7, color="#1f5aa6", label=f"δ = F − Φ − g   (sd {P.delta.std():.3f})")
    axs[0].set_xlabel("log10 error"); axs[0].set_title("(a) residual before / after shared g", fontsize=9.5); axs[0].legend(fontsize=7.5)
    per = P.groupby("real").delta.agg(lambda v: np.sqrt(np.mean(v ** 2))).rename("delta_rms").reset_index()
    per["eL"] = per.real.map(lambda k: MIS[k]["eL"]); per["eR"] = per.real.map(lambda k: MIS[k]["eR"]); per["ePsi"] = per.real.map(lambda k: MIS[k]["ePsi"]); per["kq"] = per.real.map(lambda k: MIS[k]["kq"])
    per["motor"] = per.real.str.split("#").str[0]
    for f in FAM:
        d = per[per.motor == f]; axs[1].scatter(d.ePsi * 100, d.delta_rms, s=40, color=COL[f], label=f)
    rL = spearmanr(per.eL.abs(), per.delta_rms)[0]; rR = spearmanr(per.eR.abs(), per.delta_rms)[0]; rP = spearmanr(per.ePsi.abs(), per.delta_rms)[0]; rK = spearmanr(per.kq, per.delta_rms)[0]
    axs[1].set_xlabel("nameplate flux-linkage error eψ [%]"); axs[1].set_ylabel("motor-specific error δ (RMS)"); axs[1].set_title(f"(b) δ per real motor  (Spearman with |eψ|: {rP:.2f})", fontsize=9.5); axs[1].legend(fontsize=6.5, ncol=2)
    # variogram of delta within a case vs kappa distance
    rng = np.random.default_rng(3); Zb = box(Z200); vg_d, vg_r = [], []
    for k in keys[::2]:
        d = P[(P.real == k[0]) & (P.speed == k[1]) & (P.udc == k[2])]; i, j = rng.integers(0, 200, (2, 3000)); keep = i != j; i, j = i[keep], j[keep]; h = np.linalg.norm(Zb[i] - Zb[j], axis=1)
        vg_d.append(np.column_stack([h, .5 * (d.delta.values[i] - d.delta.values[j]) ** 2])); vg_r.append(.5 * (d.r.values[i] - d.r.values[j]) ** 2)
    vg = np.vstack(vg_d); vr = np.concatenate(vg_r); hb = np.linspace(0.05, 1.25, 13); hm = (hb[1:] + hb[:-1]) / 2
    sem = [np.mean(vg[(vg[:, 0] >= hb[i]) & (vg[:, 0] < hb[i + 1]), 1]) for i in range(12)]; semr = [np.mean(vr[(vg[:, 0] >= hb[i]) & (vg[:, 0] < hb[i + 1])]) for i in range(12)]
    axs[2].plot(hm, semr, "-o", ms=3, color="#999", label="r (before g)"); axs[2].plot(hm, sem, "-o", ms=3, color="#1f5aa6", label="δ (after g)")
    axs[2].set_xlabel("distance between two gain points (unit box)"); axs[2].set_ylabel("semivariance ½(δᵢ − δⱼ)²"); axs[2].set_title("(c) δ is smooth: close points have close δ", fontsize=9.5); axs[2].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "T6_delta.png"), dpi=140); plt.close(fig)
    per.round(4).to_csv(os.path.join(TAB, "T6_delta_per_real.csv"), index=False)
    S["T6"] = dict(r_sd=float(P.r.std()), delta_sd=float(P.delta.std()), var_reduction_pct=float(100 * (1 - P.delta.var() / P.r.var())),
                   spearman_abs_eL=float(rL), spearman_abs_eR=float(rR), spearman_abs_ePsi=float(rP), spearman_kq=float(rK),
                   semivar_short=float(sem[0]), semivar_long=float(np.nanmean(sem[-3:])))

    # ---------- T7 optimum shift: real optimum vs model optima
    H3 = pd.read_csv(os.path.join(EXS, "h3.csv"))
    sh = []
    for c, o in zip(CASES.itertuples(), [R[key(c)] for c in CASES.itertuples()]):
        zr = O[(O.real == c.real) & (O.speed == c.speed) & (O.udc == c.udc)][ZC].values[0]
        sh.append(dict(real=c.real, speed=c.speed, udc=c.udc, **{f"dphi_{k}": o["z_phi"][i] - zr[i] for i, k in enumerate(ZC)},
                       **{f"dphig_{k}": o["z_phig"][i] - zr[i] for i, k in enumerate(ZC)},
                       dist_phi=np.linalg.norm(o["z_phi"] - zr), dist_phig=np.linalg.norm(o["z_phig"] - zr), dist_rand=np.linalg.norm(Z200 - zr, axis=1).mean()))
    SH = pd.DataFrame(sh); SH.round(4).to_csv(os.path.join(TAB, "T7_optimum_shift.csv"), index=False)
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
    lab4 = ["Kp_d", "Ki_d", "Kp_q", "Ki_q"]
    pos = np.arange(4)
    axs[0].boxplot([SH[f"dphi_{k}"] for k in ZC], positions=pos - .18, widths=.3, showfliers=False, patch_artist=True, boxprops=dict(facecolor="#ddd"))
    axs[0].boxplot([SH[f"dphig_{k}"] for k in ZC], positions=pos + .18, widths=.3, showfliers=False, patch_artist=True, boxprops=dict(facecolor="#9ecae1"))
    axs[0].axhline(0, color="#c33", lw=.8); axs[0].set_xticks(pos); axs[0].set_xticklabels([f"κ {l}" for l in lab4]); axs[0].set_ylabel("predicted − real optimum [decades]")
    axs[0].set_title("(a) where the model optimum misses (grey Φ, blue Φ+g)", fontsize=9.5)
    for col, lab, c in [("dist_rand", "random gain point", "#ccc"), ("dist_phi", "Φ optimum", "#888"), ("dist_phig", "Φ+g optimum", "#1f5aa6")]:
        axs[1].hist(SH[col], bins=30, range=(0, 2.5), alpha=.6, color=c, label=f"{lab} (median {SH[col].median():.2f})")
    axs[1].set_xlabel("distance to the real optimum in log10 κ (4-D) [decades]"); axs[1].set_ylabel("cases"); axs[1].legend(fontsize=8)
    axs[1].set_title("(b) the model optimum lands close → search there first", fontsize=9.5)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "T7_optimum_shift.png"), dpi=140); plt.close(fig)
    S["T7"] = dict(dist_rand=float(SH.dist_rand.median()), dist_phi=float(SH.dist_phi.median()), dist_phig=float(SH.dist_phig.median()),
                   bias_phi={k: float(SH[f"dphi_{k}"].median()) for k in ZC}, bias_phig={k: float(SH[f"dphig_{k}"].median()) for k in ZC},
                   regret_phi=float(H3[H3.model == "PHI"].regret_pct.median()), regret_phig=float(H3[(H3.model == "S4") & (H3.N == 0)].regret_pct.median()))
    json.dump(S, open(os.path.join(OUT, "summary_eda2.json"), "w"), indent=1, default=float)
    print(json.dumps(S, indent=1, default=float))
