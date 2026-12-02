"""Per new-motor version of the residual-similarity analysis (each motor family held out in turn).
Left (2x3): correlation of residual patterns (200 shared gain points) between a case of the new motor and each case of the
            OTHER families vs distance in s.  Right: residual error when borrowing -- r = 0 (physics only) /
            mean residual of the other families / shared GP g(kappa, s) trained on the other families (LOFO).
Usage: python -I src/residual_transfer_per_motor.py <motors.json> <sim_real_dir> <outputs_dir>"""
import os, sys, json, warnings
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import Motor
from dimless_model import pi_groups, simulate
from exp_structures import gp_full, Sc, feats_s

warnings.filterwarnings("ignore")
MJ, SIM, OUT = sys.argv[1:4]
plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
MDS = json.load(open(MJ)); M = {d["name"]: Motor(**d) for d in MDS}; FAM = [d["name"] for d in MDS]
COL = dict(zip(FAM, ["#1f5aa6", "#e9a03b", "#2a9d8f", "#c0504d", "#7b5ea7", "#6b7b8c"]))
ZC = ["z_kpd", "z_kid", "z_kpq", "z_kiq"]
D = pd.read_csv(os.path.join(SIM, "real_conditions.csv"))
L = D[D.kind == "lhs"].sort_values(["real", "speed", "udc", "idx"]).reset_index(drop=True)
CASES = L[["real", "motor", "speed", "udc"]].drop_duplicates().reset_index(drop=True)
Z200 = L[(L.real == CASES.real[0]) & (L.speed == CASES.speed[0]) & (L.udc == CASES.udc[0])][ZC].values


def case_resid(c):
    T = L[(L.real == c.real) & (L.speed == c.speed) & (L.udc == c.udc)]
    ph = np.log10(np.column_stack(simulate(pi_groups(M[c.motor], c.speed, c.udc), Z200)))
    y = np.log10(T[["obj_d", "obj_q"]].values)
    return y, ph


def worker(fam):
    Dl = D[D.kind == "lhs"]
    src = Dl[Dl.motor != fam].groupby(["real", "speed", "udc"]).sample(n=10, random_state=1).reset_index(drop=True)
    Zs = src[ZC].values; Ss = np.vstack([feats_s(M[r.motor], r.speed, r.udc)[0] for r in src.itertuples()])
    PHs = np.zeros((len(src), 2))
    for (mo, sp, uf), idx in src.groupby(["motor", "speed", "udc"]).indices.items():
        PHs[idx] = np.log10(np.column_stack(simulate(pi_groups(M[mo], sp, uf), Zs[idx])))
    X = np.hstack([Zs, Ss]); sc = Sc(X); Rs = np.log10(src[["obj_d", "obj_q"]].values) - PHs
    G = [gp_full(sc(X), Rs[:, a]) for a in range(2)]
    out = {}
    for c in CASES[CASES.motor == fam].itertuples():
        y, ph = case_resid(c); s_vec = feats_s(M[fam], c.speed, c.udc)[0]
        g = np.column_stack([G[a].predict(sc(np.hstack([Z200, np.tile(s_vec, (200, 1))]))) for a in range(2)])
        out[(c.real, c.speed, c.udc)] = (y.max(1) - ph.max(1), y.max(1) - (ph + g).max(1))
    return out


if __name__ == "__main__":
    with Pool(6) as pool:
        RES = {}; [RES.update(o) for o in pool.map(worker, FAM)]
    keys = [(c.real, c.speed, c.udc) for c in CASES.itertuples()]; fam = np.array([k[0].split("#")[0] for k in keys])
    Rm = np.vstack([RES[k][0] for k in keys]); Rg = np.vstack([RES[k][1] for k in keys])
    Sv = np.vstack([feats_s(M[c.motor], c.speed, c.udc)[0] for c in CASES.itertuples()]); Sv = (Sv - Sv.mean(0)) / (Sv.std(0) + 1e-9)
    C = np.corrcoef(Rm); Dm = np.linalg.norm(Sv[:, None] - Sv[None], axis=2)
    rows, bars = [], []
    fig, axs = plt.subplots(2, 3, figsize=(15, 8), sharex=True, sharey=True)
    for ax, f in zip(axs.ravel(), FAM):
        I = np.where(fam == f)[0]; Jx = np.where(fam != f)[0]
        dd = Dm[np.ix_(I, Jx)].ravel(); cc = C[np.ix_(I, Jx)].ravel(); other = np.tile(fam[Jx], len(I))
        for g2 in FAM:
            if g2 == f: continue
            mk = other == g2; ax.scatter(dd[mk], cc[mk], s=4, alpha=.25, color=COL[g2], label=g2)
        bb = np.quantile(dd, np.linspace(0, 1, 9)); mid = (bb[1:] + bb[:-1]) / 2
        mb = [np.median(cc[(dd >= bb[i]) & (dd <= bb[i + 1])]) for i in range(8)]
        ax.plot(mid, mb, "k-o", ms=4, lw=2); rho = spearmanr(dd, cc)[0]
        near = np.median(cc[dd <= np.quantile(dd, .1)]); far = np.median(cc[dd >= np.quantile(dd, .9)])
        ax.set_title(f"new motor: {f}\nnearest 10%: {near:.2f}   farthest 10%: {far:.2f}   (rank corr {rho:.2f})", fontsize=9)
        ax.axhline(0, color="#999", lw=.6); ax.legend(fontsize=6.5, markerscale=3, loc="lower left")
        # borrowing errors for this motor
        e0 = np.median([np.sqrt(np.mean(Rm[i] ** 2)) for i in I])
        em = np.median([np.sqrt(np.mean((Rm[i] - Rm[Jx].mean(0)) ** 2)) for i in I])
        eg = np.median([np.sqrt(np.mean(Rg[i] ** 2)) for i in I])
        dist_near = {g2: float(np.median(Dm[np.ix_(I, np.where(fam == g2)[0])])) for g2 in FAM if g2 != f}
        rows.append(dict(motor=f, corr_near10=near, corr_far10=far, rank_corr=rho, rmse_zero=e0, rmse_mean=em, rmse_g=eg,
                         gain_g_vs_mean_pct=100 * (1 - eg / em), nearest_other=min(dist_near, key=dist_near.get), nearest_dist=min(dist_near.values())))
    for ax in axs[1]: ax.set_xlabel("distance in s to a case of another motor family")
    for ax in axs[:, 0]: ax.set_ylabel("correlation of residual patterns\n(200 shared gain points)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "figs_eda2", "T5m_similarity_per_motor.png"), dpi=130); plt.close(fig)
    T = pd.DataFrame(rows); T.round(4).to_csv(os.path.join(OUT, "tables_eda2", "T5m_per_motor.csv"), index=False)
    fig, ax = plt.subplots(figsize=(12, 3.9)); x = np.arange(len(FAM)); w = .27
    for i, (col, lab, c) in enumerate([("rmse_zero", "assume r = 0 (physics only)", "#bbb"), ("rmse_mean", "average r of other motors", "#9ecae1"),
                                       ("rmse_g", "shared GP g(κ, s) from other motors", "#1f5aa6")]):
        ax.bar(x + (i - 1) * w, T[col], w, color=c, label=lab)
        for k, v in enumerate(T[col]): ax.text(x[k] + (i - 1) * w, v, f"{v:.3f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels([f"new: {r.motor}\nnearest {r.nearest_other.replace('McMaster12kW', 'McMaster')} ({r.nearest_dist:.1f})\ng vs mean: {r.gain_g_vs_mean_pct:+.0f}%" for r in T.itertuples()], fontsize=8)
    ax.set_ylabel("error in residual (RMSE, ↓)"); ax.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.15))
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "figs_eda2", "T5m_borrow_per_motor.png"), dpi=140); plt.close(fig)
    json.dump(T.round(4).to_dict(orient="records"), open(os.path.join(OUT, "summary_t5m.json"), "w"), indent=1)
    print(T.round(3).to_string())
