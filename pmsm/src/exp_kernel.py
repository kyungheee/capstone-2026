"""H4: does the residual GP need the physics features s?  F_hat = Phi(kappa; s) + g + delta(kappa)
  G0  : g = constant (mean source residual)            -- common correction only
  GK  : g = GP(kappa)          pooled over all source motors equally (generic kernel)
  GKS : g = GP(kappa, s)       physics kernel (= S3)
delta: GP on n random target runs (n = 0, 5, 10, 20), identical for all variants. Leave-One-Motor-family-Out.
Usage: python -I src/exp_kernel.py <motors.json> <sim_real_dir> <out_dir> [--reps 5 --per 10 --procs 6]
"""
import os, sys, json, argparse, time, zlib, warnings
from dataclasses import replace
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import Motor, metrics
from plant import Mismatch, make_real_env, run_real
from dimless_model import pi_groups, simulate
from exp_structures import gp_full, gp_delta, Sc, gains, feats_s, LO, HI, Ts

warnings.filterwarnings("ignore")
NS = [0, 5, 10, 20]; ZC = ["z_kpd", "z_kid", "z_kpq", "z_kiq"]
box = lambda Z: (Z - LO) / (HI - LO)


def worker(args):
    fam, mds, D, reps, per, ncand, ns = args
    M = {d["name"]: Motor(**d) for d in mds}
    Dl = D[D.kind == "lhs"]
    src = Dl[Dl.motor != fam].groupby(["real", "speed", "udc"]).sample(n=per, random_state=1).reset_index(drop=True)
    Zs = src[ZC].values; Ss = np.vstack([feats_s(M[r.motor], r.speed, r.udc)[0] for r in src.itertuples()])
    PHs = np.zeros((len(src), 2))
    for (mo, sp, uf), idx in src.groupby(["motor", "speed", "udc"]).indices.items():
        PHs[idx] = np.log10(np.column_stack(simulate(pi_groups(M[mo], sp, uf), Zs[idx])))
    Rs = np.log10(src[["obj_d", "obj_q"]].values) - PHs
    t0 = time.time()
    X1 = np.hstack([Zs, Ss]); sc1 = Sc(X1); scK = Sc(Zs)
    GKS = [gp_full(sc1(X1), Rs[:, a]) for a in range(2)]
    GK = [gp_full(scK(Zs), Rs[:, a]) for a in range(2)]
    C0 = Rs.mean(0)
    fit_s = time.time() - t0
    rows = []
    for real in sorted(D[D.motor == fam].real.unique()):
        m = M[fam]; seed = int(real.split("#")[1]); mis = Mismatch.draw(10 * (zlib.crc32(m.name.encode()) % 997) + seed)
        for (sp, uf), T in D[(D.real == real) & (D.kind == "lhs")].groupby(["speed", "udc"]):
            T = T.sort_values("idx").reset_index(drop=True); allc = D[(D.real == real) & (D.speed == sp) & (D.udc == uf)]
            Fref = np.maximum(allc.obj_d, allc.obj_q).min()
            s_vec, P = feats_s(m, sp, uf)
            Zt = T[ZC].values; yt = np.log10(T[["obj_d", "obj_q"]].values); Ft = yt.max(1)
            env = make_real_env(m, mis, sp * m.n_nom * np.pi / 30, uf, Ts); mm = replace(m, u_dc=m.u_dc * uf)

            def simF(z):
                e = metrics(run_real(m, mis, gains(m, z), sp * m.n_nom * np.pi / 30, uf, tau=Ts, env=env), mm, tau=Ts)
                f = lambda v: min(v, 1.0) if np.isfinite(v) else 1.0
                return max(f(e["iae_d"]), f(e["iae_q"]))

            pht = np.log10(np.column_stack(simulate(P, Zt)))
            for rep in range(reps):
                rng = np.random.default_rng(7919 * rep + 11); perm = rng.permutation(len(T))
                cand = LO + rng.random((ncand, 4)) * (HI - LO); phc = np.log10(np.column_stack(simulate(P, cand)))
                St = sc1(np.hstack([Zt, np.tile(s_vec, (len(Zt), 1))])); Sc_ = sc1(np.hstack([cand, np.tile(s_vec, (ncand, 1))]))
                base = {"G0": (pht + C0, phc + C0),
                        "GK": (pht + np.column_stack([g.predict(scK(Zt)) for g in GK]), phc + np.column_stack([g.predict(scK(cand)) for g in GK])),
                        "GKS": (pht + np.column_stack([g.predict(St) for g in GKS]), phc + np.column_stack([g.predict(Sc_) for g in GKS]))}
                for N in ns:
                    tr, te = perm[:N], perm[N:]
                    for nm, (bt, bc) in base.items():
                        pt, pc = bt.copy(), bc.copy()
                        if N > 0:
                            for a in range(2):
                                h, off = gp_delta(box(Zt[tr]), yt[tr, a] - bt[tr, a], 1e-3)
                                pt[:, a] += off + h.predict(box(Zt)); pc[:, a] += off + h.predict(box(cand))
                        rmse = float(np.sqrt(np.mean((pt[te].max(1) - Ft[te]) ** 2)))
                        resid_rmse = float(np.sqrt(np.mean(((pt[te] - pht[te]) - (yt[te] - pht[te])) ** 2)))
                        zb = cand[pc.max(1).argmin()]
                        rows.append(dict(real=real, motor=fam, speed=sp, udc=uf, rep=rep, N=N, variant=nm, rmse_logF=rmse, F=simF(zb), F_ref=Fref))
    return rows, dict(family=fam, fit_seconds=fit_s, GK=[str(g.kernel_) for g in GK], GKS=[str(g.kernel_) for g in GKS])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("motors"); ap.add_argument("sim"); ap.add_argument("out")
    ap.add_argument("--reps", type=int, default=5); ap.add_argument("--per", type=int, default=10)
    ap.add_argument("--procs", type=int, default=6); ap.add_argument("--ncand", type=int, default=2000)
    ap.add_argument("--families", default=""); ap.add_argument("--reals", type=int, default=0); ap.add_argument("--ns", default="0,5,10,20")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); NS[:] = [int(v) for v in a.ns.split(",")]
    mds = json.load(open(a.motors)); D = pd.read_csv(os.path.join(a.sim, "real_conditions.csv"))
    if a.reals: D = D[D.seed <= a.reals]
    fams = a.families.split(",") if a.families else [d["name"] for d in mds]
    t0 = time.time(); R, info = [], []
    with Pool(min(a.procs, len(fams))) as pool:
        for rows, inf in pool.imap_unordered(worker, [(f, mds, D, a.reps, a.per, a.ncand, NS) for f in fams]):
            R += rows; info.append(inf); print(f"{inf['family']} done (fit {inf['fit_seconds']:.0f}s) t={time.time()-t0:.0f}s", flush=True)
    R = pd.DataFrame(R); R["regret_pct"] = 100 * (R.F / R.F_ref - 1); R.to_csv(os.path.join(a.out, "kernel.csv"), index=False)
    json.dump(dict(info=info, reps=a.reps, per=a.per, ncand=a.ncand, seconds=time.time() - t0), open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    print(R.groupby(["variant", "N"]).regret_pct.median().unstack().round(1))
    print(R.groupby(["variant", "N"]).rmse_logF.mean().unstack().round(3))
