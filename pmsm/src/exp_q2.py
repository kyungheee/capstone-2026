"""Q2: where to put the few-shot runs on the new motor (S4 structure fixed).

Strategies (budget n runs on the real plant; recommendation = argmin of posterior mean, re-simulated):
  S4-RND : n random points (from the 200-point LHS pool)            -- previous experiment
  S4-LOC : prior optimum z0 (S4 zero-shot argmin) + n-1 Gaussian points around it (sd 0.25 decade)
  S4-BO  : z0 first, then sequential LCB (mu - 2 sd of predicted log F) on the S4 posterior
  S0-BO  : no transfer; 3 random pool points, then sequential LCB on an independent GP
Leave-One-Motor-family-Out, same real plants / conditions as exp_structures.py.
Usage: python -I src/exp_q2.py <motors.json> <sim_real_dir> <out_dir> [--reps 5 --per 10 --procs 6]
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
NS = [5, 10, 20]; NMAX = max(NS); BETA = 2.0; SD_LOC = 0.25
box = lambda Z: (Z - LO) / (HI - LO)


def worker(args):
    fam, mds, D, reps, per, ncand = args
    M = {d["name"]: Motor(**d) for d in mds}
    Dl = D[D.kind == "lhs"]
    src = Dl[Dl.motor != fam].groupby(["real", "speed", "udc"]).sample(n=per, random_state=1).reset_index(drop=True)
    Zs = src[["z_kpd", "z_kid", "z_kpq", "z_kiq"]].values
    Ss = np.vstack([feats_s(M[r.motor], r.speed, r.udc)[0] for r in src.itertuples()])
    PHs = np.zeros((len(src), 2))
    for (mo, sp, uf), idx in src.groupby(["motor", "speed", "udc"]).indices.items():
        PHs[idx] = np.log10(np.column_stack(simulate(pi_groups(M[mo], sp, uf), Zs[idx])))
    ys = np.log10(src[["obj_d", "obj_q"]].values)
    t0 = time.time(); X1 = np.hstack([Zs, Ss]); sc1 = Sc(X1)
    G4 = [gp_full(sc1(X1), ys[:, a] - PHs[:, a]) for a in range(2)]
    fit_s = time.time() - t0
    rows = []
    for real in sorted(D[D.motor == fam].real.unique()):
        m = M[fam]; seed = int(real.split("#")[1]); mis = Mismatch.draw(10 * (zlib.crc32(m.name.encode()) % 997) + seed)
        for (sp, uf), T in D[(D.real == real) & (D.kind == "lhs")].groupby(["speed", "udc"]):
            T = T.reset_index(drop=True); allc = D[(D.real == real) & (D.speed == sp) & (D.udc == uf)]
            Fref = np.maximum(allc.obj_d, allc.obj_q).min()
            s_vec, P = feats_s(m, sp, uf)
            Zp = T[["z_kpd", "z_kid", "z_kpq", "z_kiq"]].values; yp = np.log10(np.clip(T[["obj_d", "obj_q"]].values, 1e-6, 1))
            env = make_real_env(m, mis, sp * m.n_nom * np.pi / 30, uf, Ts); mm = replace(m, u_dc=m.u_dc * uf)

            def sim2(z):  # real-plant run -> (log IAE_d, log IAE_q)
                e = metrics(run_real(m, mis, gains(m, z), sp * m.n_nom * np.pi / 30, uf, tau=Ts, env=env), mm, tau=Ts)
                f = lambda v: min(max(v, 1e-6), 1.0) if np.isfinite(v) else 1.0
                return np.log10([f(e["iae_d"]), f(e["iae_q"])])

            def base(Z):  # S4 prior: Phi + source GP on the Phi residual
                Z = np.atleast_2d(Z); ph = np.log10(np.column_stack(simulate(P, Z)))
                S = sc1(np.hstack([Z, np.tile(s_vec, (len(Z), 1))]))
                return np.column_stack([ph[:, a] + G4[a].predict(S) for a in range(2)])

            for rep in range(reps):
                rng = np.random.default_rng(7919 * rep + 11)
                cand = LO + rng.random((ncand, 4)) * (HI - LO); bc = base(cand)
                z0 = cand[bc.max(1).argmin()]

                def post_s4(Z, Y, Bz):  # returns mu, sd on candidates (2 axes)
                    out = []
                    for a in range(2):
                        h, off = gp_delta(box(Z), Y[:, a] - Bz[:, a], 1e-3)
                        mu, sd = h.predict(box(cand), return_std=True); out.append((bc[:, a] + off + mu, sd))
                    return out

                def post_s0(Z, Y):
                    out = []
                    for a in range(2):
                        g = gp_full(box(Z), Y[:, a]); mu, sd = g.predict(box(cand), return_std=True); out.append((mu, sd))
                    return out

                def lcb(po):
                    mu = np.column_stack([p[0] for p in po]); sd = np.column_stack([p[1] for p in po])
                    j = mu.argmax(1); return mu.max(1) - BETA * sd[np.arange(len(mu)), j], mu.max(1)

                def record(name, n, po, Y):
                    zb = cand[lcb(po)[1].argmin()]; Fb = 10 ** sim2(zb).max()
                    rows.append(dict(real=real, motor=fam, speed=sp, udc=uf, rep=rep, N=n, strategy=name, F=Fb,
                                     F_best_measured=float(10 ** Y.max(1).min()), F_ref=Fref))

                # S4-RND
                perm = rng.permutation(len(T))
                for n in NS:
                    tr = perm[:n]; record("S4-RND", n, post_s4(Zp[tr], yp[tr], base(Zp[tr])), yp[tr])
                # S4-LOC
                Zl = np.vstack([z0, np.clip(z0 + SD_LOC * rng.standard_normal((NMAX - 1, 4)), LO, HI)])
                Yl = np.vstack([sim2(z) for z in Zl]); Bl = base(Zl)
                for n in NS: record("S4-LOC", n, post_s4(Zl[:n], Yl[:n], Bl[:n]), Yl[:n])
                # S4-BO
                Zb = [z0]; Yb = [sim2(z0)]
                while len(Zb) < NMAX:
                    Za, Ya = np.array(Zb), np.array(Yb); po = post_s4(Za, Ya, base(Za))
                    if len(Zb) in NS: record("S4-BO", len(Zb), po, Ya)
                    zn = cand[lcb(po)[0].argmin()]; Zb.append(zn); Yb.append(sim2(zn))
                Za, Ya = np.array(Zb), np.array(Yb); record("S4-BO", NMAX, post_s4(Za, Ya, base(Za)), Ya)
                # S0-BO
                Zo = [z for z in Zp[perm[:3]]]; Yo = [y for y in yp[perm[:3]]]
                while len(Zo) < NMAX:
                    Za, Ya = np.array(Zo), np.array(Yo); po = post_s0(Za, Ya)
                    if len(Zo) in NS: record("S0-BO", len(Zo), po, Ya)
                    zn = cand[lcb(po)[0].argmin()]; Zo.append(zn); Yo.append(sim2(zn))
                Za, Ya = np.array(Zo), np.array(Yo); record("S0-BO", NMAX, post_s0(Za, Ya), Ya)
    return rows, dict(family=fam, fit_seconds=fit_s)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("motors"); ap.add_argument("sim"); ap.add_argument("out")
    ap.add_argument("--reps", type=int, default=5); ap.add_argument("--per", type=int, default=10)
    ap.add_argument("--procs", type=int, default=6); ap.add_argument("--ncand", type=int, default=2000)
    ap.add_argument("--families", default=""); ap.add_argument("--reals", type=int, default=0)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    mds = json.load(open(a.motors)); D = pd.read_csv(os.path.join(a.sim, "real_conditions.csv"))
    if a.reals: D = D[D.seed <= a.reals]
    fams = a.families.split(",") if a.families else [d["name"] for d in mds]
    t0 = time.time(); R, info = [], []
    with Pool(min(a.procs, len(fams))) as pool:
        for rows, inf in pool.imap_unordered(worker, [(f, mds, D, a.reps, a.per, a.ncand) for f in fams]):
            R += rows; info.append(inf); print(f"{inf['family']} done (fit {inf['fit_seconds']:.0f}s) t={time.time()-t0:.0f}s", flush=True)
    R = pd.DataFrame(R); R["regret_pct"] = 100 * (R.F / R.F_ref - 1); R["regret_best_pct"] = 100 * (R.F_best_measured / R.F_ref - 1)
    R.to_csv(os.path.join(a.out, "q2.csv"), index=False)
    json.dump(dict(info=info, reps=a.reps, per=a.per, ncand=a.ncand, beta=BETA, sd_loc=SD_LOC, seconds=time.time() - t0),
              open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    print(R.groupby(["strategy", "N"]).regret_pct.median().unstack().round(1))
    print(R.groupby(["strategy", "N"]).regret_best_pct.median().unstack().round(1))
