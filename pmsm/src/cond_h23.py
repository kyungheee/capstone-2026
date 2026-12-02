"""Condition-aware transfer (H2/H3) over 27 operating conditions, Leave-One-Motor-Out.
Inputs : Ts-normalised gains z (4) + motor features (log Ts/tau_d, log Ts/tau_q)
         + condition features (log10 q-step voltage margin, back-EMF ratio, reference one-hot).
Models : IND        GP on the N new-motor runs only (z + condition features)
         TR         proposed transfer GP: source GP g (12 random LHS points per source motor x condition) + residual h on N runs
         TR-nocond  same but condition-blind (z + motor features only)
         RULE       textbook rule Kp = L/(3Ts), Ki = Kp R/L (no data)
H2     : RMSE of log10 F on all remaining new-motor runs. H3: per condition, argmin of predicted F over 1500 random
         candidates, re-simulated; loss vs best known gains of that motor/condition.
Usage  : python -I src/cond_h23.py <motors.json> <sim_cond_dir> <out_dir> [--reps 3 --per 12]"""
import sys, os, json, argparse, warnings, time
from dataclasses import replace
import numpy as np, pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor as GPR
from sklearn.gaussian_process.kernels import Matern, ConstantKernel as Ck, WhiteKernel as W
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import Motor, make_env, run_episode, metrics

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser(); ap.add_argument("motors"); ap.add_argument("sim"); ap.add_argument("out")
ap.add_argument("--reps", type=int, default=3); ap.add_argument("--per", type=int, default=12); ap.add_argument("--ncand", type=int, default=1500)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
Ts = 1e-4; NS = [0, 27, 81, 270]
LO = np.array([-2, -5, -2, -5.0]); HI = np.array([0, -1, 0, -1.0])
motors = [Motor(**d) for d in json.load(open(a.motors))]; M = {m.name: m for m in motors}
D = pd.read_csv(os.path.join(a.sim, "conditions.csv")); D["F"] = np.maximum(D.obj_d, D.obj_q)
KEY = ["motor", "speed", "udc", "ref"]
FB = D.groupby(KEY).F.min()
L = D[D.kind == "lhs"].reset_index(drop=True)
RULE = D[D.kind == "rule"].set_index(KEY)
CONDS = sorted(L.groupby(["speed", "udc", "ref"]).groups.keys())


def feats(m, sp, uf, ref, z, use_cond=True, use_motor=True):
    z = np.atleast_2d(z); n = len(z); cols = [z]
    if use_motor:
        cols.append(np.tile([np.log10(Ts / m.tau_d), np.log10(Ts / m.tau_q)], (n, 1)))
    if use_cond:
        we = m.p * sp * m.n_nom * np.pi / 30
        vm = (uf * m.u_dc / 2 - we * m.psi) / (m.lq * 0.5 * m.i_max / Ts)
        cols.append(np.tile([np.log10(max(vm, 1e-3)), we * m.psi / (uf * m.u_dc / 2), float(ref == "ramp"), float(ref == "dynamic")], (n, 1)))
    return np.hstack(cols)


def build(df, use_cond, use_motor):
    X = np.vstack([feats(M[r.motor], r.speed, r.udc, r.ref, [r.z_kpd, r.z_kid, r.z_kpq, r.z_kiq], use_cond, use_motor) for r in df.itertuples()])
    return X, np.log10(df.obj_d.values), np.log10(df.obj_q.values)


def fit_full(X, y):
    k = Ck(1.0, (1e-3, 1e3)) * Matern(length_scale=np.ones(X.shape[1]), length_scale_bounds=(1e-2, 1e3), nu=2.5) + W(1e-2, (1e-6, 1e0))
    return GPR(k, normalize_y=True, n_restarts_optimizer=0, random_state=0).fit(X, y)


def fit_res(g, X, r):
    k = Ck(0.1, (1e-4, 1e2)) * Matern(length_scale=1.0, length_scale_bounds=(0.5, 20.0), nu=2.5) + W(g.kernel_.k2.noise_level, "fixed")
    return GPR(k, normalize_y=False, n_restarts_optimizer=1, random_state=0).fit(X, r - r.mean()), r.mean()


class Sc:
    def __init__(s, X): s.mu, s.sd = X.mean(0), X.std(0) + 1e-9
    def __call__(s, X): return (X - s.mu) / s.sd


ENV = {}
def simF(m, sp, uf, ref, z):
    k = (m.name, sp, uf)
    if k not in ENV:
        ENV[k] = (replace(m, u_dc=m.u_dc * uf), make_env(replace(m, u_dc=m.u_dc * uf), sp * m.n_nom * np.pi / 30, Ts))
    mm, env = ENV[k]
    kp_d, ki_d, kp_q, ki_q = 10 ** np.asarray(z)
    e = metrics(run_episode(mm, (kp_d * m.ld / Ts, ki_d * m.ld / Ts**2, kp_q * m.lq / Ts, ki_q * m.lq / Ts**2), sp * m.n_nom * np.pi / 30, ref=ref, tau=Ts, env=env), mm, tau=Ts)
    f = lambda v: min(v, 1.0) if np.isfinite(v) else 1.0
    return max(f(e["iae_d"]), f(e["iae_q"]))


rng0 = np.random.default_rng(5)
h2, h3 = [], []
t0 = time.time()
for tgt in motors:
    src = L[L.motor != tgt.name]
    sub = src.groupby(KEY).sample(n=a.per, random_state=1)
    G = {}
    for name, uc in [("TR", True), ("TR-nocond", False)]:
        X, yd, yq = build(sub, uc, True); sc = Sc(X)
        G[name] = dict(sc=sc, uc=uc, d=fit_full(sc(X), yd), q=fit_full(sc(X), yq))
    print(f"[{tgt.name}] source GPs ({len(sub)} pts) t={time.time()-t0:.0f}s", flush=True)
    T = L[L.motor == tgt.name].reset_index(drop=True)
    Xc_all = {n: build(T, G[n]["uc"], True)[0] for n in G}
    Xi_all, yd_t, yq_t = build(T, True, False)
    F_t = np.log10(T.F.values)
    for c in CONDS:  # rule baseline
        h3.append(dict(target=tgt.name, speed=c[0], udc=c[1], ref=c[2], rep=-1, N=-1, model="RULE",
                       F=RULE.loc[(tgt.name,) + c, "F"], F_best=FB.loc[(tgt.name,) + c]))
    for rep in range(a.reps):
        rng = np.random.default_rng(100 + rep); perm = rng.permutation(len(T))
        cand = LO + rng.random((a.ncand, 4)) * (HI - LO)
        for N in NS:
            tr, te = perm[:N], perm[N:]
            models = {}
            for n in G:
                sc = G[n]["sc"]; parts = []
                for ax, yv in [("d", yd_t), ("q", yq_t)]:
                    g = G[n][ax]; h = None
                    if N > 0:
                        Xtr = sc(Xc_all[n][tr]); h, off = fit_res(g, Xtr, yv[tr] - g.predict(Xtr))
                    parts.append((g, h, off if N > 0 else 0.0))
                models[n] = ("tr", sc, parts)
            if N > 0:
                box = Sc(Xi_all[tr]) if N > 1 else None
                models["IND"] = ("ind", box, [fit_full(box(Xi_all[tr]), yd_t[tr]), fit_full(box(Xi_all[tr]), yq_t[tr])])

            def predict(n, X_tr_space, X_ind_space):
                kind, sc, parts = models[n]
                if kind == "tr":
                    out = []
                    for g, h, off in parts:
                        Xs = sc(X_tr_space); p = g.predict(Xs)
                        if h is not None: p = p + off + h.predict(Xs)
                        out.append(p)
                    return out
                return [parts[0].predict(sc(X_ind_space)), parts[1].predict(sc(X_ind_space))]
            for n in models:
                pdq = predict(n, Xc_all.get(n, Xc_all["TR"])[te], Xi_all[te])
                Fh = np.log10(np.maximum(10 ** pdq[0], 10 ** pdq[1]))
                h2.append(dict(target=tgt.name, rep=rep, N=N, model=n, rmse_logF=float(np.sqrt(np.mean((Fh - F_t[te]) ** 2)))))
                for c in CONDS:
                    Xt = feats(tgt, *c, cand, G[n]["uc"] if n in G else True, True)
                    Xi = feats(tgt, *c, cand, True, False)
                    p = predict(n, Xt, Xi); zb = cand[np.maximum(p[0], p[1]).argmin()]
                    h3.append(dict(target=tgt.name, speed=c[0], udc=c[1], ref=c[2], rep=rep, N=N, model=n,
                                   F=simF(tgt, *c, zb), F_best=FB.loc[(tgt.name,) + c]))
        print(f"[{tgt.name}] rep {rep} t={time.time()-t0:.0f}s", flush=True)
H2 = pd.DataFrame(h2); H3 = pd.DataFrame(h3); H3["regret_pct"] = 100 * (H3.F / H3.F_best - 1)
H2.to_csv(os.path.join(a.out, "cond_h2_raw.csv"), index=False); H3.to_csv(os.path.join(a.out, "cond_h3_raw.csv"), index=False)
print("total", time.time() - t0)
