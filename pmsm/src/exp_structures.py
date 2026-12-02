"""Transfer-structure comparison on mismatched real plants (Leave-One-Motor-family-Out).

Structures (each models log10 IAE_d and log10 IAE_q separately; F = max of the two):
  S0  Independent GP      : GP on the n target runs only, inputs x (nameplate kappa, 4-D)
  S1  Mean-function transfer: f = g(x, s_motor, c) + delta(x);  g = GP on source data, delta = GP on target residuals
  S2  Multi-task GP       : k = k_shared(x,c) + k_task(x,c)*1[same motor];  hyper-parameters fitted on sources,
                            target runs enter as a new task (zero-shot = shared component only)
  S4  Physics task-kernel : f = Phi(x; s) + g(x, s_motor, c) + delta(x);  Phi = dimensionless model with NAMEPLATE s
References: PHI-only (model, 0 runs), RULE (Kp = L/3Ts, Ki = Kp R/L), RS (best of the n random runs).
Few-shot runs are drawn at random from the 200-point LHS pool of the target real motor at the target condition.
Optimiser (all structures): argmin of predicted F over 2000 random candidates; the choice is re-simulated on the real plant.
Usage: python -I src/exp_structures.py <motors.json> <sim_real_dir> <out_dir> [--reps 5 --per 10 --procs 6]
"""
import sys, os, json, argparse, warnings, time, zlib
from dataclasses import replace
from multiprocessing import Pool
import numpy as np, pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor as GPR
from sklearn.gaussian_process.kernels import Matern, ConstantKernel as Ck, WhiteKernel as W, Kernel, Hyperparameter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import Motor, metrics
from plant import Mismatch, make_real_env, run_real
from dimless_model import pi_groups, simulate

warnings.filterwarnings("ignore")
Ts = 1e-4; NS = [0, 5, 10, 20, 50]
LO = np.array([-2, -5, -2, -5.0]); HI = np.array([0, -1, 0, -1.0])


# ---------------------------------------------------------------- kernels acting on column subsets
class OnCols(Kernel):
    def __init__(self, kernel, cols):
        self.kernel = kernel; self.cols = cols
    def get_params(self, deep=True):
        p = dict(kernel=self.kernel, cols=self.cols)
        if deep: p.update(("kernel__" + k, v) for k, v in self.kernel.get_params().items())
        return p
    @property
    def hyperparameters(self):
        return [Hyperparameter("kernel__" + h.name, h.value_type, h.bounds, h.n_elements) for h in self.kernel.hyperparameters]
    @property
    def theta(self): return self.kernel.theta
    @theta.setter
    def theta(self, t): self.kernel.theta = t
    @property
    def bounds(self): return self.kernel.bounds
    def __call__(self, X, Y=None, eval_gradient=False):
        return self.kernel(X[:, self.cols], None if Y is None else Y[:, self.cols], eval_gradient)
    def diag(self, X): return self.kernel.diag(X[:, self.cols])
    def is_stationary(self): return self.kernel.is_stationary()
    def __eq__(self, b): return type(self) == type(b) and self.kernel == b.kernel and list(self.cols) == list(b.cols)


class SameTask(Kernel):
    """1 if the task id (column `col`) is equal, else 0. No hyper-parameters."""
    def __init__(self, col=-1): self.col = col
    @property
    def hyperparameters(self): return []
    def __call__(self, X, Y=None, eval_gradient=False):
        Y = X if Y is None else Y
        K = (X[:, [self.col]] == Y[:, self.col][None, :]).astype(float)
        return (K, np.empty((X.shape[0], X.shape[0], 0))) if eval_gradient else K
    def diag(self, X): return np.ones(X.shape[0])
    def is_stationary(self): return False


def gp_full(X, y, restarts=0):
    k = Ck(1.0, (1e-3, 1e3)) * Matern(np.ones(X.shape[1]), (1e-2, 1e3), nu=2.5) + W(1e-2, (1e-6, 1))
    return GPR(k, normalize_y=True, n_restarts_optimizer=restarts, random_state=0).fit(X, y)


def gp_delta(X, r, noise):
    k = Ck(0.1, (1e-4, 1e2)) * Matern(1.0, (0.3, 20.0), nu=2.5) + W(noise, "fixed")
    return GPR(k, normalize_y=False, n_restarts_optimizer=1, random_state=0).fit(X, r - r.mean()), r.mean()


def gp_mtgp(X, y, d):
    """X = [features(d), task]; shared + task-specific Matern on the features."""
    cols = list(range(d))
    k = (Ck(1.0, (1e-3, 1e3)) * OnCols(Matern(np.ones(d), (1e-2, 1e3), nu=2.5), cols)
         + Ck(0.3, (1e-4, 1e3)) * OnCols(Matern(np.ones(d), (1e-2, 1e3), nu=2.5), cols) * SameTask(-1) + W(1e-2, (1e-6, 1)))
    return GPR(k, normalize_y=True, n_restarts_optimizer=0, random_state=0).fit(X, y)


class Sc:
    def __init__(s, X): s.mu, s.sd = X.mean(0), X.std(0) + 1e-9
    def __call__(s, X): return (X - s.mu) / s.sd


def gains(m, z):
    kp_d, ki_d, kp_q, ki_q = 10 ** np.asarray(z)
    return (kp_d * m.ld / Ts, ki_d * m.ld / Ts**2, kp_q * m.lq / Ts, ki_q * m.lq / Ts**2)


def feats_s(m, sp, uf):
    P = pi_groups(m, sp, uf)
    return np.array([np.log10(1 - P["a_d"]), np.log10(1 - P["a_q"]), np.log10(P["lam"]),  # motor
                     np.log10(P["th"]), P["eta"], np.log10(P["nu"])]), P                   # condition


def worker(args):
    fam, mds, D, reps, per, ncand = args
    M = {d["name"]: Motor(**d) for d in mds}
    Dl = D[D.kind == "lhs"]
    src = Dl[Dl.motor != fam].groupby(["real", "speed", "udc"]).sample(n=per, random_state=1)
    def design(df):
        Z = df[["z_kpd", "z_kid", "z_kpq", "z_kiq"]].values
        S = np.vstack([feats_s(M[r.motor], r.speed, r.udc)[0] for r in df.itertuples()])
        PH = np.zeros((len(df), 2))
        for (mo, sp, uf), idx in df.groupby(["motor", "speed", "udc"]).indices.items():
            P = pi_groups(M[mo], sp, uf); jd, jq = simulate(P, Z[idx]); PH[idx] = np.log10(np.column_stack([jd, jq]))
        return Z, S, PH
    Zs, Ss, PHs = design(src.reset_index(drop=True)); src = src.reset_index(drop=True)
    ys = np.log10(src[["obj_d", "obj_q"]].values)
    tid = pd.factorize(src.real)[0].astype(float)
    t0 = time.time()
    X1 = np.hstack([Zs, Ss]); sc1 = Sc(X1)
    G1 = [gp_full(sc1(X1), ys[:, a]) for a in range(2)]                                   # S1 source GP
    G4 = [gp_full(sc1(X1), ys[:, a] - PHs[:, a]) for a in range(2)]                       # S4 source GP on Phi residual
    X2 = np.hstack([Zs, Ss[:, 3:]]); sc2 = Sc(X2)
    G2 = [gp_mtgp(np.hstack([sc2(X2), tid[:, None]]), ys[:, a], X2.shape[1]) for a in range(2)]   # S2 MTGP
    fit_s = time.time() - t0
    h2, h3 = [], []
    for real in sorted(D[D.motor == fam].real.unique()):
        m = M[fam]; seed = int(real.split("#")[1]); mis = Mismatch.draw(10 * (zlib.crc32(m.name.encode()) % 997) + seed)
        for (sp, uf), T in D[(D.real == real) & (D.kind == "lhs")].groupby(["speed", "udc"]):
            T = T.reset_index(drop=True); allc = D[(D.real == real) & (D.speed == sp) & (D.udc == uf)]
            Fall = np.maximum(allc.obj_d, allc.obj_q); Fref = Fall.min()
            for k in ["rule", "phi"]:
                r = allc[allc.kind == k].iloc[0]
                h3.append(dict(real=real, motor=fam, speed=sp, udc=uf, rep=-1, N=0, model={"rule": "RULE", "phi": "PHI"}[k], F=max(r.obj_d, r.obj_q), F_ref=Fref))
            s_vec, P = feats_s(m, sp, uf)
            Zt = T[["z_kpd", "z_kid", "z_kpq", "z_kiq"]].values; yt = np.log10(T[["obj_d", "obj_q"]].values); Ft = np.log10(np.maximum(T.obj_d, T.obj_q).values)
            env = make_real_env(m, mis, sp * m.n_nom * np.pi / 30, uf, Ts); mm = replace(m, u_dc=m.u_dc * uf)
            def simF(z):
                e = metrics(run_real(m, mis, gains(m, z), sp * m.n_nom * np.pi / 30, uf, tau=Ts, env=env), mm, tau=Ts)
                f = lambda v: min(v, 1.0) if np.isfinite(v) else 1.0
                return max(f(e["iae_d"]), f(e["iae_q"]))
            phi_t = np.log10(np.column_stack(simulate(P, Zt)))
            newtid = tid.max() + 1
            for rep in range(reps):
                rng = np.random.default_rng(7919 * rep + 11); perm = rng.permutation(len(T))
                cand = LO + rng.random((ncand, 4)) * (HI - LO); phi_c = np.log10(np.column_stack(simulate(P, cand)))
                S1c = sc1(np.hstack([cand, np.tile(s_vec, (ncand, 1))])); S1t = sc1(np.hstack([Zt, np.tile(s_vec, (len(Zt), 1))]))
                S2c = sc2(np.hstack([cand, np.tile(s_vec[3:], (ncand, 1))])); S2t = sc2(np.hstack([Zt, np.tile(s_vec[3:], (len(Zt), 1))]))
                base1 = {"S1": ([G1[a].predict(S1t) for a in range(2)], [G1[a].predict(S1c) for a in range(2)]),
                         "S4": ([phi_t[:, a] + G4[a].predict(S1t) for a in range(2)], [phi_c[:, a] + G4[a].predict(S1c) for a in range(2)])}
                box = lambda Z: (Z - LO) / (HI - LO)
                for N in NS:
                    tr, te = perm[:N], perm[N:]
                    pred = {}
                    if N >= 5:
                        g0 = [gp_full(box(Zt[tr]), yt[tr, a]) for a in range(2)]
                        pred["S0"] = ([g0[a].predict(box(Zt[te])) for a in range(2)], [g0[a].predict(box(cand)) for a in range(2)])
                    for nm, (bt, bc) in base1.items():
                        if N == 0:
                            pred[nm] = ([b[te] for b in bt], bc)
                        else:
                            outs_t, outs_c = [], []
                            for a in range(2):
                                h, off = gp_delta(box(Zt[tr]), yt[tr, a] - bt[a][tr], 1e-3)
                                outs_t.append(bt[a][te] + off + h.predict(box(Zt[te]))); outs_c.append(bc[a] + off + h.predict(box(cand)))
                            pred[nm] = (outs_t, outs_c)
                    # S2: condition the source-fitted MTGP on source + target runs (new task id)
                    o_t, o_c = [], []
                    for a in range(2):
                        g = G2[a]
                        if N == 0:
                            Xq_t = np.hstack([S2t[te], np.full((len(te), 1), newtid)]); Xq_c = np.hstack([S2c, np.full((ncand, 1), newtid)])
                            o_t.append(g.predict(Xq_t)); o_c.append(g.predict(Xq_c))
                        else:
                            Xa = np.vstack([np.hstack([sc2(X2), tid[:, None]]), np.hstack([S2t[tr], np.full((N, 1), newtid)])])
                            ya = np.concatenate([ys[:, a], yt[tr, a]])
                            gn = GPR(g.kernel_, normalize_y=True, optimizer=None).fit(Xa, ya)
                            o_t.append(gn.predict(np.hstack([S2t[te], np.full((len(te), 1), newtid)]))); o_c.append(gn.predict(np.hstack([S2c, np.full((ncand, 1), newtid)])))
                    pred["S2"] = (o_t, o_c)
                    for nm, (pt, pc) in pred.items():
                        Fh = np.maximum(pt[0], pt[1])
                        h2.append(dict(real=real, motor=fam, speed=sp, udc=uf, rep=rep, N=N, model=nm, rmse_logF=float(np.sqrt(np.mean((Fh - Ft[te])**2)))))
                        zb = cand[np.maximum(pc[0], pc[1]).argmin()]
                        h3.append(dict(real=real, motor=fam, speed=sp, udc=uf, rep=rep, N=N, model=nm, F=simF(zb), F_ref=Fref))
                    if N > 0:
                        h3.append(dict(real=real, motor=fam, speed=sp, udc=uf, rep=rep, N=N, model="RS", F=float(10 ** Ft[tr].min()), F_ref=Fref))
    return h2, h3, dict(family=fam, fit_seconds=fit_s, kernels={f"G2_{a}": str(G2[a].kernel_) for a in range(2)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("motors"); ap.add_argument("sim"); ap.add_argument("out")
    ap.add_argument("--reps", type=int, default=5); ap.add_argument("--per", type=int, default=10)
    ap.add_argument("--procs", type=int, default=6); ap.add_argument("--ncand", type=int, default=2000)
    ap.add_argument("--families", default="")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    mds = json.load(open(a.motors)); D = pd.read_csv(os.path.join(a.sim, "real_conditions.csv"))
    fams = a.families.split(",") if a.families else [d["name"] for d in mds]
    t0 = time.time(); H2, H3, info = [], [], []
    with Pool(min(a.procs, len(fams))) as pool:
        for h2, h3, inf in pool.imap_unordered(worker, [(f, mds, D, a.reps, a.per, a.ncand) for f in fams]):
            H2 += h2; H3 += h3; info.append(inf); print(f"{inf['family']} done (source fit {inf['fit_seconds']:.0f}s) t={time.time()-t0:.0f}s", flush=True)
    H2 = pd.DataFrame(H2); H3 = pd.DataFrame(H3); H3["regret_pct"] = 100 * (H3.F / H3.F_ref - 1)
    H2.to_csv(os.path.join(a.out, "h2.csv"), index=False); H3.to_csv(os.path.join(a.out, "h3.csv"), index=False)
    json.dump(dict(info=info, reps=a.reps, per=a.per, ncand=a.ncand, seconds=time.time() - t0), open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    print(H3.groupby(["model", "N"]).regret_pct.median().unstack().round(1))
    print(H2.groupby(["model", "N"]).rmse_logF.mean().unstack().round(3))
