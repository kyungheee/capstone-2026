"""H2 (surrogate accuracy) and H3 (optimisation regret) with Leave-One-Motor-Out few-shot transfer.

Objective      : F = max(IAE_d, IAE_q)  (minimax, errors / Imax). GP-d and GP-q model log10 IAE_d / IAE_q separately.
Source data    : Design A (200 LHS points / motor, step) of the 5 non-target motors.
Target data    : fresh LHS pool (300 / motor, independent seed). N few-shot points drawn at random, rest = test set.
Models         : IND  - GP on the N target points only
                 TR-M5+Pi - TR-M5 with the remaining Pi groups (log Ts/tau_d, log Ts/tau_q, log q-step voltage margin) as task inputs
                 TR-s - transfer GP, s in {raw, M4, M5}: source GP g fitted on pooled source data in space s,
                        target GP = g (prior mean) + residual GP h_m fitted on the N target points
                        (hierarchical GP in the sense of Tighineanu et al., AISTATS 2022).  N = 0 -> g only (zero-shot).
Optimiser      : the same for every model: argmin of predicted F over 4000 random candidates in the target box (M5 coords).
Baselines (H3) : B1-raw source-motor optimum copied in raw gains, B1-M5 copied in M5 coords,
                 B2 technical optimum (Kp = L/(3 Ts), Ki = Kp R/L), RS best of the N random target runs.
Usage: python -I src/h23_models.py <motors.json> <sim_dir> <out_dir> [--reps 10]
"""
import sys, os, json, argparse, warnings, time
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.gaussian_process import GaussianProcessRegressor as GPR
from sklearn.gaussian_process.kernels import Matern, ConstantKernel as C, WhiteKernel as W
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import Motor, make_env, run_episode, metrics

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser(); ap.add_argument("motors"); ap.add_argument("sim"); ap.add_argument("out")
ap.add_argument("--reps", type=int, default=10); ap.add_argument("--Ts", type=float, default=1e-4)
ap.add_argument("--speed", type=float, default=0.5); ap.add_argument("--ncand", type=int, default=4000)
a = ap.parse_args(); Ts = a.Ts
os.makedirs(a.out, exist_ok=True)
motors = [Motor(**d) for d in json.load(open(a.motors))]; M = {m.name: m for m in motors}
NS = [0, 5, 10, 20, 50]; SPACES = ["raw", "M4", "M5", "M5+Pi"]
LO = np.array([-2, -5, -2, -5.0]); HI = np.array([0, -1, 0, -1.0])

A = pd.read_csv(os.path.join(a.sim, "designA_step_s0.5.csv"))
P = pd.read_csv(os.path.join(a.sim, "h23_pool_step.csv"))
REF = pd.read_csv(os.path.join(a.sim, "h23_reference_step.csv")).set_index("motor")


def z_from_raw(m, Kpd, Kid, Kpq, Kiq):
    return np.column_stack([np.log10(Kpd * Ts / m.ld), np.log10(Kid * Ts**2 / m.ld), np.log10(Kpq * Ts / m.lq), np.log10(Kiq * Ts**2 / m.lq)])


def to_space(m, z, sp):
    """z: log10 M5 coords (kp_d, ki_d, kp_q, ki_q) -> log10 coords in space sp."""
    z = np.atleast_2d(z).copy()
    if sp == "M5":
        return z
    if sp == "M5+Pi":   # + remaining dimensionless groups of the discrete loop (task descriptors)
        om = a.speed * m.n_nom * np.pi / 30; we = m.p * om
        vm = (m.u_dc / 2 - we * m.psi) / (m.lq * 0.5 * m.i_max / Ts)
        pi = np.array([np.log10(Ts / m.tau_d), np.log10(Ts / m.tau_q), np.log10(vm)])
        return np.hstack([z, np.tile(pi, (len(z), 1))])
    out = z.copy()
    for j, L in [(0, m.ld), (2, m.lq)]:
        lKp = z[:, j] + np.log10(L / Ts); lKi = z[:, j + 1] + np.log10(L / Ts**2)
        if sp == "raw":
            out[:, j], out[:, j + 1] = lKp, lKi
        elif sp == "M4":
            out[:, j], out[:, j + 1] = lKp - np.log10(m.rs), lKi + np.log10(L) - 2 * np.log10(m.rs)
    return out


def gains(m, z):
    kp_d, ki_d, kp_q, ki_q = 10 ** np.asarray(z)
    return (kp_d * m.ld / Ts, ki_d * m.ld / Ts**2, kp_q * m.lq / Ts, ki_q * m.lq / Ts**2)


ENV = {}
def sim_F(m, z):
    if m.name not in ENV:
        ENV[m.name] = make_env(m, a.speed * m.n_nom * np.pi / 30, Ts)
    r = metrics(run_episode(m, gains(m, z), a.speed * m.n_nom * np.pi / 30, tau=Ts, env=ENV[m.name]), m, tau=Ts)
    d = 1.0 if not np.isfinite(r["iae_d"]) else min(r["iae_d"], 1.0); q = 1.0 if not np.isfinite(r["iae_q"]) else min(r["iae_q"], 1.0)
    return max(d, q)


def fit_full(X, y, restarts=1):
    k = C(1.0, (1e-3, 1e3)) * Matern(length_scale=np.ones(X.shape[1]), length_scale_bounds=(1e-2, 1e2), nu=2.5) + W(1e-3, (1e-6, 1e0))
    return GPR(k, normalize_y=True, n_restarts_optimizer=restarts, random_state=0).fit(X, y)


def fit_residual(g, X, r):
    """residual GP h_m on the N target points: Matern-5/2 with its own (isotropic) length scale and amplitude,
    noise fixed to the source GP's noise level; length scale bounded to >= 0.5 (standardised units) to avoid
    interpolating noise with 5-50 points."""
    noise = g.kernel_.k2.noise_level
    k = C(0.1, (1e-4, 1e2)) * Matern(length_scale=1.0, length_scale_bounds=(0.5, 20.0), nu=2.5) + W(noise, "fixed")
    return GPR(k, normalize_y=False, n_restarts_optimizer=1, random_state=0).fit(X, r - r.mean()), r.mean()


class Scaler:
    def __init__(self, X): self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
    def __call__(self, X): return (X - self.mu) / self.sd


h2_rows, h3_rows, base_rows = [], [], []
t0 = time.time()
for tgt in motors:
    srcs = [m for m in motors if m.name != tgt.name]
    # ---- source GPs per space and output
    G = {}
    for sp in SPACES:
        Xs, yd, yq = [], [], []
        for m in srcs:
            d = A[A.motor == m.name]
            z = z_from_raw(m, d.Kp_d.values, d.Ki_d.values, d.Kp_q.values, d.Ki_q.values)
            Xs.append(to_space(m, z, sp))
            yd.append(np.log10(d.iae_d.fillna(1).clip(upper=1).values)); yq.append(np.log10(d.iae_q.fillna(1).clip(upper=1).values))
        Xs = np.vstack(Xs); sc = Scaler(Xs)
        G[sp] = dict(sc=sc, d=fit_full(sc(Xs), np.concatenate(yd)), q=fit_full(sc(Xs), np.concatenate(yq)))
    print(f"[{tgt.name}] source GPs fitted t={time.time()-t0:.0f}s", flush=True)

    Pt = P[P.motor == tgt.name].reset_index(drop=True)
    Zp = Pt[["z_kpd", "z_kid", "z_kpq", "z_kiq"]].values
    yd_p, yq_p = np.log10(Pt.obj_d.values), np.log10(Pt.obj_q.values); Fp = np.maximum(Pt.obj_d, Pt.obj_q).values
    Fref = REF.loc[tgt.name, "F_ref"]

    # ---- baselines (deterministic)
    for m in srcs:
        d = A[A.motor == m.name]; Fm = np.maximum(d.iae_d.fillna(1).clip(upper=1), d.iae_q.fillna(1).clip(upper=1)).values
        k = Fm.argmin(); r = d.iloc[k]
        z_raw = z_from_raw(tgt, r.Kp_d, r.Ki_d, r.Kp_q, r.Ki_q)[0]           # same raw gains on target
        z_m5 = z_from_raw(m, r.Kp_d, r.Ki_d, r.Kp_q, r.Ki_q)[0]             # same kappa on target
        base_rows.append(dict(target=tgt.name, method="B1-raw", source=m.name, F=sim_F(tgt, z_raw), F_ref=Fref))
        base_rows.append(dict(target=tgt.name, method="B1-M5", source=m.name, F=sim_F(tgt, z_m5), F_ref=Fref))
    kp = 1 / 3
    z_b2 = np.log10([kp, kp * Ts / tgt.tau_d, kp, kp * Ts / tgt.tau_q])
    base_rows.append(dict(target=tgt.name, method="B2-tech-opt", source="-", F=sim_F(tgt, z_b2), F_ref=Fref))

    # ---- few-shot loop
    for rep in range(a.reps):
        rng = np.random.default_rng(1000 * rep + 17)
        perm = rng.permutation(len(Pt))
        cand = LO + rng.random((a.ncand, 4)) * (HI - LO)
        for N in NS:
            tr, te = perm[:N], perm[N:]
            preds_te, preds_c = {}, {}
            # IND (target only, M5 coords scaled to the box)
            if N >= 5:
                box = lambda Z: (Z - LO) / (HI - LO)
                gd, gq = fit_full(box(Zp[tr]), yd_p[tr]), fit_full(box(Zp[tr]), yq_p[tr])
                preds_te["IND"] = (gd.predict(box(Zp[te])), gq.predict(box(Zp[te])))
                preds_c["IND"] = (gd.predict(box(cand)), gq.predict(box(cand)))
            for sp in SPACES:
                sc = G[sp]["sc"]; Xte = sc(to_space(tgt, Zp[te], sp)); Xc = sc(to_space(tgt, cand, sp))
                outs_te, outs_c = [], []
                for ax, yv in [("d", yd_p), ("q", yq_p)]:
                    g = G[sp][ax]
                    mte, mc = g.predict(Xte), g.predict(Xc)
                    if N > 0:
                        Xtr = sc(to_space(tgt, Zp[tr], sp))
                        h, off = fit_residual(g, Xtr, yv[tr] - g.predict(Xtr))
                        mte, mc = mte + off + h.predict(Xte), mc + off + h.predict(Xc)
                    outs_te.append(mte); outs_c.append(mc)
                preds_te[f"TR-{sp}"] = tuple(outs_te); preds_c[f"TR-{sp}"] = tuple(outs_c)
            for name in preds_te:
                pd_, pq_ = preds_te[name]; Fhat = np.maximum(10**pd_, 10**pq_)
                h2_rows.append(dict(target=tgt.name, rep=rep, N=N, model=name,
                                    rmse_logF=np.sqrt(np.mean((np.log10(Fhat) - np.log10(Fp[te]))**2)),
                                    rmse_logd=np.sqrt(np.mean((pd_ - yd_p[te])**2)), rmse_logq=np.sqrt(np.mean((pq_ - yq_p[te])**2)),
                                    spearman_F=spearmanr(Fhat, Fp[te]).correlation))
                cd, cq = preds_c[name]; Fc = np.maximum(10**cd, 10**cq); zb = cand[Fc.argmin()]
                F = sim_F(tgt, zb)
                h3_rows.append(dict(target=tgt.name, rep=rep, N=N, model=name, F=F, F_ref=Fref, F_pred=Fc.min(), z_kpd=zb[0], z_kid=zb[1], z_kpq=zb[2], z_kiq=zb[3]))
            if N > 0:
                h3_rows.append(dict(target=tgt.name, rep=rep, N=N, model="RS-best", F=Fp[tr].min(), F_ref=Fref, F_pred=np.nan))
    print(f"[{tgt.name}] done t={time.time()-t0:.0f}s", flush=True)

H2 = pd.DataFrame(h2_rows); H3 = pd.DataFrame(h3_rows); BS = pd.DataFrame(base_rows)
for D in (H3, BS):
    D["regret_pct"] = 100 * (D.F / D.F_ref - 1)
H2.to_csv(os.path.join(a.out, "h2_raw.csv"), index=False); H3.to_csv(os.path.join(a.out, "h3_raw.csv"), index=False)
BS.to_csv(os.path.join(a.out, "h3_baselines.csv"), index=False)
print("total", time.time() - t0)
