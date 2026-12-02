"""H2/H3 data: (1) a fresh, independent LHS pool per motor (few-shot candidates + test set),
(2) a high-quality reference optimum per motor: Powell on the simulator in log-kappa (M5) coordinates,
started from the best of all simulated points (not a proven global optimum).
Usage: python -I src/h23_data.py <motors.json> <sim_dir> [--pool 300 --maxfev 400]"""
import sys, os, json, argparse, warnings, time
import numpy as np, pandas as pd
from scipy.stats import qmc
from scipy.optimize import minimize
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import Motor, make_env, run_episode, metrics

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser(); ap.add_argument("motors"); ap.add_argument("sim")
ap.add_argument("--pool", type=int, default=300); ap.add_argument("--maxfev", type=int, default=400)
ap.add_argument("--Ts", type=float, default=1e-4); ap.add_argument("--speed", type=float, default=0.5)
a = ap.parse_args(); Ts = a.Ts
motors = [Motor(**d) for d in json.load(open(a.motors))]
LO = np.array([-2, -5, -2, -5.0]); HI = np.array([0, -1, 0, -1.0])   # log10 (kp_d, ki_d, kp_q, ki_q), M5


def gains(m, z):
    kp_d, ki_d, kp_q, ki_q = 10 ** np.asarray(z)
    return (kp_d * m.ld / Ts, ki_d * m.ld / Ts**2, kp_q * m.lq / Ts, ki_q * m.lq / Ts**2)


def evaluate(m, env, omega, z):
    r = metrics(run_episode(m, gains(m, z), omega, tau=Ts, env=env), m, tau=Ts)
    d = 1.0 if not np.isfinite(r["iae_d"]) else min(r["iae_d"], 1.0)
    q = 1.0 if not np.isfinite(r["iae_q"]) else min(r["iae_q"], 1.0)
    return d, q, r["sat_ratio"]


U = qmc.LatinHypercube(d=4, seed=7).random(a.pool)
rows, refs = [], []
A = pd.read_csv(os.path.join(a.sim, "designA_step_s0.5.csv"))
t0 = time.time()
for m in motors:
    omega = a.speed * m.n_nom * np.pi / 30; env = make_env(m, omega, Ts)
    for j, u in enumerate(U):
        z = LO + u * (HI - LO); d, q, s = evaluate(m, env, omega, z)
        rows.append(dict(motor=m.name, idx=j, z_kpd=z[0], z_kid=z[1], z_kpq=z[2], z_kiq=z[3], obj_d=d, obj_q=q, sat=s))
    P = pd.DataFrame([r for r in rows if r["motor"] == m.name])
    Am = A[A.motor == m.name]
    zA = np.column_stack([np.log10(Am.Kp_d * Ts / m.ld), np.log10(Am.Ki_d * Ts**2 / m.ld), np.log10(Am.Kp_q * Ts / m.lq), np.log10(Am.Ki_q * Ts**2 / m.lq)])
    FA = np.maximum(Am.iae_d.fillna(1).clip(upper=1), Am.iae_q.fillna(1).clip(upper=1)).values
    FP = np.maximum(P.obj_d, P.obj_q).values
    allz = np.vstack([zA, P[["z_kpd", "z_kid", "z_kpq", "z_kiq"]].values]); allF = np.concatenate([FA, FP])
    z0 = allz[allF.argmin()]; F0 = allF.min()
    hist = []
    def f(z):
        z = np.clip(z, LO, HI); d, q, _ = evaluate(m, env, omega, z); F = max(d, q); hist.append(F); return F
    res = minimize(f, z0, method="Powell", bounds=list(zip(LO, HI)), options=dict(maxfev=a.maxfev, xtol=1e-3, ftol=1e-5))
    zr = np.clip(res.x, LO, HI); d, q, s = evaluate(m, env, omega, zr)
    refs.append(dict(motor=m.name, F_start=F0, F_ref=max(d, q), obj_d=d, obj_q=q, nfev=len(hist),
                     z_kpd=zr[0], z_kid=zr[1], z_kpq=zr[2], z_kiq=zr[3]))
    print(f"{m.name}: start {F0:.5f} -> ref {max(d, q):.5f} ({len(hist)} evals) t={time.time()-t0:.0f}s", flush=True)
pd.DataFrame(rows).to_csv(os.path.join(a.sim, "h23_pool_step.csv"), index=False)
pd.DataFrame(refs).to_csv(os.path.join(a.sim, "h23_reference_step.csv"), index=False)
