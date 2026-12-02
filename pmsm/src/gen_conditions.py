"""Operating-condition expansion: speed {0.2, 0.5, 0.9} x n_nom, Udc {0.8, 1.0, 1.2} x nominal, reference {step, ramp, dynamic}.
Per (motor, condition): the same 200-point LHS in Ts-normalised gains (kappa, seed 2026, as in the pilot),
the textbook rule B2 (Kp = L/(3Ts), Ki = Kp R/L), and a reference optimum = Powell (maxfev 150) on the simulator
started from the best of the 200 + B2 points (not a proven global optimum).
Usage: python -I src/gen_conditions.py <motors.json> <out_dir> [--procs 6]"""
import sys, os, json, argparse, itertools, warnings, time
from dataclasses import replace
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.stats import qmc
from scipy.optimize import minimize
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import Motor, make_env, run_episode, metrics

warnings.filterwarnings("ignore")
Ts = 1e-4
SPEEDS = [0.2, 0.5, 0.9]; UDCS = [0.8, 1.0, 1.2]; REFS = ["step", "ramp", "dynamic"]
LO = np.array([-2, -5, -2, -5.0]); HI = np.array([0, -1, 0, -1.0])
U = qmc.LatinHypercube(d=4, seed=2026).random(200)


def gains(m, z):
    kp_d, ki_d, kp_q, ki_q = 10 ** np.asarray(z)
    return (kp_d * m.ld / Ts, ki_d * m.ld / Ts**2, kp_q * m.lq / Ts, ki_q * m.lq / Ts**2)


def task(args):
    md, sp, uf, ref, maxfev = args
    m = replace(Motor(**md), u_dc=md["u_dc"] * uf)
    om = sp * m.n_nom * np.pi / 30; env = make_env(m, om, Ts)
    def ev(z):
        r = metrics(run_episode(m, gains(m, z), om, ref=ref, tau=Ts, env=env), m, tau=Ts)
        d = 1.0 if not np.isfinite(r["iae_d"]) else min(r["iae_d"], 1.0); q = 1.0 if not np.isfinite(r["iae_q"]) else min(r["iae_q"], 1.0)
        return d, q, r["sat_ratio"]
    rows = []
    base = dict(motor=m.name, speed=sp, udc=uf, ref=ref)
    for j, u in enumerate(U):
        z = LO + u * (HI - LO); d, q, s = ev(z)
        rows.append(base | dict(kind="lhs", idx=j, z_kpd=z[0], z_kid=z[1], z_kpq=z[2], z_kiq=z[3], obj_d=d, obj_q=q, sat=s))
    kp = 1 / 3; zb = np.log10([kp, kp * Ts / m.tau_d, kp, kp * Ts / m.tau_q]); d, q, s = ev(zb)
    rows.append(base | dict(kind="rule", idx=-1, z_kpd=zb[0], z_kid=zb[1], z_kpq=zb[2], z_kiq=zb[3], obj_d=d, obj_q=q, sat=s))
    D = pd.DataFrame(rows); F = np.maximum(D.obj_d, D.obj_q).values
    z0 = D.loc[F.argmin(), ["z_kpd", "z_kid", "z_kpq", "z_kiq"]].values.astype(float)
    res = minimize(lambda z: max(ev(np.clip(z, LO, HI))[:2]), z0, method="Powell", bounds=list(zip(LO, HI)),
                   options=dict(maxfev=maxfev, xtol=1e-3, ftol=1e-5))
    zr = np.clip(res.x, LO, HI); d, q, s = ev(zr)
    rows.append(base | dict(kind="ref", idx=-2, z_kpd=zr[0], z_kid=zr[1], z_kpq=zr[2], z_kiq=zr[3], obj_d=d, obj_q=q, sat=s))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("motors"); ap.add_argument("out")
    ap.add_argument("--procs", type=int, default=6); ap.add_argument("--maxfev", type=int, default=150)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    mds = json.load(open(a.motors))
    tasks = [(md, sp, uf, ref, a.maxfev) for md, sp, uf, ref in itertools.product(mds, SPEEDS, UDCS, REFS)]
    t0 = time.time(); out = []
    with Pool(a.procs) as pool:
        for i, rows in enumerate(pool.imap_unordered(task, tasks)):
            out += rows
            if (i + 1) % 18 == 0:
                print(f"{i+1}/{len(tasks)} tasks, {time.time()-t0:.0f}s", flush=True)
    pd.DataFrame(out).to_csv(os.path.join(a.out, "conditions.csv"), index=False)
    json.dump(dict(speeds=SPEEDS, udcs=UDCS, refs=REFS, n_lhs=200, maxfev=a.maxfev, seconds=time.time() - t0, n_rows=len(out)),
              open(os.path.join(a.out, "conditions_meta.json"), "w"), indent=1)
    print("done", len(out), time.time() - t0)
