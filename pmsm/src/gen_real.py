"""Data on the mismatched 'real' plants: 6 nameplate motors x 3 mismatch draws = 18 real motors,
9 conditions (speed {0.2,0.5,0.9} x Udc {0.8,1.0,1.2}, step reference).
Per (real motor, condition): 200-point LHS in nameplate-kappa coordinates (seed 2026), the textbook rule,
the Phi-only choice (dimensionless model with NAMEPLATE s-numbers), and a reference optimum
(Powell, 150 evaluations on the real plant, started from the best of the above; not a proven global optimum).
Usage: python -I src/gen_real.py <motors.json> <out_dir> [--procs 8]"""
import sys, os, json, argparse, itertools, warnings, time, zlib
from dataclasses import asdict, replace
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.stats import qmc
from scipy.optimize import minimize
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import Motor, metrics
from plant import Mismatch, make_real_env, run_real
from dimless_model import pi_groups, simulate

warnings.filterwarnings("ignore")
Ts = 1e-4; SPEEDS = [0.2, 0.5, 0.9]; UDCS = [0.8, 1.0, 1.2]; SEEDS = [1, 2, 3]
LO = np.array([-2, -5, -2, -5.0]); HI = np.array([0, -1, 0, -1.0])
U = qmc.LatinHypercube(d=4, seed=2026).random(200)


def gains(m, z):
    kp_d, ki_d, kp_q, ki_q = 10 ** np.asarray(z)
    return (kp_d * m.ld / Ts, ki_d * m.ld / Ts**2, kp_q * m.lq / Ts, ki_q * m.lq / Ts**2)


def phi_opt(m, sp, uf):
    P = pi_groups(m, sp, uf); rng = np.random.default_rng(3)
    c = LO + rng.random((6000, 4)) * (HI - LO); jd, jq = simulate(P, c); z = c[np.maximum(jd, jq).argmin()]
    loc = np.clip(z + rng.normal(0, .08, (3000, 4)), LO, HI); jd, jq = simulate(P, loc)
    return loc[np.maximum(jd, jq).argmin()]


def task(args):
    md, seed, sp, uf, maxfev = args
    m = Motor(**md); mis = Mismatch.draw(10 * (zlib.crc32(m.name.encode()) % 997) + seed)
    om = sp * m.n_nom * np.pi / 30; env = make_real_env(m, mis, om, uf, Ts)
    mm = replace(m, u_dc=m.u_dc * uf)
    def ev(z):
        r = metrics(run_real(m, mis, gains(m, z), om, uf, tau=Ts, env=env), mm, tau=Ts)
        f = lambda v: min(v, 1.0) if np.isfinite(v) else 1.0
        return f(r["iae_d"]), f(r["iae_q"]), r["sat_ratio"]
    base = dict(motor=m.name, real=f"{m.name}#{seed}", seed=seed, speed=sp, udc=uf)
    rows = []
    for j, u in enumerate(U):
        z = LO + u * (HI - LO); d, q, s = ev(z)
        rows.append(base | dict(kind="lhs", idx=j, z_kpd=z[0], z_kid=z[1], z_kpq=z[2], z_kiq=z[3], obj_d=d, obj_q=q, sat=s))
    kp = 1 / 3
    for kind, z in [("rule", np.log10([kp, kp * Ts / m.tau_d, kp, kp * Ts / m.tau_q])), ("phi", phi_opt(m, sp, uf))]:
        d, q, s = ev(z); rows.append(base | dict(kind=kind, idx=-1, z_kpd=z[0], z_kid=z[1], z_kpq=z[2], z_kiq=z[3], obj_d=d, obj_q=q, sat=s))
    D = pd.DataFrame(rows); F = np.maximum(D.obj_d, D.obj_q).values
    z0 = D.loc[F.argmin(), ["z_kpd", "z_kid", "z_kpq", "z_kiq"]].values.astype(float)
    res = minimize(lambda z: max(ev(np.clip(z, LO, HI))[:2]), z0, method="Powell", bounds=list(zip(LO, HI)),
                   options=dict(maxfev=maxfev, xtol=1e-3, ftol=1e-5))
    zr = np.clip(res.x, LO, HI); d, q, s = ev(zr)
    rows.append(base | dict(kind="ref", idx=-2, z_kpd=zr[0], z_kid=zr[1], z_kpq=zr[2], z_kiq=zr[3], obj_d=d, obj_q=q, sat=s))
    return rows, (f"{m.name}#{seed}", asdict(mis))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("motors"); ap.add_argument("out")
    ap.add_argument("--procs", type=int, default=8); ap.add_argument("--maxfev", type=int, default=150)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    mds = json.load(open(a.motors))
    tasks = [(md, sd, sp, uf, a.maxfev) for md, sd, sp, uf in itertools.product(mds, SEEDS, SPEEDS, UDCS)]
    t0 = time.time(); rows = []; mis = {}
    with Pool(a.procs) as pool:
        for i, (r, (k, v)) in enumerate(pool.imap_unordered(task, tasks)):
            rows += r; mis[k] = v
            if (i + 1) % 27 == 0: print(f"{i+1}/{len(tasks)} {time.time()-t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "real_conditions.csv"), index=False)
    json.dump(mis, open(os.path.join(a.out, "real_mismatch.json"), "w"), indent=1)
    print("done", len(rows), time.time() - t0)
