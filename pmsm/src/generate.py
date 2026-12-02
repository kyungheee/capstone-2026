"""Pilot data generation.
Design A (global, 4-D): LHS with N points in the sampling space
    kappa_p = Kp*Ts/L ,  kappa_i = Ki*Ts^2/L     (per axis, log-uniform),
    the SAME unit-cube design for every motor (seeded).
Design B (2-D slices): q-axis (Kp_q, Ki_q) grid with d-axis gains fixed at a reference design,
    built on a common grid in each normalisation space (raw / M3 / M4 / M5) so that motors can be
    compared point-by-point in that space.
Usage: python -I src/generate.py <motors.json> <out_dir> [--n 200] [--grid 21] [--ref step] [--speed 0.5]
"""
import sys, os, json, time, argparse, warnings
import numpy as np, pandas as pd
from scipy.stats import qmc
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import Motor, make_env, run_episode, metrics
from normalize import to_raw, SPACES, slice_ranges

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("motors"); ap.add_argument("out")
ap.add_argument("--n", type=int, default=200); ap.add_argument("--grid", type=int, default=21)
ap.add_argument("--ref", default="step"); ap.add_argument("--speed", type=float, default=0.5)
ap.add_argument("--Ts", type=float, default=1e-4); ap.add_argument("--skip-slices", action="store_true")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
motors = [Motor(**d) for d in json.load(open(a.motors))]
Ts = a.Ts
SLICE_RANGES = slice_ranges(motors, Ts)
print({k: tuple(tuple(round(x, 2) for x in r) for r in v) for k, v in SLICE_RANGES.items()})
LOG_KP = (np.log10(0.01), np.log10(1.0))     # kappa_p range
LOG_KI = (np.log10(1e-5), np.log10(0.1))     # kappa_i range


def sim_row(m, env, omega, g, extra):
    ep = run_episode(m, g, omega, ref=a.ref, tau=Ts, env=env)
    r = metrics(ep, m, tau=Ts)
    return dict(motor=m.name, Kp_d=g[0], Ki_d=g[1], Kp_q=g[2], Ki_q=g[3], **extra, **r)


rows_a, rows_b = [], []
U = qmc.LatinHypercube(d=4, seed=2026).random(a.n)
t0 = time.time()
for m in motors:
    omega = a.speed * m.n_nom * np.pi / 30
    env = make_env(m, omega, Ts)
    # ---- design A
    for j, u in enumerate(U):
        kpd = 10 ** (LOG_KP[0] + u[0] * np.diff(LOG_KP)[0]); kid = 10 ** (LOG_KI[0] + u[1] * np.diff(LOG_KI)[0])
        kpq = 10 ** (LOG_KP[0] + u[2] * np.diff(LOG_KP)[0]); kiq = 10 ** (LOG_KI[0] + u[3] * np.diff(LOG_KI)[0])
        g = (kpd * m.ld / Ts, kid * m.ld / Ts**2, kpq * m.lq / Ts, kiq * m.lq / Ts**2)
        rows_a.append(sim_row(m, env, omega, g, dict(design="A", idx=j)))
    print(f"[A] {m.name}: {a.n} runs, elapsed {time.time()-t0:.1f}s", flush=True)
    # ---- design B: q-axis slices on a common grid per space; d gains = reference bandwidth design
    if a.skip_slices:
        continue
    wc_ref = 0.1 / Ts
    gd = (wc_ref * m.ld, wc_ref * m.rs)
    for sp in SPACES:
        (x0, x1), (y0, y1) = SLICE_RANGES[sp]
        xs = np.linspace(x0, x1, a.grid); ys = np.linspace(y0, y1, a.grid)
        for ix, lx in enumerate(xs):
            for iy, ly in enumerate(ys):
                kpq, kiq = to_raw(sp, 10**lx, 10**ly, L=m.lq, R=m.rs, Ts=Ts)
                rows_b.append(sim_row(m, env, omega, (gd[0], gd[1], kpq, kiq),
                                      dict(design="B", space=sp, ix=ix, iy=iy, lx=lx, ly=ly)))
        print(f"[B] {m.name} {sp}: {a.grid**2} runs, elapsed {time.time()-t0:.1f}s", flush=True)
pd.DataFrame(rows_a).to_csv(os.path.join(a.out, f"designA_{a.ref}_s{a.speed}.csv"), index=False)
if rows_b:
    pd.DataFrame(rows_b).to_csv(os.path.join(a.out, f"designB_{a.ref}_s{a.speed}.csv"), index=False)
json.dump(vars(a) | dict(LOG_KP=LOG_KP, LOG_KI=LOG_KI, SLICE_RANGES=SLICE_RANGES, seconds=time.time() - t0),
          open(os.path.join(a.out, f"meta_{a.ref}_s{a.speed}.json"), "w"), indent=1)
