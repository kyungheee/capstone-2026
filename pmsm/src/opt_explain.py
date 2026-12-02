"""What 'optimum' means: step responses at too-small / optimal / too-large proportional gain, and a 1-D sweep per motor.
Real plants (mismatch set #1), condition 0.5 x nominal speed, 1.0 x Udc. Other three gains fixed at the real optimum.
Usage: python -I src/opt_explain.py <motors.json> <sim_real_dir> <outputs_dir>"""
import os, sys, json, zlib
from dataclasses import replace
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import Motor, metrics
from plant import Mismatch, make_real_env, run_real
from exp_structures import gains, Ts

MJ, SIM, OUT = sys.argv[1:4]
plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
MDS = json.load(open(MJ)); M = {d["name"]: Motor(**d) for d in MDS}; FAM = [d["name"] for d in MDS]
COL = dict(zip(FAM, ["#1f5aa6", "#e9a03b", "#2a9d8f", "#c0504d", "#7b5ea7", "#6b7b8c"]))
O = pd.read_csv(os.path.join(OUT, "tables_eda2", "optimum_real.csv"))
SP, UF = 0.5, 1.0; ZC = ["z_kpd", "z_kid", "z_kpq", "z_kiq"]


def setup(f):
    m = M[f]; mis = Mismatch.draw(10 * (zlib.crc32(m.name.encode()) % 997) + 1); w = SP * m.n_nom * np.pi / 30
    env = make_real_env(m, mis, w, UF, Ts); mm = replace(m, u_dc=m.u_dc * UF)
    z0 = O[(O.real == f"{f}#1") & (O.speed == SP) & (O.udc == UF)][ZC].values[0]
    def run(z):
        ep = run_real(m, mis, gains(m, z), w, UF, tau=Ts, env=env); e = metrics(ep, mm, tau=Ts)
        F = max(e["iae_d"], e["iae_q"]) if np.isfinite(e["iae_d"] + e["iae_q"]) else 1.0
        return ep, min(F, 1.0)
    return m, z0, run


S = {}
fig, axs = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw=dict(width_ratios=[1.1, 1]))
# (a) step responses, BLY171D
m, z0, run = setup("BLY171D"); kopt = 10 ** z0[2]
cases = [("too small", kopt / 8, "#e9a03b"), ("optimum", kopt, "#1f5aa6"), ("too large", min(kopt * 2.6, 0.99), "#c0504d")]
S["step"] = []
for lab, k, c in cases:
    z = z0.copy(); z[2] = np.log10(k); ep, F = run(z)
    axs[0].plot(ep["t"] * 1e3, ep["iq"] / m.i_max, color=c, lw=1.6, label=f"{lab}: correction rate {k:.2f} → error F = {100 * F:.1f}%")
    S["step"].append(dict(case=lab, rate=float(k), Kp_q=float(k * m.lq / Ts), F_pct=float(100 * F)))
axs[0].plot(ep["t"] * 1e3, ep["iqr"] / m.i_max, "k--", lw=1, label="reference")
k0 = np.argmax(np.abs(np.diff(ep["iqr"])) > 0); t0 = ep["t"][k0] * 1e3; axs[0].set_xlim(t0 - .5, t0 + 5)
axs[0].set_xlabel("time [ms]"); axs[0].set_ylabel("q-axis current / Imax"); axs[0].legend(fontsize=7.5, loc="lower right")
axs[0].set_title("(a) BLY171D: too small = slow, too large = oscillates", fontsize=9.5)
# (b) 1-D sweep of the q-axis proportional gain, all motors
ks = np.logspace(-2, np.log10(0.95), 15); S["sweep_best"] = {}
for f in FAM:
    m, z0, run = setup(f); Fs = []
    for k in ks:
        z = z0.copy(); z[2] = np.log10(k); Fs.append(run(z)[1])
    Fs = np.array(Fs); axs[1].plot(ks, 100 * Fs, "-o", ms=3, color=COL[f], label=f); S["sweep_best"][f] = float(ks[Fs.argmin()])
axs[1].set_xscale("log"); axs[1].set_yscale("log"); axs[1].set_xlabel("correction rate per sample  = Kp_q × Ts ÷ Lq")
axs[1].set_ylabel("error F [% of Imax] (↓)"); axs[1].legend(fontsize=7.5); axs[1].set_title("(b) every motor is best near the same correction rate", fontsize=9.5)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "figs_eda2", "T0_optimum.png"), dpi=140); plt.close(fig)
json.dump(S, open(os.path.join(OUT, "summary_opt.json"), "w"), indent=1)
print(json.dumps(S, indent=1))
