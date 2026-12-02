"""PMSM d/q current-control simulation on gym-electric-motor (GEM 3.x).

Plant      : GEM Cont-CC-PMSM (ideal DC supply, continuous B6 bridge, constant-speed load).
Delay      : GEM DeadTimeProcessor(steps=1)  -> one-sample computation delay (typical DSP/PWM update).
Controller : discrete PI per axis (forward-Euler integrator), decoupling feed-forward with nominal
             parameters, voltage limit |u_dq| <= u_dc/2 (GEM B6 linear range) with conditional-integration
             anti-windup. Gains are in physical units: Kp [V/A], Ki [V/(A s)].
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
import numpy as np
import gym_electric_motor as gem
from gym_electric_motor.physical_system_wrappers import DqToAbcActionProcessor, DeadTimeProcessor


@dataclass
class Motor:
    name: str
    p: int            # pole pairs
    rs: float         # ohm
    ld: float         # H
    lq: float         # H
    psi: float        # Wb (PM flux linkage, peak)
    j: float          # kg m^2 (unused with constant-speed load, kept for completeness)
    i_max: float      # A, peak phase current limit
    u_dc: float       # V
    n_nom: float      # rpm, rated mechanical speed
    source: str = ""

    @property
    def tau_d(self):
        return self.ld / self.rs

    @property
    def tau_q(self):
        return self.lq / self.rs


def make_env(m: Motor, omega_mech: float, tau: float = 1e-4, dead_time: bool = True):
    wrappers = ([DeadTimeProcessor(steps=1)] if dead_time else []) + [DqToAbcActionProcessor.make("PMSM")]
    env = gem.make(
        "Cont-CC-PMSM-v0",
        motor=dict(
            motor_parameter=dict(p=m.p, r_s=m.rs, l_d=m.ld, l_q=m.lq, psi_p=m.psi, j_rotor=m.j),
            limit_values=dict(i=4.0 * m.i_max, u=m.u_dc / 2, omega=1.5 * m.n_nom * np.pi / 30),
            nominal_values=dict(i=m.i_max, u=m.u_dc / 2, omega=m.n_nom * np.pi / 30),
        ),
        supply=dict(u_nominal=m.u_dc),
        load=dict(omega_fixed=omega_mech),
        constraints=(),
        tau=tau,
        physical_system_wrappers=wrappers,
    )
    return env


def reference_step(t, i_max, t_d=0.002, t_q=0.012, d_amp=-0.3, q_amp=0.5):
    """Staggered steps: id* -> d_amp*Imax at t_d, iq* -> q_amp*Imax at t_q."""
    idr = np.where(t >= t_d, d_amp * i_max, 0.0)
    iqr = np.where(t >= t_q, q_amp * i_max, 0.0)
    return idr, iqr


def reference_ramp(t, i_max, t0=0.002, t1=0.012, d_amp=-0.3, q_amp=0.5):
    r = np.clip((t - t0) / (t1 - t0), 0, 1)
    return d_amp * i_max * r, q_amp * i_max * r


def reference_dynamic(t, i_max, seed=0):
    """Piecewise-constant random levels every 2 ms, smoothed by nothing (sharp)."""
    rng = np.random.default_rng(seed)
    n = int(np.ceil(t[-1] / 0.002)) + 1
    lv_d = rng.uniform(-0.4, 0.0, n) * i_max; lv_q = rng.uniform(-0.6, 0.6, n) * i_max
    k = np.minimum((t / 0.002).astype(int), n - 1)
    return lv_d[k], lv_q[k]


REFS = dict(step=reference_step, ramp=reference_ramp, dynamic=reference_dynamic)


def run_episode(m: Motor, gains, omega_mech: float, ref: str = "step", T: float = 0.022,
                tau: float = 1e-4, decouple: bool = True, param_err: float = 0.0, env=None):
    """Simulate one episode. gains = (Kp_d, Ki_d, Kp_q, Ki_q) in physical units.
    param_err: relative error of L/psi used in the decoupling feed-forward (0 = perfect)."""
    kpd, kid, kpq, kiq = gains
    env = env or make_env(m, omega_mech, tau)
    ps = env.unwrapped.physical_system
    names, lim = ps.state_names, ps.limits
    I = {n: names.index(n) for n in ["i_sd", "i_sq", "u_sd", "u_sq", "omega", "epsilon"]}
    (s, _), _ = env.reset()
    n = int(round(T / tau)); t = np.arange(n) * tau
    idr, iqr = REFS[ref](t, m.i_max)
    we = m.p * omega_mech
    u_max = m.u_dc / 2
    ld_c, lq_c, psi_c = (1 + param_err) * m.ld, (1 + param_err) * m.lq, (1 + param_err) * m.psi
    xd = xq = 0.0
    out = np.zeros((n, 6)); sat = np.zeros(n, bool); diverged = False
    for k in range(n):
        i_d = s[I["i_sd"]] * lim[I["i_sd"]]; i_q = s[I["i_sq"]] * lim[I["i_sq"]]
        ed, eq = idr[k] - i_d, iqr[k] - i_q
        ffd = -we * lq_c * i_q if decouple else 0.0
        ffq = we * (ld_c * i_d + psi_c) if decouple else 0.0
        ud_un = kpd * ed + xd + kid * tau * ed + ffd
        uq_un = kpq * eq + xq + kiq * tau * eq + ffq
        mag = np.hypot(ud_un, uq_un)
        is_sat = mag > u_max
        scale = u_max / mag if is_sat else 1.0
        ud, uq = ud_un * scale, uq_un * scale
        if not is_sat:                      # conditional integration anti-windup
            xd += kid * tau * ed; xq += kiq * tau * eq
        out[k] = (t[k], i_d, i_q, idr[k], iqr[k], 0.0)
        sat[k] = is_sat
        if abs(i_d) > 3 * m.i_max or abs(i_q) > 3 * m.i_max or not np.isfinite(i_d + i_q):
            diverged = True; out = out[: k + 1]; sat = sat[: k + 1]; break
        (s, _), _, _, _, _ = env.step(np.array([ud / u_max, uq / u_max]))
    return dict(t=out[:, 0], id=out[:, 1], iq=out[:, 2], idr=out[:, 3], iqr=out[:, 4], sat=sat,
                diverged=diverged, n_target=n)


def metrics(ep, m: Motor, t_eval0: float = 0.002, tau: float = 1e-4):
    """Per-axis error metrics on t >= t_eval0, errors normalised by Imax."""
    res = {}
    n_target = ep["n_target"]
    for ax in ("d", "q"):
        e = (ep[f"i{ax}r"] - ep[f"i{ax}"]) / m.i_max
        tt = ep["t"]; w = tt >= t_eval0
        if ep["diverged"] or w.sum() < 2:
            for k in ["iae", "rmse", "peak", "p99", "overshoot", "settle"]:
                res[f"{k}_{ax}"] = np.nan
            continue
        ew = e[w]; ae = np.abs(ew)
        res[f"iae_{ax}"] = ae.mean()                       # time-averaged |e| (= IAE / window)
        res[f"rmse_{ax}"] = np.sqrt((ew**2).mean())
        res[f"peak_{ax}"] = ae.max()
        res[f"p99_{ax}"] = np.percentile(ae, 99)
        # overshoot/settling relative to the step on this axis
        r = ep[f"i{ax}r"] / m.i_max; y = ep[f"i{ax}"] / m.i_max
        k0 = np.argmax(np.abs(np.diff(r)) > 0) + 1
        amp = r[-1] - r[k0 - 1]
        yr = (y[k0:] - r[k0 - 1]) / amp
        res[f"overshoot_{ax}"] = max(0.0, yr.max() - 1.0)
        out_band = np.where(np.abs(yr - 1.0) > 0.02)[0]
        res[f"settle_{ax}"] = (out_band[-1] + 1) * tau if out_band.size else 0.0
        if out_band.size and out_band[-1] == len(yr) - 1:
            res[f"settle_{ax}"] = np.inf
    res["sat_ratio"] = float(ep["sat"].mean())
    res["diverged"] = bool(ep["diverged"])
    return res
