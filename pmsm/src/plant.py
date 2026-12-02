"""'Real' (mismatched) PMSM plant on GEM, for few-shot experiments.

The engineer knows only the NAMEPLATE motor (sim.Motor). The real plant differs by
  1. parameter error   : R, L0 (Ld, Lq), psi  each x (1 + e),  e ~ U(-0.2, 0.2)
  2. magnetic saturation: Ld(id) = Ld0 / (1 + kd (id/Imax)^2),  Lq(iq) = Lq0 / (1 + kq (iq/Imax)^2)
                          kq ~ U(0.2, 0.6), kd ~ U(0.05, 0.3)   (apparent = incremental inductance approximation)
  3. inverter dead time : phase-voltage error  du_abc = -Udc * dtr * sign(i_abc),  dtr = t_dead * f_sw ~ U(0.01, 0.03)
  4. current-sensor noise: sigma = 0.005 Imax on the measured i_d, i_q used by the controller
The controller (PI + decoupling feed-forward) uses nameplate values; metrics use the true currents.
"""
from __future__ import annotations
from dataclasses import dataclass, replace
import numpy as np
import gym_electric_motor as gem
from gym_electric_motor.physical_systems.electric_motors import PermanentMagnetSynchronousMotor
from gym_electric_motor.physical_system_wrappers import DqToAbcActionProcessor, DeadTimeProcessor
from sim import Motor, REFS


@dataclass
class Mismatch:
    eR: float = 0.0; eL: float = 0.0; ePsi: float = 0.0
    kd: float = 0.0; kq: float = 0.0
    dtr: float = 0.0; noise: float = 0.0
    seed: int = 0

    @staticmethod
    def draw(seed):
        r = np.random.default_rng(seed)
        return Mismatch(eR=r.uniform(-.2, .2), eL=r.uniform(-.2, .2), ePsi=r.uniform(-.2, .2),
                        kd=r.uniform(.05, .3), kq=r.uniform(.2, .6), dtr=r.uniform(.01, .03), noise=0.005, seed=seed)


class SatPMSM(PermanentMagnetSynchronousMotor):
    """PMSM with current-dependent inductances (per-axis self saturation)."""
    kd = 0.0; kq = 0.0; i_ref = 1.0
    HAS_JACOBIAN = False

    def electrical_ode(self, state, u_dq, omega, *_):
        mp = self._motor_parameter
        i_d, i_q = state[self.I_SD_IDX], state[self.I_SQ_IDX]
        ld = mp["l_d"] / (1 + self.kd * (i_d / self.i_ref) ** 2)
        lq = mp["l_q"] / (1 + self.kq * (i_q / self.i_ref) ** 2)
        we = mp["p"] * omega
        did = (u_dq[0] - mp["r_s"] * i_d + we * lq * i_q) / ld
        diq = (u_dq[1] - mp["r_s"] * i_q - we * ld * i_d - we * mp["psi_p"]) / lq
        return np.array([did, diq, we])


def true_motor(m: Motor, mis: Mismatch) -> Motor:
    return replace(m, rs=m.rs * (1 + mis.eR), ld=m.ld * (1 + mis.eL), lq=m.lq * (1 + mis.eL), psi=m.psi * (1 + mis.ePsi))


def make_real_env(m_nom: Motor, mis: Mismatch, omega_mech: float, udc_frac: float = 1.0, tau: float = 1e-4):
    mt = true_motor(m_nom, mis); udc = m_nom.u_dc * udc_frac
    motor = SatPMSM(motor_parameter=dict(p=mt.p, r_s=mt.rs, l_d=mt.ld, l_q=mt.lq, psi_p=mt.psi, j_rotor=mt.j),
                    limit_values=dict(i=4.0 * mt.i_max, u=udc / 2, omega=1.5 * mt.n_nom * np.pi / 30),
                    nominal_values=dict(i=mt.i_max, u=udc / 2, omega=mt.n_nom * np.pi / 30))
    motor.kd, motor.kq, motor.i_ref = mis.kd, mis.kq, mt.i_max
    env = gem.make("Cont-CC-PMSM-v0", motor=motor, supply=dict(u_nominal=udc), load=dict(omega_fixed=omega_mech),
                   constraints=(), tau=tau, calc_jacobian=False,
                   physical_system_wrappers=[DeadTimeProcessor(steps=1), DqToAbcActionProcessor.make("PMSM")])
    return env


def run_real(m_nom: Motor, mis: Mismatch, gains, omega_mech, udc_frac=1.0, ref="step", T=0.022, tau=1e-4, env=None, rng_seed=0):
    """Same controller as sim.run_episode but with nameplate-based decoupling, dead-time voltage error and sensor noise."""
    kpd, kid, kpq, kiq = gains
    env = env or make_real_env(m_nom, mis, omega_mech, udc_frac, tau)
    ps = env.unwrapped.physical_system; names, lim = ps.state_names, ps.limits
    I = {n: names.index(n) for n in ["i_sd", "i_sq", "i_a", "i_b", "i_c", "epsilon"]}
    (s, _), _ = env.reset()
    rng = np.random.default_rng(rng_seed)
    n = int(round(T / tau)); t = np.arange(n) * tau
    idr, iqr = REFS[ref](t, m_nom.i_max)
    we = m_nom.p * omega_mech; udc = m_nom.u_dc * udc_frac; u_max = udc / 2
    xd = xq = 0.0; out = np.zeros((n, 5)); sat = np.zeros(n, bool); diverged = False
    for k in range(n):
        i_d = s[I["i_sd"]] * lim[I["i_sd"]]; i_q = s[I["i_sq"]] * lim[I["i_sq"]]
        md = i_d + mis.noise * m_nom.i_max * rng.standard_normal(); mq = i_q + mis.noise * m_nom.i_max * rng.standard_normal()
        ed, eq = idr[k] - md, iqr[k] - mq
        ud_un = kpd * ed + xd + kid * tau * ed - we * m_nom.lq * mq
        uq_un = kpq * eq + xq + kiq * tau * eq + we * (m_nom.ld * md + m_nom.psi)
        mag = np.hypot(ud_un, uq_un); is_sat = mag > u_max
        sc = u_max / mag if is_sat else 1.0; ud, uq = ud_un * sc, uq_un * sc
        if not is_sat:
            xd += kid * tau * ed; xq += kiq * tau * eq
        # dead-time voltage error (phase), transformed to dq with the current electrical angle
        if mis.dtr > 0:
            iabc = np.array([s[I["i_a"]], s[I["i_b"]], s[I["i_c"]]]) * lim[I["i_a"]]
            du = -udc * mis.dtr * np.sign(iabc)
            eps = s[I["epsilon"]] * np.pi
            al = (2 / 3) * (du[0] - 0.5 * du[1] - 0.5 * du[2]); be = (2 / 3) * (np.sqrt(3) / 2) * (du[1] - du[2])
            dd = al * np.cos(eps) + be * np.sin(eps); dq = -al * np.sin(eps) + be * np.cos(eps)
        else:
            dd = dq = 0.0
        out[k] = (t[k], i_d, i_q, idr[k], iqr[k]); sat[k] = is_sat
        if abs(i_d) > 3 * m_nom.i_max or abs(i_q) > 3 * m_nom.i_max or not np.isfinite(i_d + i_q):
            diverged = True; out = out[: k + 1]; sat = sat[: k + 1]; break
        a = np.clip(np.array([ud + dd, uq + dq]) / u_max, -1.5, 1.5)
        (s, _), _, _, _, _ = env.step(a)
    return dict(t=out[:, 0], id=out[:, 1], iq=out[:, 2], idr=out[:, 3], iqr=out[:, 4], sat=sat, diverged=diverged, n_target=n)
