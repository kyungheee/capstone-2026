"""Dimensionless discrete-time model of the PMSM d/q current loop (similarity law).

Physical loop (per sample Ts, one-sample computation delay, constant speed):
  i_d[k+1] = a_d i_d[k] + (1-a_d)/R * ( u_d[k-1] + we*Lq*i_q[k] )
  i_q[k+1] = a_q i_q[k] + (1-a_q)/R * ( u_q[k-1] - we*Ld*i_d[k] - we*psi )
  u[k] = PI(e[k]) + feed-forward(i[k]),  |u| <= Udc/2  (circle),  conditional-integration anti-windup.
Scaling: current by Imax, time by Ts, voltage by U_b = Lq*Imax/Ts.  Writing c = (1-a)*tau/Ts (-> 1 for Ts<<tau):
  iota_d[k+1] = a_d iota_d + c_d*lam*( mu_d[k-1] + th*iota_q )
  iota_q[k+1] = a_q iota_q + c_q*    ( mu_q[k-1] - th*iota_d/lam - eta*nu )
  |mu| <= nu
with the six Pi groups
  a_d = exp(-Ts/tau_d), a_q = exp(-Ts/tau_q), lam = Lq/Ld, th = we*Ts, eta = we*psi/(Udc/2), nu = (Udc/2)*Ts/(Lq*Imax)
and the dimensionless gains (exact; -> Ts-normalised gains when Ts<<tau)
  q: kp_q = Kp_q*Ts/Lq,  ki_q = Ki_q*Ts^2/Lq ;   d (in the same voltage unit): Kp_d*Ts/Lq = kp_d/lam, Ki_d*Ts^2/Lq = ki_d/lam
Theorem (by construction): two motors with equal (a_d, a_q, lam, th, eta, nu), equal (kp, ki) and equal reference
shape in samples have identical normalised error sequences e/Imax, hence identical IAE/Imax objectives.

The model is vectorised over gain points: simulate(Pi, Z) with Z = log10 (kp_d, ki_d, kp_q, ki_q) of shape (n, 4).
"""
import numpy as np


def pi_groups(m, speed_frac, udc_frac=1.0, Ts=1e-4):
    we = m.p * speed_frac * m.n_nom * np.pi / 30
    U = udc_frac * m.u_dc / 2
    return dict(a_d=np.exp(-Ts / m.tau_d), a_q=np.exp(-Ts / m.tau_q), lam=m.lq / m.ld, th=we * Ts,
                eta=we * m.psi / U, nu=U * Ts / (m.lq * m.i_max))


def reference(ref, n, kd=20, kq=120, d_amp=-0.3, q_amp=0.5):
    """Normalised references (units of Imax) on the sample grid, identical to sim.py (Ts = 100 us, T = 22 ms)."""
    k = np.arange(n)
    if ref == "step":
        return np.where(k >= kd, d_amp, 0.0), np.where(k >= kq, q_amp, 0.0)
    if ref == "ramp":
        r = np.clip((k - kd) / (kq - kd), 0, 1); return d_amp * r, q_amp * r
    if ref == "dynamic":
        rng = np.random.default_rng(0); nl = int(np.ceil(n * 1e-4 / 0.002)) + 1
        ld_ = rng.uniform(-0.4, 0.0, nl); lq_ = rng.uniform(-0.6, 0.6, nl)
        idx = np.minimum((k * 1e-4 / 0.002).astype(int), nl - 1)
        return ld_[idx], lq_[idx]
    raise ValueError(ref)


def simulate(P, Z, ref="step", n=220, k_eval=20, decouple=True):
    """Return (IAE_d, IAE_q) per gain point; IAE = mean |e|/Imax over k >= k_eval (same definition as sim.metrics)."""
    Z = np.atleast_2d(Z); G = 10 ** Z
    a_d, a_q, lam, th, eta, nu = (P[k] for k in ["a_d", "a_q", "lam", "th", "eta", "nu"])
    c_d = (1 - a_d) / (-np.log(a_d)); c_q = (1 - a_q) / (-np.log(a_q))
    kpd, kid, kpq, kiq = G[:, 0] / lam, G[:, 1] / lam, G[:, 2], G[:, 3]
    rd, rq = reference(ref, n)
    m = len(Z)
    i_d = np.zeros(m); i_q = np.zeros(m); xd = np.zeros(m); xq = np.zeros(m)
    ud_prev = np.zeros(m); uq_prev = np.full(m, eta * nu if decouple else 0.0)   # delayed command (starts at steady state)
    sd = np.zeros(m); sq = np.zeros(m)
    for k in range(n):
        ed = rd[k] - i_d; eq = rq[k] - i_q
        if k >= k_eval:
            sd += np.abs(ed); sq += np.abs(eq)
        ffd = -th * i_q if decouple else 0.0
        ffq = th * i_d / lam + eta * nu if decouple else 0.0
        ud = kpd * ed + xd + kid * ed + ffd
        uq = kpq * eq + xq + kiq * eq + ffq
        mag = np.hypot(ud, uq); sat = mag > nu
        sc = np.where(sat, nu / np.maximum(mag, 1e-12), 1.0)
        ud, uq = ud * sc, uq * sc
        xd = np.where(sat, xd, xd + kid * ed); xq = np.where(sat, xq, xq + kiq * eq)
        nd = a_d * i_d + c_d * lam * (ud_prev + th * i_q)
        nq = a_q * i_q + c_q * (uq_prev - th * i_d / lam - eta * nu)
        i_d, i_q = np.clip(nd, -3, 3), np.clip(nq, -3, 3)
        ud_prev, uq_prev = ud, uq
    w = n - k_eval
    return np.minimum(sd / w, 1.0), np.minimum(sq / w, 1.0)
