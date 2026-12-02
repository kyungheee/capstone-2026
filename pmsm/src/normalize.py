"""Gain normalisations (per axis; L = Ld for d, Lq for q).
M1 raw : (Kp, Ki)                                  [V/A, V/(A s)]
M3 bw  : (Kp/(L wb), Ki/(R wb)),  wb = 2*pi*1 kHz   (fixed reference bandwidth for all motors)
M4 phys: (a, b) = (Kp/R, Ki L / R^2)                (continuous-time RL + PI, time scaled by tau_e = L/R)
M5 disc: (kp, ki) = (Kp Ts / L, Ki Ts^2 / L)        (discrete-time RL + PI with Ts << tau_e)
M2 (z-score) is applied to log-gains per motor at analysis time (it depends on the sampled box).
"""
import numpy as np

WB = 2 * np.pi * 1000.0
SPACES = ["raw", "M3", "M4", "M5"]


def from_raw(space, Kp, Ki, L, R, Ts):
    if space == "raw":
        return Kp, Ki
    if space == "M3":
        return Kp / (L * WB), Ki / (R * WB)
    if space == "M4":
        return Kp / R, Ki * L / R**2
    if space == "M5":
        return Kp * Ts / L, Ki * Ts**2 / L
    raise ValueError(space)


def to_raw(space, x, y, L, R, Ts):
    if space == "raw":
        return x, y
    if space == "M3":
        return x * L * WB, y * R * WB
    if space == "M4":
        return x * R, y * R**2 / L
    if space == "M5":
        return x * L / Ts, y * L / Ts**2
    raise ValueError(space)


# log10 ranges of the common q-axis slice grid in each space (set after looking at the motor set)
SLICE_RANGES = {}


def slice_ranges(motors, Ts, kp_span=(0.01, 1.0), pad_x=0.3, pad_y=1.0):
    """Common log10 ranges per space: bounding box of every motor's pole-zero-cancellation design
    (Ki/Kp = R/L) for kappa_p in kp_span, padded by pad_x / pad_y decades."""
    out = {}
    for sp in SPACES:
        xs, ys = [], []
        for m in motors:
            for kp in kp_span:
                Kp = kp * m.lq / Ts; Ki = Kp * m.rs / m.lq
                x, y = from_raw(sp, Kp, Ki, m.lq, m.rs, Ts)
                xs.append(np.log10(x)); ys.append(np.log10(y))
        out[sp] = ((min(xs) - pad_x, max(xs) + pad_x), (min(ys) - pad_y, max(ys) + pad_y))
    return out
