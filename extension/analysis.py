"""
Capstone extension: from spatial root-cause analysis (RCA) to process optimization.

Runs EDA on data/wafer_site_data.csv, recovers the data-generating structure,
fits a controllable-feature surrogate, and prototypes three optimization problems:
  P1. Yield-aware zonal thickness correction (APC) under spec / chance constraints
  P2. Metrology sampling-plan optimization (where / how many sites to measure)
  P3. Yield-loss budget (which root cause is worth fixing) + hotspot inspection
Outputs extension/results.json consumed by extension/index.html.

Usage:  python extension/analysis.py
"""
import json, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LinearRegression, LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "results.json"
rng = np.random.default_rng(2026)
R = {}

# ----------------------------------------------------------------------------- data
df = pd.read_csv(ROOT / "data/wafer_site_data.csv").sort_values(["y", "x"]).reset_index(drop=True)
N = int(np.sqrt(len(df)))
df["r2"] = df.r ** 2                      # r = sqrt(x^2+y^2)/sqrt(2)  -> r2 in [0,1]
R["shape"] = {"rows": len(df), "cols": df.shape[1] - 1, "grid": N,
              "columns": [c for c in df.columns if c != "r2"]}

def grid(col):
    return df[col].values.reshape(N, N)

def down(a, k=8, how="mean"):
    n = a.shape[0] // k
    b = a[: n * k, : n * k].reshape(n, k, n, k)
    return (b.max(axis=(1, 3)) if how == "max" else b.mean(axis=(1, 3)))

def rnd(a, d=4):
    return np.round(np.asarray(a, dtype=float), d).tolist()

# ----------------------------------------------------------------------------- EDA
desc = df.drop(columns=["r2"]).describe().T
R["describe"] = {c: {k: round(float(desc.loc[c, k]), 4) for k in ["mean", "std", "min", "50%", "max"]}
                 for c in desc.index}
R["nunique"] = {c: int(df[c].nunique()) for c in df.columns if c != "r2"}
R["corr"] = {"cols": ["y", "r", "cd", "thickness", "hotspot", "E_true", "p_defect", "failure"]}
R["corr"]["m"] = rnd(df[R["corr"]["cols"]].corr().values, 3)

maps = {}
for c in ["thickness", "cd", "E_true", "p_defect", "failure"]:
    maps[c] = rnd(down(grid(c)), 4)
maps["hotspot"] = rnd(down(grid("hotspot_mask"), how="max"), 0)
gap = np.log(df.p95_mc / (1 - df.p95_mc)) - np.log(df.p50_mc / (1 - df.p50_mc))
maps["mc_gap"] = rnd(down(gap.values.reshape(N, N)), 4)
R["maps"] = maps

def hist(v, bins=40):
    h, e = np.histogram(v, bins=bins)
    return {"counts": h.tolist(), "edges": rnd(e, 4)}
R["hist"] = {c: hist(df[c]) for c in ["thickness", "cd", "E_true", "p_defect"]}
R["hist"]["hotspot_nonzero"] = hist(df.loc[df.hotspot_mask == 1, "hotspot"], 30)

# profiles
yb = pd.cut(df.y, 20); rb = pd.cut(df.r, 20)
R["profile_y"] = {"x": rnd(df.groupby(yb, observed=True).y.mean()),
                  "thickness": rnd(df.groupby(yb, observed=True).thickness.mean()),
                  "failure": rnd(df.groupby(yb, observed=True).failure.mean()),
                  "p": rnd(df.groupby(yb, observed=True).p_defect.mean())}
nh = df[df.hotspot_mask == 0]
rb2 = pd.cut(nh.r, 20)
R["profile_r"] = {"x": rnd(nh.groupby(rb2, observed=True).r.mean()),
                  "failure": rnd(nh.groupby(rb2, observed=True).failure.mean()),
                  "p": rnd(nh.groupby(rb2, observed=True).p_defect.mean())}
R["hotspot_stats"] = {
    "n": int(df.hotspot_mask.sum()),
    "rate": round(float(df.hotspot_mask.mean()), 4),
    "fail_rate_hot": round(float(df.loc[df.hotspot_mask == 1, "failure"].mean()), 4),
    "fail_rate_cold": round(float(df.loc[df.hotspot_mask == 0, "failure"].mean()), 4),
}
# complete spatial randomness check for hotspots: nearest-neighbour distance vs CSR
from scipy.spatial import cKDTree
hp = df.loc[df.hotspot_mask == 1, ["x", "y"]].values
d, _ = cKDTree(hp).query(hp, k=2)
area = 4.0
R["hotspot_stats"]["nn_obs"] = round(float(d[:, 1].mean()), 4)
R["hotspot_stats"]["nn_csr"] = round(float(0.5 / np.sqrt(len(hp) / area)), 4)
R["hotspot_stats"]["clark_evans"] = round(R["hotspot_stats"]["nn_obs"] / R["hotspot_stats"]["nn_csr"], 3)

# spatial autocorrelation (lag in grid steps, 1 step = 0.01005 in x units)
def acf(g, lags):
    g = g - g.mean()
    return [round(float(np.corrcoef(g[:, :-l].ravel(), g[:, l:].ravel())[0, 1]), 3) for l in lags]
lags = [1, 2, 5, 10, 15, 20, 30, 40, 60]
thk_res = grid("thickness") - np.polyval(np.polyfit(df.y, df.thickness, 1), grid("y"))
R["acf"] = {"lags": lags, "cd": acf(grid("cd"), lags), "thickness_resid": acf(thk_res, lags),
            "hotspot": acf(grid("hotspot"), lags)}
F = np.abs(np.fft.fftshift(np.fft.fft2(grid("cd") - grid("cd").mean())))
top = np.argsort(F.ravel())[::-1][:2]
R["cd_fft_peak"] = [[int(i) - N // 2, int(j) - N // 2] for i, j in zip(*np.unravel_index(top, F.shape))]

# ----------------------------------------------------------------------------- structure recovery
lp = -np.log(df.p_defect / (1 - df.p_defect))
R["E_is_neg_logit"] = round(float(np.corrcoef(lp, df.E_true)[0, 1]), 6)
Xs = ["cd", "thickness", "hotspot", "r2"]
lin = LinearRegression().fit(df[Xs], df.E_true)
E_res = df.E_true - lin.predict(df[Xs])
R["E_model"] = {"intercept": round(float(lin.intercept_), 4),
                "coef": {k: round(float(v), 4) for k, v in zip(Xs, lin.coef_)},
                "R2": round(float(lin.score(df[Xs], df.E_true)), 4),
                "resid_sd": round(float(E_res.std()), 4),
                "resid_acf": acf(E_res.values.reshape(N, N), lags)}
# variance contribution to logit (non-hotspot sites) -> how much each driver moves the outcome
nhm = df.hotspot_mask == 0
contrib = {k: float(np.std(lin.coef_[i] * df.loc[nhm, k])) for i, k in enumerate(Xs) if k != "hotspot"}
contrib["smooth_resid"] = float(E_res[nhm].std())
R["logit_sd_contrib"] = {k: round(v, 4) for k, v in contrib.items()}
thk_fit = LinearRegression().fit(df[["y"]], df.thickness)
R["thickness_model"] = {"intercept": round(float(thk_fit.intercept_), 4), "slope_y": round(float(thk_fit.coef_[0]), 4),
                        "R2": round(float(thk_fit.score(df[["y"]], df.thickness)), 4),
                        "resid_sd": round(float(thk_res.std()), 4)}
p50l = np.log(df.p50_mc / (1 - df.p50_mc))
m50 = LinearRegression().fit(df[["y", "r2"]], p50l)
R["mc_model"] = {"coef_y": round(float(m50.coef_[0]), 4), "coef_r2": round(float(m50.coef_[1]), 4),
                 "R2": round(float(m50.score(df[["y", "r2"]], p50l)), 4),
                 "gap_mean": round(float(gap.mean()), 4)}

# ----------------------------------------------------------------------------- surrogate (no leakage)
# Only controllable / observable inputs. E_true is excluded: it is -logit(p_defect), i.e. the target itself.
Fs = ["cd", "thickness", "hotspot", "r2"]
mu, sd = df[Fs].mean().values, df[Fs].std().values

def fit_logit(Xr, yv):
    """Fit on standardised inputs (cd has sd≈0.005, otherwise lbfgs stalls), return raw-scale coefficients."""
    m = LogisticRegression(C=1e6, max_iter=5000).fit((Xr - mu) / sd, yv)
    w = m.coef_[0] / sd
    return np.r_[m.intercept_[0] - np.sum(w * mu), w]

beta_hat = fit_logit(df[Fs].values, df.failure.values)
boot = []
for b in range(200):
    idx = rng.integers(0, len(df), len(df))
    boot.append(fit_logit(df[Fs].values[idx], df.failure.values[idx]))
boot = np.array(boot)
truth = np.r_[-lin.intercept_, -lin.coef_]          # logit(p) = -E
R["surrogate"] = {"names": ["intercept"] + Fs,
                  "est": rnd(beta_hat, 4),
                  "lo": rnd(np.percentile(boot, 2.5, axis=0), 4),
                  "hi": rnd(np.percentile(boot, 97.5, axis=0), 4),
                  "truth": rnd(truth, 4)}
beta_s = beta_hat   # surrogate used by optimizer

# ----------------------------------------------------------------------------- yield model
# Hypothesis H1 (label polarity): failure==1 / p_defect is P(site is GOOD).  Yield = mean p.
# H0 (literal): p is P(defect). Every result below is reported under both readings.
x = df.x.values; y = df.y.values; r2 = df.r2.values
thk0 = df.thickness.values; E0 = df.E_true.values
c_thk = lin.coef_[1]                      # dE/dthickness  (~ -1)

def p_true(dthk):
    """Ground-truth site probability after changing thickness by dthk (generator recovered above)."""
    return expit(-(E0 + c_thk * dthk))

def oos(t, lsl, usl):
    return float(np.mean((t < lsl) | (t > usl)))

# actuators: 5 radial zones (multi-zone heater / CMP pressure ring) + x/y tilt
centers = np.array([0.0, 0.25, 0.5, 0.75, 1.0]); width = 0.16
rr = df.r.values
def basis(rv, xv, yv):
    B = [np.exp(-0.5 * ((rv - c) / width) ** 2) for c in centers]
    return np.column_stack(B + [xv, yv])
B_full = basis(rr, x, y)
K = B_full.shape[1]
R["actuators"] = {"names": [f"zone{i+1} (r≈{c:.2f})" for i, c in enumerate(centers)] + ["tilt-x", "tilt-y"]}
rprof = np.linspace(0, 1, 41)
R["actuators"]["radial_profiles"] = {"r": rnd(rprof, 3),
                                     "zones": [rnd(np.exp(-0.5 * ((rprof - c) / width) ** 2), 3) for c in centers]}

sub = (np.arange(N)[:, None] % 4 == 0) & (np.arange(N)[None, :] % 4 == 0)
sub = sub.ravel()
LSL, USL, TGT = 0.35, 0.65, 0.50
SIG = R["thickness_model"]["resid_sd"]       # uncorrectable site noise -> chance-constraint margin
UMAX = 0.25

def smooth_thk(coefs, Bm):
    # smooth (correctable) part of thickness from a fitted fingerprint: piston + tilt-y + tilt-x + bowl
    return Bm @ coefs

def solve(t_smooth_sub, B_sub, mode, r2_sub, hot_sub, cd_sub, delta=0.01, z=2.0, beta=beta_s, lsl=LSL, usl=USL):
    """Return actuator vector u.
    mode 'uniform' : classic APC, min sum (t+Bu-T)^2
    mode 'yield'   : max mean surrogate yield s.t. chance-constrained spec and mean-thickness window."""
    if mode == "uniform":
        res = minimize(lambda u: np.mean((t_smooth_sub + B_sub @ u - TGT) ** 2), np.zeros(K),
                       jac=lambda u: 2 * B_sub.T @ (t_smooth_sub + B_sub @ u - TGT) / len(t_smooth_sub),
                       bounds=[(-UMAX, UMAX)] * K, method="L-BFGS-B")
        return res.x
    b0, bcd, bt, bh, br = beta
    base = b0 + bcd * cd_sub + bh * hot_sub + br * r2_sub
    def f(u):
        t = t_smooth_sub + B_sub @ u
        p = expit(base + bt * t)
        return -p.mean(), -(B_sub.T @ (p * (1 - p) * bt)) / len(p)
    m = z * SIG
    cons = [
        {"type": "ineq", "fun": lambda u: (t_smooth_sub + B_sub @ u) - (lsl + m), "jac": lambda u: B_sub},
        {"type": "ineq", "fun": lambda u: (usl - m) - (t_smooth_sub + B_sub @ u), "jac": lambda u: -B_sub},
        {"type": "ineq", "fun": lambda u: delta - (np.mean(t_smooth_sub + B_sub @ u) - TGT),
         "jac": lambda u: -B_sub.mean(0)},
        {"type": "ineq", "fun": lambda u: delta + (np.mean(t_smooth_sub + B_sub @ u) - TGT),
         "jac": lambda u: B_sub.mean(0)},
    ]
    res = minimize(f, np.zeros(K), jac=True, bounds=[(-UMAX, UMAX)] * K, constraints=cons,
                   method="SLSQP", options={"maxiter": 300, "ftol": 1e-10})
    return res.x

# fingerprint of THIS wafer from full metrology (oracle-ish): smooth thickness = fitted plane+bowl
FP = np.column_stack([np.ones_like(x), x, y, r2])
fp_coef = np.linalg.lstsq(FP, thk0, rcond=None)[0]
t_smooth = FP @ fp_coef
R["fingerprint"] = {"names": ["piston", "tilt-x", "tilt-y", "bowl(r²)"], "coef": rnd(fp_coef, 4)}


def evaluate(u, label):
    dt = B_full @ u
    t_new = thk0 + dt
    p = p_true(dt)
    return {"scenario": label,
            "yield_H1": round(float(p.mean()) * 100, 3),
            "defect_H0": round(float(p.mean()) * 100, 3),
            "oos": round(oos(t_new, LSL, USL) * 100, 3),
            "mean_t": round(float(t_new.mean()), 4),
            "std_t": round(float(t_new.std()), 4),
            "range_t": round(float(np.percentile(t_new, 99.5) - np.percentile(t_new, 0.5)), 4),
            "u": rnd(u, 4)}

u0 = np.zeros(K)
u_uni = solve(t_smooth[sub], B_full[sub], "uniform", r2[sub], np.zeros(sub.sum()), df.cd.values[sub])
u_yld = solve(t_smooth[sub], B_full[sub], "yield", r2[sub], np.zeros(sub.sum()), df.cd.values[sub])
# H0 reading: minimise p instead (flip sign of beta)
u_h0 = solve(t_smooth[sub], B_full[sub], "yield", r2[sub], np.zeros(sub.sum()), df.cd.values[sub], beta=-beta_s)
# hotspot-free reference: what if hotspots eliminated (inspection + particle control), no thickness change
p_nohot = expit(-(E0 - lin.coef_[2] * df.hotspot.values))

scen = [evaluate(u0, "S0 현재 (보정 없음)"),
        evaluate(u_uni, "S1 기존 APC: 균일도 목표"),
        evaluate(u_yld, "S2 수율 인지 APC (H1)"),
        evaluate(u_h0, "S2' 수율 인지 APC (H0 해석)")]
R["P1"] = {"spec": {"LSL": LSL, "USL": USL, "target": TGT, "sigma": SIG, "z": 2.0, "delta": 0.01, "umax": UMAX},
           "scenarios": scen}
for s, u in zip(R["P1"]["scenarios"], [u0, u_uni, u_yld, u_h0]):
    s["dt_map"] = rnd(down((B_full @ u).reshape(N, N)), 4)
    s["p_map"] = rnd(down(p_true(B_full @ u).reshape(N, N)), 4)
    tr = thk0 + B_full @ u
    s["t_radial"] = rnd(pd.Series(tr).groupby(pd.cut(rr, 20), observed=True).mean().values, 4)
    s["t_y"] = rnd(pd.Series(tr).groupby(pd.cut(y, 20), observed=True).mean().values, 4)
R["P1"]["radial_x"] = rnd(pd.Series(rr).groupby(pd.cut(rr, 20), observed=True).mean().values, 3)
R["P1"]["y_x"] = rnd(pd.Series(y).groupby(pd.cut(y, 20), observed=True).mean().values, 3)

# Pareto: mean-thickness window delta (how far film target may move) vs yield; and spec width
pareto = []
for delta in [0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10]:
    u = solve(t_smooth[sub], B_full[sub], "yield", r2[sub], np.zeros(sub.sum()), df.cd.values[sub], delta=delta)
    e = evaluate(u, f"δ={delta}")
    pareto.append({"delta": delta, "yield": e["yield_H1"], "oos": e["oos"], "mean_t": e["mean_t"]})
R["P1"]["pareto_delta"] = pareto
zsweep = []
for z in [0.0, 1.0, 1.5, 2.0, 2.5, 3.0]:
    u = solve(t_smooth[sub], B_full[sub], "yield", r2[sub], np.zeros(sub.sum()), df.cd.values[sub], delta=0.05, z=z)
    e = evaluate(u, f"z={z}")
    zsweep.append({"z": z, "yield": e["yield_H1"], "oos": e["oos"]})
R["P1"]["chance_sweep"] = zsweep

# Robust: optimise with each bootstrap surrogate, evaluate on truth -> sensitivity to model error
rob = []
for bvec in boot[:40]:
    u = solve(t_smooth[sub], B_full[sub], "yield", r2[sub], np.zeros(sub.sum()), df.cd.values[sub], beta=bvec)
    rob.append(evaluate(u, "boot")["yield_H1"])
R["P1"]["robust_boot"] = {"mean": round(float(np.mean(rob)), 3), "p5": round(float(np.percentile(rob, 5)), 3),
                          "p95": round(float(np.percentile(rob, 95)), 3)}

# ----------------------------------------------------------------------------- P3 yield loss budget
p_now = p_true(np.zeros_like(thk0))
flat = TGT - thk0 + (thk0 - t_smooth)          # flatten smooth part to target, keep noise
budget = [
    {"factor": "현재 수율", "value": round(float(p_now.mean()) * 100, 3)},
    {"factor": "Hotspot 제거", "value": round(float((p_nohot - p_now).mean()) * 100, 3)},
    {"factor": "Edge 효과(r²) 제거", "value": round(float((expit(-(E0 - lin.coef_[3] * r2 + lin.coef_[3] * r2.mean())) - p_now).mean()) * 100, 3)},
    {"factor": "CD fingerprint 제거", "value": round(float((expit(-(E0 - lin.coef_[0] * (df.cd.values - df.cd.mean()))) - p_now).mean()) * 100, 3)},
    {"factor": "두께 tilt 제거", "value": round(float((expit(-(E0 + c_thk * (TGT - t_smooth + 0))) - p_now).mean()) * 100, 3)},
    {"factor": "잔차 smooth field 제거", "value": round(float((expit(-(E0 - E_res.values)) - p_now).mean()) * 100, 3)},
]
R["P3"] = {"budget": budget}
# hotspot inspection: hotspots are CSR -> spatial sampling cannot target them; detection prob = coverage.
cov = np.linspace(0, 1, 11)
loss_per_hot = float((p_nohot - p_now)[df.hotspot_mask == 1].mean())
R["P3"]["hot_loss_per_site"] = round(loss_per_hot, 4)
R["P3"]["coverage_curve"] = {"coverage": rnd(cov, 2),
                             "recovered_pp": rnd(cov * float((p_nohot - p_now).mean()) * 100, 3)}

# ----------------------------------------------------------------------------- P2 metrology sampling
# Wafer-to-wafer simulator calibrated on this wafer; spreads are ASSUMPTIONS (documented in the report).
SPREAD = np.array([0.02, 0.05, 0.05, 0.05])      # piston, tilt-x, tilt-y, bowl
def sim_wafer():
    c = fp_coef + rng.normal(0, SPREAD)
    noise = rng.normal(0, SIG, len(x))
    return c, FP @ c + noise

cand = np.where(sub)[0]                           # candidate measurement sites (50x50)
def d_opt(n):
    """Greedy D-optimal design for the 4-term fingerprint model."""
    Fc = FP[cand]; chosen = []
    M = 1e-6 * np.eye(4)
    for _ in range(n):
        Minv = np.linalg.inv(M)
        gain = np.einsum("ij,jk,ik->i", Fc, Minv, Fc)
        gain[chosen] = -1
        k = int(np.argmax(gain)); chosen.append(k)
        M = M + np.outer(Fc[k], Fc[k])
    return cand[chosen]

def nearest(px, py):
    return [int(np.argmin((x - a) ** 2 + (y - b) ** 2)) for a, b in zip(px, py)]
def ring_plan(radii_counts):
    px, py = [0.0], [0.0]
    for rad, n in radii_counts:
        th = np.linspace(0, 2 * np.pi, n, endpoint=False)
        px += list(rad * np.cos(th)); py += list(rad * np.sin(th))
    return nearest(px, py)
g7 = np.linspace(-0.9, 0.9, 7)
plans = {
    "Random-40 (기존 연구)": None,
    "Std 9pt (center+2 rings)": ring_plan([(0.45, 4), (0.9, 4)]),
    "Std 13pt": ring_plan([(0.45, 4), (0.9, 8)]),
    "Grid 49pt": nearest(np.repeat(g7, 7), np.tile(g7, 7)),
    "Center-heavy 9pt": ring_plan([(0.2, 4), (0.4, 4)]),
    "D-opt 5pt": list(d_opt(5)),
    "D-opt 9pt": list(d_opt(9)),
    "D-opt 13pt": list(d_opt(13)),
}
R["P2"] = {"spread": SPREAD.tolist(), "plans": {}}
for name, idx in plans.items():
    if idx is not None:
        R["P2"]["plans"][name] = {"x": rnd(x[idx], 3), "y": rnd(y[idx], 3), "n": len(idx)}
R["P2"]["plans"]["Random-40 (기존 연구)"] = {"x": [], "y": [], "n": 40}

NW = 60
t0 = time.time()
rows = {k: {"rmse": [], "yield": [], "oos": []} for k in plans}
oracle = {"yield": [], "oos": []}
nocorr = {"yield": [], "oos": []}
for w in range(NW):
    c_true, t_w = sim_wafer()
    hot = (rng.random(len(x)) < R["hotspot_stats"]["rate"]) * rng.choice(df.loc[df.hotspot_mask == 1, "hotspot"].values, len(x))
    E_w = lin.intercept_ + lin.coef_[0] * df.cd.values + lin.coef_[1] * t_w + lin.coef_[2] * hot + lin.coef_[3] * r2 + E_res.values
    def realised(u):
        tt = t_w + B_full @ u
        return float(expit(-(E_w + c_thk * (B_full @ u))).mean()) * 100, oos(tt, LSL, USL) * 100
    ts = FP @ c_true
    y_, o_ = realised(np.zeros(K)); nocorr["yield"].append(y_); nocorr["oos"].append(o_)
    u = solve(ts[sub], B_full[sub], "yield", r2[sub], np.zeros(sub.sum()), df.cd.values[sub])
    y_, o_ = realised(u); oracle["yield"].append(y_); oracle["oos"].append(o_)
    for name, idx in plans.items():
        ii = rng.choice(len(x), 40, replace=False) if idx is None else np.array(idx)
        meas = t_w[ii] + rng.normal(0, 0.005, len(ii))          # metrology tool noise
        ch = np.linalg.lstsq(FP[ii], meas, rcond=None)[0]
        est = FP @ ch
        rows[name]["rmse"].append(float(np.sqrt(np.mean((est - ts) ** 2))))
        u = solve(est[sub], B_full[sub], "yield", r2[sub], np.zeros(sub.sum()), df.cd.values[sub])
        y_, o_ = realised(u); rows[name]["yield"].append(y_); rows[name]["oos"].append(o_)
R["P2"]["n_wafers"] = NW
R["P2"]["oracle"] = {k: round(float(np.mean(v)), 3) for k, v in oracle.items()}
R["P2"]["nocorr"] = {k: round(float(np.mean(v)), 3) for k, v in nocorr.items()}
R["P2"]["results"] = [{"plan": k, "n": (40 if plans[k] is None else len(plans[k])),
                       "rmse": round(float(np.mean(v["rmse"])), 4),
                       "rmse_p95": round(float(np.percentile(v["rmse"], 95)), 4),
                       "yield": round(float(np.mean(v["yield"])), 3),
                       "oos": round(float(np.mean(v["oos"])), 3),
                       "oos_p95": round(float(np.percentile(v["oos"], 95)), 3)} for k, v in rows.items()]
# budget curve: D-opt n vs RMSE (analytic-ish via simulation, cheap: no optimisation)
curve = []
for n in [4, 5, 6, 8, 10, 13, 17, 25, 40]:
    idx = d_opt(n); er = []; erR = []
    for w in range(80):
        c_true, t_w = sim_wafer(); ts = FP @ c_true
        meas = t_w[idx] + rng.normal(0, 0.005, n)
        er.append(np.sqrt(np.mean((FP @ np.linalg.lstsq(FP[idx], meas, rcond=None)[0] - ts) ** 2)))
        ii = rng.choice(len(x), n, replace=False)
        meas = t_w[ii] + rng.normal(0, 0.005, n)
        erR.append(np.sqrt(np.mean((FP @ np.linalg.lstsq(FP[ii], meas, rcond=None)[0] - ts) ** 2)))
    curve.append({"n": n, "dopt": round(float(np.mean(er)), 4), "random": round(float(np.mean(erR)), 4)})
R["P2"]["budget_curve"] = curve
R["runtime_s"] = round(time.time() - t0, 1)

OUT.write_text(json.dumps(R, ensure_ascii=False))
print("wrote", OUT, f"{OUT.stat().st_size/1e3:.0f} kB")
for s in scen: print({k: v for k, v in s.items() if k not in ("dt_map", "p_map", "t_radial", "t_y")})
print("pareto", pareto); print("chance", zsweep); print("robust", R["P1"]["robust_boot"])
print("budget", budget)
print("P2", R["P2"]["oracle"], R["P2"]["nocorr"]); [print(r) for r in R["P2"]["results"]]
print("curve", curve); print("surrogate", R["surrogate"])
