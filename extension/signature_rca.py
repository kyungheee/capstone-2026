"""
Pilot for the RCA extension: signature-based module attribution from the defect map alone.

Question: given only the pass/fail map (no metrology), which process-module signature explains it?
Signature library (each maps to a process module):
  tilt      : x, y                      -> deposition / CMP tool tilt
  edge      : r^2                       -> edge / radial process (etch, bevel)
  higher    : x^2-y^2, xy, r^2 x, r^2 y -> other low-order tool fingerprints
  field     : sin/cos at the cd FFT peaks -> lithography exposure-field signature
Each group is tested with a likelihood-ratio test (LRT) in a logistic model, at several site budgets.
Ground truth (recovered generator): tilt (via thickness) and edge are real; field (cd) is negligible.

Usage: python extension/signature_rca.py
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[1]
rng = np.random.default_rng(11)
df = pd.read_csv(ROOT / "data/wafer_site_data.csv")
x, y = df.x.values, df.y.values
r2 = (x**2 + y**2) / 2
groups = {
    "tilt": np.column_stack([x, y]),
    "edge": r2[:, None],
    "higher": np.column_stack([x**2 - y**2, x * y, r2 * x, r2 * y]),
    "field": np.column_stack([f(np.pi * (a * x + b * y)) for a, b in [(5, 1), (5, -1), (4, 3), (4, -3)] for f in (np.sin, np.cos)]),
}
module = {"tilt": "성막·CMP tilt", "edge": "edge·반경 공정", "higher": "기타 저차 시그니처", "field": "노광 필드 패턴"}
Y = df.failure.values


def fit(cols, idx):
    X = sm.add_constant(np.column_stack(cols)[idx]) if cols else np.ones((len(idx), 1))
    return sm.Logit(Y[idx], X).fit(disp=0)


res = []
for n in [40000, 10000, 4000, 1000]:
    reps = 1 if n == 40000 else 30
    stats = {g: [] for g in groups}
    for _ in range(reps):
        idx = np.arange(len(Y)) if n == 40000 else rng.choice(len(Y), n, replace=False)
        full = fit(list(groups.values()), idx)
        for g in groups:
            red = fit([v for k, v in groups.items() if k != g], idx)
            lr = 2 * (full.llf - red.llf)
            stats[g].append(chi2.sf(lr, groups[g].shape[1]))
    for g in groups:
        pv = np.array(stats[g])
        res.append({"n": n, "group": g, "module": module[g], "p_median": float(np.median(pv)),
                    "detect_rate": float(np.mean(pv < 0.01))})
        print(f"n={n:6d} {g:7s} median p={np.median(pv):.2e}  detected(p<0.01)={np.mean(pv < 0.01):.2f}")
(Path(__file__).parent / "signature_results.json").write_text(json.dumps(res))

# ---- same tests when metrology is fused (thickness, cd, hotspot measured at the same sites)
meas = {"thickness": df.thickness.values[:, None], "cd": df.cd.values[:, None],
        "hotspot": df.hotspot.values[:, None], "edge": r2[:, None]}
res2 = []
for n in [40000, 10000, 4000, 1000]:
    reps = 1 if n == 40000 else 30
    stats = {g: [] for g in meas}
    for _ in range(reps):
        idx = np.arange(len(Y)) if n == 40000 else rng.choice(len(Y), n, replace=False)
        full = fit(list(meas.values()), idx)
        for g in meas:
            red = fit([v for k, v in meas.items() if k != g], idx)
            stats[g].append(chi2.sf(2 * (full.llf - red.llf), 1))
    for g in meas:
        pv = np.array(stats[g])
        res2.append({"n": n, "var": g, "p_median": float(np.median(pv)), "detect_rate": float(np.mean(pv < 0.01))})
        print(f"[fused] n={n:6d} {g:9s} median p={np.median(pv):.2e}  detected={np.mean(pv < 0.01):.2f}")
(Path(__file__).parent / "signature_results.json").write_text(json.dumps({"map_only": res, "fused": res2}))
