"""
Reproduce the capstone data pipeline (src/capstone_final.ipynb @ 55fe618):
shuffle 40,000 sites -> 1,000 virtual wafers x 40 points -> 30x30 grid -> ordinary Kriging (spherical,
preserve_original=True) for feature channels; label = cell failure_mean >= mean over occupied cells, 0 elsewhere.

Differences from the notebook (documented):
  * grid bins are fixed on [-1, 1] instead of pd.cut on each wafer's own range (keeps (i, j) comparable across wafers)
  * shuffle seed is ours (the original df_shuffled_with_wafer_id.csv is not in the repo)
Also stores the measured-cell mask, so we can test how much the model relies on "where we measured".

Sampling modes (env TAG):
  TAG=fixed40 : the notebook's scheme, one shuffle cut into 1,000 wafers x 40 points (a partition of the grid)
  TAG=random  : each wafer independently draws n_w ~ Uniform{NMIN..NMAX} distinct sites from the 40,000
                (sites can reappear in other wafers). Varies sampling density and point sets per wafer.

  TAG=dense   : same wafers as `random`; the target Y is the wafer's own failure labels kriged into a
                failure-rate field defined at every cell. The old sparse label is kept as Ylab.
                NOTE: writing raw values back is switched off here, but pykrige's default exact_values=True
                already returns the data value at each data location, so the measured-cell jumps remain
                in the inputs (checked: same jump ratio as `random`). The only effective change is the target.

Usage: TAG=random NMIN=20 NMAX=200 python extension/attribution/prep.py   -> dataset_<TAG>.npz
"""
import os
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from pykrige.ok import OrdinaryKriging

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
TAG = os.environ.get("TAG", "fixed40")
NMIN, NMAX, NWAF = int(os.environ.get("NMIN", 20)), int(os.environ.get("NMAX", 200)), int(os.environ.get("NWAF", 1000))
OUT = Path(__file__).resolve().parent / f"dataset_{TAG}.npz"
H = W = 30
rng = np.random.default_rng(42)

base = pd.read_csv(ROOT / "data/wafer_site_data.csv")
if TAG == "fixed40":
    df = base.iloc[rng.permutation(len(base))].reset_index(drop=True)
    df["wafer_id"] = np.arange(len(df)) // 40
else:
    sizes = rng.integers(NMIN, NMAX + 1, NWAF)
    parts = [base.iloc[rng.choice(len(base), n, replace=False)].assign(wafer_id=w) for w, n in enumerate(sizes)]
    df = pd.concat(parts, ignore_index=True)
edges = np.linspace(-1, 1, W + 1)
df["gx"] = np.clip(np.digitize(df.x, edges) - 1, 0, W - 1)
df["gy"] = np.clip(np.digitize(df.y, edges) - 1, 0, H - 1)

FEATS = [("cd", "mean", "cd_mean"), ("thickness", "mean", "thickness_mean"),
         ("hotspot", "sum", "hotspot_sum"), ("E_true", "sum", "E_sum")]


PRESERVE = TAG != "dense"


def krige(gx, gy, z):
    if len(z) < 2:
        return np.zeros((H, W), np.float32)
    if np.unique(z).size == 1:
        return np.full((H, W), z[0], np.float32)
    ok = OrdinaryKriging(gx.astype(float), gy.astype(float), z.astype(float), variogram_model="spherical",
                         verbose=False, enable_plotting=False)
    zg, _ = ok.execute("grid", np.arange(W, dtype=float), np.arange(H, dtype=float))
    zg = np.asarray(zg, np.float32)
    if PRESERVE:
        zg[gy, gx] = z                                 # preserve_original=True (capstone setting)
    return zg


X, Y, M, P, YL = [], [], [], [], []
for wid, d in df.groupby("wafer_id"):
    g = d.groupby(["gx", "gy"]).agg(cd_mean=("cd", "mean"), thickness_mean=("thickness", "mean"),
                                     hotspot_sum=("hotspot", "sum"), E_sum=("E_true", "sum"),
                                     failure_mean=("failure", "mean"), p_mean=("p_defect", "mean")).reset_index()
    g["is_defect"] = (g.failure_mean >= g.failure_mean.mean()).astype(int)
    gx, gy = g.gx.values, g.gy.values
    X.append(np.stack([krige(gx, gy, g[c].values) for _, _, c in FEATS]))
    y = np.zeros((H, W), np.float32); y[gy, gx] = g.is_defect.values
    YL.append(y)
    Y.append(np.clip(krige(gx, gy, g.failure_mean.values.astype(float)), 0, 1) if TAG == "dense" else y)
    m = np.zeros((H, W), np.float32); m[gy, gx] = 1; M.append(m)
    p = np.full((H, W), np.nan, np.float32); p[gy, gx] = g.p_mean.values; P.append(p)
    if wid % 200 == 0:
        print("wafer", wid)

X, Y, M, P, YL = map(np.stack, (X, Y, M, P, YL))
n_pts = df.groupby("wafer_id").size().values
np.savez_compressed(OUT, X=X, Y=Y, M=M, P=P, Ylab=YL, n_pts=n_pts, feats=[c for _, _, c in FEATS])
print("saved", OUT, X.shape, "points/wafer", n_pts.min(), "-", n_pts.max(), "mean", n_pts.mean(), "measured cells/wafer", M.sum((1, 2)).mean(), "label=1 share of measured",
      YL.sum() / M.sum(), "| target mean", Y.mean(), "target sd", Y.std())
