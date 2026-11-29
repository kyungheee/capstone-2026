"""
Pipeline-level Shapley: the model is G = CNN o Kriging applied to the RAW measured cell values.
A channel that is 'absent' gets its measured values replaced by draws from the population of measured
values of that channel (same locations), and the map is re-kriged. Measurement locations never move,
so the attribution cannot pick up the 'where did we measure' artefact.

Usage: python extension/attribution/attrib_pipeline.py  -> attrib_pipeline.json
"""
import itertools, json, warnings
from math import factorial
from pathlib import Path
import numpy as np
import torch
from pykrige.ok import OrdinaryKriging
from train import FCN
from attrib import TRUE_SLOPE, TRUE_LOC_THK, load, logit

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
import os
TAG = os.environ.get("TAG", "fixed40")
torch.set_grad_enabled(False)
rng = np.random.default_rng(1)
d = np.load(HERE / f"dataset_{TAG}.npz", allow_pickle=True)
X, M = d["X"], d["M"]
feats = list(d["feats"])
va = np.load(HERE / f"split_{TAG}.npz")["va"]
H = W = 30
K = 4
NW = 120                                      # validation wafers used (kriging cost)


def krige(gx, gy, z):
    if np.unique(z).size == 1:
        return np.full((H, W), z[0], np.float32)
    ok = OrdinaryKriging(gx.astype(float), gy.astype(float), z.astype(float), variogram_model="spherical",
                         verbose=False, enable_plotting=False)
    zg = np.asarray(ok.execute("grid", np.arange(W, dtype=float), np.arange(H, dtype=float))[0], np.float32)
    if TAG != "dense":
        zg[gy, gx] = z                                 # preserve_original (capstone setting)
    return zg


def run(name):
    model, chans = load(name)
    names = [feats[c] for c in chans]; C = len(chans)
    tr = np.setdiff1d(np.arange(len(X)), va)
    pool = [X[tr][:, c][M[tr] == 1] for c in chans]          # population of measured values per channel
    wafers = va[:NW]
    coal = list(itertools.product([0, 1], repeat=C))
    phi = np.zeros((NW, C, H, W)); devs = np.zeros((NW, C, H, W)); ms = M[wafers] == 1
    for wi, w in enumerate(wafers):
        gy, gx = np.where(M[w] == 1)
        raw = [X[w, c][gy, gx] for c in chans]
        draws = [[rng.choice(pool[k], len(gx)) for _ in range(K)] for k in range(C)]
        kr_raw = [krige(gx, gy, raw[k]) for k in range(C)]
        kr_ref = [[krige(gx, gy, draws[k][j]) for j in range(K)] for k in range(C)]
        batch = []
        for S in coal:
            for j in range(K):
                batch.append(np.stack([kr_raw[k] if S[k] else kr_ref[k][j] for k in range(C)]))
        out = logit(model, np.stack(batch)).reshape(len(coal), K, H, W).mean(1)
        v = {S: out[i] for i, S in enumerate(coal)}
        for c in range(C):
            for S in coal:
                if S[c]:
                    continue
                s = sum(S); wgt = factorial(s) * factorial(C - s - 1) / factorial(C)
                S1 = tuple(1 if i == c else S[i] for i in range(C))
                phi[wi, c] += wgt * (v[S1] - v[S])
        for k in range(C):
            devs[wi, k] = X[w, chans[k]] - pool[k].mean()
    res = {"model": name, "features": names, "n_wafers": NW,
           "unmeasured_share": {f: float(np.abs(phi[:, k])[~ms].sum() / np.abs(phi[:, k]).sum()) for k, f in enumerate(names)}}
    B = 300; fi = {}; dr = {}
    for k, f in enumerate(names):
        a = np.array([np.abs(phi[w, k][ms[w]]).mean() for w in range(NW)])
        def slope(ws):
            dv = np.concatenate([devs[w, k][ms[w]] for w in ws]); pv = np.concatenate([phi[w, k][ms[w]] for w in ws])
            return float((dv * pv).sum() / max((dv ** 2).sum(), 1e-12))
        bfi, bdr = [], []
        for _ in range(B):
            wb = rng.integers(0, NW, NW); bfi.append(a[wb].mean()); bdr.append(slope(wb))
        fi[f] = {"est": float(a.mean()), "lo": float(np.percentile(bfi, 2.5)), "hi": float(np.percentile(bfi, 97.5))}
        dr[f] = {"est": slope(range(NW)), "lo": float(np.percentile(bdr, 2.5)), "hi": float(np.percentile(bdr, 97.5)),
                 "truth": TRUE_SLOPE[f]}
    res["FI"] = fi; res["direction"] = dr
    # location: E[phi | measured] by y-band (rows) -> compare with true y-gradient for thickness
    loc = {}
    for k, f in enumerate(names):
        num = (phi[:, k] * ms).sum(0); den = ms.sum(0)
        L = np.where(den > 0, num / np.maximum(den, 1), np.nan)
        rows = np.array([np.nanmean(L[i]) for i in range(H)])
        boots = []
        for _ in range(B):
            wb = rng.integers(0, NW, NW)
            n_ = (phi[wb, k] * ms[wb]).sum(0); d_ = ms[wb].sum(0)
            Lb = np.where(d_ > 0, n_ / np.maximum(d_, 1), np.nan)
            boots.append([np.nanmean(Lb[i]) for i in range(H)])
        boots = np.array(boots); se = boots.std(0)
        q = float(np.percentile(np.max(np.abs(boots - rows) / np.maximum(se, 1e-9), 1), 95))
        entry = {"row_profile": np.round(rows, 4).tolist(), "lo": np.round(rows - q * se, 4).tolist(),
                 "hi": np.round(rows + q * se, 4).tolist(), "q_simul": q,
                 "sig_rows": int(((rows - q * se) > 0).sum() + ((rows + q * se) < 0).sum())}
        if f == "thickness_mean":
            entry["corr_truth_rows"] = float(np.corrcoef(rows, TRUE_LOC_THK[:, 0])[0, 1])
        loc[f] = entry
    res["location"] = loc
    return res


if __name__ == "__main__":
    out = [run("fcn_3ch"), run("fcn_4ch")]
    (HERE / f"attrib_pipeline_{TAG}.json").write_text(json.dumps(out))
    for r in out:
        print("\n=====", r["model"], "| |phi| share on unmeasured:", {k: round(v, 2) for k, v in r["unmeasured_share"].items()})
        for f in r["features"]:
            a, b = r["FI"][f], r["direction"][f]
            print(f"  {f:15s} FI {a['est']:.4f} [{a['lo']:.4f},{a['hi']:.4f}]  slope {b['est']:+.3f} [{b['lo']:+.3f},{b['hi']:+.3f}] truth {b['truth']}")
        for f, e in r["location"].items():
            print(f"  LOC {f:15s} significant y-rows {e['sig_rows']}/30", {k: round(v, 3) for k, v in e.items() if k.startswith("corr")})
