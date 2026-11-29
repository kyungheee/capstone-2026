"""
Upgraded Feature Impact / Location Impact vs. the original occlusion definitions.

Original (notebook cell 68):   I_c(s) = P_base(s) - P(x with channel c := 0)(s),  I(c) = mean_s I_c(s),
                               (i*, j*) = argmax_s I_c(s)   -- one wafer, probability scale.
Upgraded:
  phi_c(s)   interventional channel Shapley value on the logit scale, exact over all 2^C coalitions,
             absent channels drawn from K reference wafers (stays on the data distribution).
             Efficiency:  sum_c phi_c(s) = g(x)(s) - E_ref[g(x')(s)].
  Feature Impact   FI(c)  = E_w mean_{s in measured} |phi_c(s)|        (magnitude)
                   dir(c) = slope of phi_c(s) on x_c(s) - E[x_c]          (direction, logit per unit)
                   with wafer-bootstrap 95% CIs.
  Location Impact  L_c(s) = E_w[ phi_c(s) | s measured ]  with simultaneous (max-|t|) bootstrap band;
                   significant region R_c = { s : band excludes 0 };  argmax stability under bootstrap.
Ground truth: logit p_defect = 1.884 - 1.785 cd + 1.0 thickness - 2.5 hotspot - 0.463 r^2 (+ smooth eps).

Usage: python extension/attribution/attrib.py  -> attrib_results.json
"""
import json, itertools
from pathlib import Path
import numpy as np
import torch
from train import FCN

HERE = Path(__file__).resolve().parent
import os
TAG = os.environ.get("TAG", "fixed40")
torch.set_grad_enabled(False)
rng = np.random.default_rng(0)
d = np.load(HERE / f"dataset_{TAG}.npz", allow_pickle=True)
X, Y, M, P = d["X"], d["Y"], d["M"], d["P"]
feats = list(d["feats"])
va = np.load(HERE / f"split_{TAG}.npz")["va"]
H = W = 30
K = 8
TRUE_SLOPE = {"cd_mean": -1.785, "thickness_mean": 1.0, "hotspot_sum": -2.5, "E_sum": None}
gy = np.repeat(np.arange(H), W).reshape(H, W)
ycoord = -1 + (gy + 0.5) * 2 / H                 # row index = y bin
TRUE_LOC_THK = 1.0 * 0.2 * ycoord                # beta_t * E[thickness - mean | y]  (thickness = .5 + .2 y)


def load(name):
    ck = torch.load(HERE / f"{name}_{TAG}.pt")
    m = FCN(len(ck["chans"])); m.load_state_dict(ck["state"]); m.eval()
    return m, ck["chans"]


def logit(model, x):
    return model(torch.tensor(x, dtype=torch.float32))[:, 0].numpy()


def occlusion(model, xs):
    """original definition, probability scale, channel := 0"""
    base = 1 / (1 + np.exp(-logit(model, xs)))
    out = []
    for c in range(xs.shape[1]):
        xo = xs.copy(); xo[:, c] = 0
        out.append(base - 1 / (1 + np.exp(-logit(model, xo))))
    return np.stack(out, 1)                                         # (n, C, H, W)


def shapley(model, xs, ref_pool):
    n, C = xs.shape[:2]
    coal = list(itertools.product([0, 1], repeat=C))
    v = {}
    refs = ref_pool[rng.integers(0, len(ref_pool), (n, K))]       # (n, K, C, H, W)
    for S in coal:
        keep = np.array(S, bool)
        xx = np.where(keep[None, None, :, None, None], xs[:, None], refs)
        v[S] = logit(model, xx.reshape(n * K, C, H, W)).reshape(n, K, H, W).mean(1)
    from math import factorial
    phi = np.zeros((n, C, H, W))
    for c in range(C):
        for S in coal:
            if S[c]:
                continue
            s = sum(S); w = factorial(s) * factorial(C - s - 1) / factorial(C)
            S1 = tuple(1 if i == c else S[i] for i in range(C))
            phi[:, c] += w * (v[S1] - v[S])
    eff = np.abs(phi.sum(1) - (v[tuple([1] * C)] - v[tuple([0] * C)])).max()
    return phi, eff


def run(name):
    model, chans = load(name)
    names = [feats[c] for c in chans]
    xs = X[va][:, chans]; ms = M[va] == 1
    ref_pool = X[np.setdiff1d(np.arange(len(X)), va)][:, chans]
    occ = occlusion(model, xs)
    phi, eff = shapley(model, xs, ref_pool)
    mu = ref_pool.mean((0, 2, 3))
    res = {"model": name, "features": names, "efficiency_max_err": float(eff)}

    # ---------- original numbers (single wafer, as in the notebook) and wafer-averaged
    i150 = 150 % len(va)
    res["occ_single"] = {f: float(occ[i150, k].mean()) for k, f in enumerate(names)}
    res["occ_single_loc"] = {f: list(map(int, np.unravel_index(occ[i150, k].argmax(), (H, W)))) for k, f in enumerate(names)}
    res["occ_avg"] = {f: float(occ[:, k].mean()) for k, f in enumerate(names)}
    res["occ_share_unmeasured"] = {f: float(np.abs(occ[:, k])[~ms].sum() / np.abs(occ[:, k]).sum()) for k, f in enumerate(names)}
    res["zero_distance_sd"] = {f: float(abs(mu[k]) / ref_pool[:, k].std()) for k, f in enumerate(names)}

    # ---------- upgraded feature impact with wafer bootstrap
    B = 300
    fi, dr = {}, {}
    for k, f in enumerate(names):
        a = np.array([np.abs(phi[w, k][ms[w]]).mean() for w in range(len(va))])
        dev = np.concatenate([(xs[w, k][ms[w]] - mu[k]) for w in range(len(va))])
        ph = np.concatenate([phi[w, k][ms[w]] for w in range(len(va))])
        wid = np.concatenate([[w] * ms[w].sum() for w in range(len(va))])
        def slope(sel):
            dv, pv = dev[sel], ph[sel]
            return float((dv * pv).sum() / max((dv ** 2).sum(), 1e-12))
        bs_fi, bs_dr = [], []
        for _ in range(B):
            wb = rng.integers(0, len(va), len(va))
            bs_fi.append(a[wb].mean())
            sel = np.concatenate([np.where(wid == w)[0] for w in wb])
            bs_dr.append(slope(sel))
        fi[f] = {"est": float(a.mean()), "lo": float(np.percentile(bs_fi, 2.5)), "hi": float(np.percentile(bs_fi, 97.5))}
        dr[f] = {"est": slope(np.arange(len(dev))), "lo": float(np.percentile(bs_dr, 2.5)),
                 "hi": float(np.percentile(bs_dr, 97.5)), "truth": TRUE_SLOPE[f]}
        res["unmeasured_share_phi"] = res.get("unmeasured_share_phi", {})
        res["unmeasured_share_phi"][f] = float(np.abs(phi[:, k])[~ms].sum() / np.abs(phi[:, k]).sum())
    res["FI"] = fi; res["direction"] = dr

    # ---------- upgraded location impact: E[phi | measured], simultaneous bootstrap band
    loc = {}
    for k, f in enumerate(names):
        num = (phi[:, k] * ms).sum(0); den = ms.sum(0)
        L = np.where(den > 0, num / np.maximum(den, 1), np.nan)
        boots = []
        for _ in range(B):
            wb = rng.integers(0, len(va), len(va))
            n_ = (phi[wb, k] * ms[wb]).sum(0); d_ = ms[wb].sum(0)
            boots.append(np.where(d_ > 0, n_ / np.maximum(d_, 1), np.nan))
        boots = np.array(boots)
        se = np.nanstd(boots, 0)
        tmax = np.nanmax(np.abs(boots - L) / np.maximum(se, 1e-9), axis=(1, 2))
        q = float(np.percentile(tmax, 95))
        sig = (np.abs(L) - q * se) > 0
        # argmax stability of the ORIGINAL definition (wafer-averaged occlusion map) under bootstrap
        occ_map = occ[:, k].mean(0)
        am = np.unravel_index(np.nanargmax(occ_map), (H, W))
        am_b = [np.unravel_index(np.nanargmax(occ[wb, k].mean(0)), (H, W))
                for wb in (rng.integers(0, len(va), len(va)) for _ in range(100))]
        stab = float(np.mean([abs(a[0] - am[0]) <= 1 and abs(a[1] - am[1]) <= 1 for a in am_b]))
        # single-wafer argmax stability across wafers (what the report did)
        single = [np.unravel_index(occ[w, k].argmax(), (H, W)) for w in range(len(va))]
        uniq = len(set(single)) / len(single)
        entry = {"map": np.round(np.nan_to_num(L), 4).tolist(), "sig": sig.astype(int).tolist(),
                 "sig_share": float(sig.mean()), "q_simul": q,
                 "occ_map": np.round(occ_map, 4).tolist(), "occ_argmax": list(map(int, am)),
                 "occ_argmax_boot_stability": stab, "single_wafer_argmax_unique_share": uniq}
        if f == "thickness_mean":
            entry["corr_truth_shapley"] = float(np.corrcoef(np.nan_to_num(L).ravel(), TRUE_LOC_THK.ravel())[0, 1])
            entry["corr_truth_occ"] = float(np.corrcoef(occ_map.ravel(), TRUE_LOC_THK.ravel())[0, 1])
        loc[f] = entry
    res["location"] = loc
    return res


if __name__ == "__main__":
    out = [run("fcn_4ch"), run("fcn_3ch")]
    (HERE / f"attrib_results_{TAG}.json").write_text(json.dumps(out))
    for r in out:
        print("\n=====", r["model"], "efficiency err", f"{r['efficiency_max_err']:.2e}")
        print("zero-baseline distance (sd):", {k: round(v, 1) for k, v in r["zero_distance_sd"].items()})
        print("occlusion single wafer I(c):", {k: round(v, 4) for k, v in r["occ_single"].items()}, r["occ_single_loc"])
        print("occlusion wafer-avg I(c):  ", {k: round(v, 4) for k, v in r["occ_avg"].items()})
        print("occlusion |I| share on UNmeasured cells:", {k: round(v, 2) for k, v in r["occ_share_unmeasured"].items()})
        print("Shapley |phi| share on UNmeasured cells:", {k: round(v, 2) for k, v in r["unmeasured_share_phi"].items()})
        for f in r["features"]:
            a, b = r["FI"][f], r["direction"][f]
            print(f"  {f:15s} FI {a['est']:.4f} [{a['lo']:.4f},{a['hi']:.4f}]  slope {b['est']:+.3f} [{b['lo']:+.3f},{b['hi']:+.3f}] truth {b['truth']}")
        for f, e in r["location"].items():
            extra = {k: round(v, 3) for k, v in e.items() if k.startswith("corr")}
            print(f"  LOC {f:15s} sig share {e['sig_share']:.2f}  occ argmax {e['occ_argmax']} boot-stability {e['occ_argmax_boot_stability']:.2f}"
                  f"  single-wafer argmax unique {e['single_wafer_argmax_unique_share']:.2f} {extra}")
