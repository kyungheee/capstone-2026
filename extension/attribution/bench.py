"""
Is occlusion meaningful? Ground-truth benchmark of attribution methods for Feature Impact and Location Impact.

Methods (all produce phi_c(s): contribution of channel c to the model output at cell s)
  OCC-0     original definition: channel := 0, probability scale (notebook cell 68)
  OCC-mean  channel := its population mean, logit scale
  IG        Integrated Gradients, baseline = channel-mean map, logit scale, channel split via JVPs (completeness holds)
  SHAP-map  interventional channel Shapley, absent channels swapped for other wafers' kriged maps (exact, 2^C)
  SHAP-pipe interventional channel Shapley on the PIPELINE Kriging∘CNN: absent channels get resampled raw values
            at the same measured locations, then re-kriged (measurement locations never move)

Ground truth (recovered generator, R^2 = 0.998):  true contribution  T_c(s) = beta_c * (x_c(s) - E[x_c])
  beta = {cd: -1.785, thickness: +1.0, hotspot: -2.5}  on the logit of p(failure).

Metrics (validation wafers, measured cells, wafer-bootstrap 95% CI)
  local faithfulness   Spearman(phi_c(s), T_c(s)) within each wafer, averaged       -> Location Impact quality
  sign accuracy        share of cells where sign(phi_c) == sign(T_c) (|T_c| above its median)
  direction slope      slope of phi_c on (x_c - E x_c), divided by the temperature T (calibrated logit) vs beta_c
  importance ranking   Kendall tau between E|phi_c| and E|T_c| over channels                -> Feature Impact quality
  y-profile corr       thickness: corr of row-mean phi with the true tilt profile
  sanity (Adebayo'18)  Spearman between phi from the trained model and from a weight-randomised model (lower = better)

Usage: TAG=random python extension/attribution/bench.py  -> bench_<TAG>.json
"""
import itertools, json, os, warnings
from math import factorial
from pathlib import Path
import numpy as np
import torch
from scipy.stats import spearmanr, kendalltau
from scipy.optimize import minimize_scalar
from pykrige.ok import OrdinaryKriging
from train import FCN

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
TAG = os.environ.get("TAG", "random")
NW = int(os.environ.get("NW", 120))
rng = np.random.default_rng(3)
d = np.load(HERE / f"dataset_{TAG}.npz", allow_pickle=True)
X, Y, M = d["X"], d["Y"], d["M"]
YLAB = d["Ylab"] if "Ylab" in d.files else Y           # sparse labels at measured cells (for calibration)
feats = list(d["feats"])
sp = np.load(HERE / f"split_{TAG}.npz"); tr, va = sp["tr"], sp["va"]
H = W = 30
BETA = {"cd_mean": -1.785, "thickness_mean": 1.0, "hotspot_sum": -2.5}
ycoord = -1 + (np.arange(H) + 0.5) * 2 / H
TRUE_ROW = 0.2 * ycoord


def load(name, randomize=False):
    ck = torch.load(HERE / f"{name}_{TAG}.pt")
    m = FCN(len(ck["chans"])); m.load_state_dict(ck["state"])
    if randomize:                                   # model-parameter randomisation test
        g = torch.Generator().manual_seed(0)
        for mod in m.modules():
            if isinstance(mod, torch.nn.Conv2d):
                torch.nn.init.kaiming_normal_(mod.weight, generator=g)
    m.eval()
    return m, ck["chans"]


def logit(model, x):
    with torch.no_grad():
        return model(torch.tensor(x, dtype=torch.float32))[:, 0].numpy()


def temperature(model, chans):
    z = logit(model, X[tr][:, chans]); msk = M[tr] == 1
    zz, yy = z[msk], YLAB[tr][msk]
    return minimize_scalar(lambda T: np.mean(np.logaddexp(0, zz / T) - yy * zz / T), bounds=(0.05, 50), method="bounded").x


# ------------------------------------------------------------------ methods
def m_occ0(model, xs, **_):
    sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -50, 50)))
    base = sig(logit(model, xs)); out = []
    for c in range(xs.shape[1]):
        xo = xs.copy(); xo[:, c] = 0; out.append(base - sig(logit(model, xo)))
    return np.stack(out, 1)


def m_occmean(model, xs, mu, **_):
    base = logit(model, xs); out = []
    for c in range(xs.shape[1]):
        xo = xs.copy(); xo[:, c] = mu[c]; out.append(base - logit(model, xo))
    return np.stack(out, 1)


def m_ig(model, xs, mu, steps=32, **_):
    from torch.func import jvp
    x = torch.tensor(xs, dtype=torch.float32)
    base = torch.tensor(mu, dtype=torch.float32)[None, :, None, None].expand_as(x)
    delta = x - base
    out = np.zeros(xs.shape)
    f = lambda inp: model(inp)[:, 0]
    for c in range(xs.shape[1]):
        tan = torch.zeros_like(x); tan[:, c] = delta[:, c]
        acc = torch.zeros(x.shape[0], H, W)
        for a in (np.arange(steps) + 0.5) / steps:
            _, dv = jvp(f, (base + a * delta,), (tan,))
            acc += dv.detach()
        out[:, c] = (acc / steps).numpy()
    return out


LAST = {}


def shapley_from_values(v, C, n):
    LAST["gap"] = v[tuple([1] * C)] - v[tuple([0] * C)]          # G(x) - E[G(x')]: what phi must add up to
    phi = np.zeros((n, C, H, W))
    for c in range(C):
        for S in v:
            if S[c]:
                continue
            s = sum(S); w = factorial(s) * factorial(C - s - 1) / factorial(C)
            S1 = tuple(1 if i == c else S[i] for i in range(C))
            phi[:, c] += w * (v[S1] - v[S])
    return phi


def m_shapmap(model, xs, ref_pool, K=8, **_):
    n, C = xs.shape[:2]
    refs = ref_pool[rng.integers(0, len(ref_pool), (n, K))]
    v = {}
    for S in itertools.product([0, 1], repeat=C):
        keep = np.array(S, bool)
        xx = np.where(keep[None, None, :, None, None], xs[:, None], refs)
        v[S] = logit(model, xx.reshape(n * K, C, H, W)).reshape(n, K, H, W).mean(1)
    return shapley_from_values(v, C, n)


def krige(gx, gy, z):
    if np.unique(z).size == 1:
        return np.full((H, W), z[0], np.float32)
    ok = OrdinaryKriging(gx.astype(float), gy.astype(float), z.astype(float), variogram_model="spherical",
                         verbose=False, enable_plotting=False)
    zg = np.asarray(ok.execute("grid", np.arange(W, dtype=float), np.arange(H, dtype=float))[0], np.float32)
    if TAG != "dense":
        zg[gy, gx] = z                                 # preserve_original (capstone setting)
    return zg


def m_shappipe(model, xs, ms, pool, K=4, **_):
    n, C = xs.shape[:2]
    coal = list(itertools.product([0, 1], repeat=C))
    v = {S: np.zeros((n, H, W)) for S in coal}
    for i in range(n):
        gy, gx = np.where(ms[i])
        kr_raw = [xs[i, k] for k in range(C)]
        kr_ref = [[krige(gx, gy, rng.choice(pool[k], len(gx))) for _ in range(K)] for k in range(C)]
        batch = [np.stack([kr_raw[k] if S[k] else kr_ref[k][j] for k in range(C)]) for S in coal for j in range(K)]
        out = logit(model, np.stack(batch)).reshape(len(coal), K, H, W).mean(1)
        for t, S in enumerate(coal):
            v[S][i] = out[t]
    return shapley_from_values(v, C, n)


METHODS = {"OCC-0": m_occ0, "OCC-mean": m_occmean, "IG": m_ig, "SHAP-map": m_shapmap, "SHAP-pipe": m_shappipe}


# ------------------------------------------------------------------ metrics
def evaluate(phi, xs, ms, mu, names, T, prob_scale=False):
    n = len(xs); out = {}
    truth = np.stack([BETA[f] * (xs[:, k] - mu[k]) for k, f in enumerate(names)], 1)
    B = 300
    per = {}
    for k, f in enumerate(names):
        rho = np.array([spearmanr(phi[w, k][ms[w]], truth[w, k][ms[w]])[0] if ms[w].sum() > 3 else np.nan for w in range(n)])
        rho = np.nan_to_num(rho)
        rho_all = np.nan_to_num(np.array([spearmanr(phi[w, k].ravel(), truth[w, k].ravel())[0] for w in range(n)]))
        tv = np.concatenate([truth[w, k][ms[w]] for w in range(n)]); pv = np.concatenate([phi[w, k][ms[w]] for w in range(n)])
        big = np.abs(tv) > np.median(np.abs(tv))
        sign_acc = float(np.mean(np.sign(pv[big]) == np.sign(tv[big])))
        dev = np.concatenate([(xs[w, k] - mu[k])[ms[w]] for w in range(n)])
        slope = float((dev * pv).sum() / (dev ** 2).sum())
        if not prob_scale:
            slope /= T
        bs = [np.nanmean(rho[rng.integers(0, n, n)]) for _ in range(B)]
        per[f] = {"rho_per_wafer": rho.tolist(), "faith_all": float(np.mean(rho_all)), "faith": float(np.nanmean(rho)), "faith_lo": float(np.percentile(bs, 2.5)), "faith_hi": float(np.percentile(bs, 97.5)),
                  "sign_acc": sign_acc, "slope_cal": slope, "beta": BETA[f], "importance": float(np.mean(np.abs(pv))),
                  "true_importance": float(np.mean(np.abs(tv)))}
    imp = [per[f]["importance"] for f in names]; timp = [per[f]["true_importance"] for f in names]
    out["per_feature"] = per
    out["rank_tau"] = float(kendalltau(imp, timp)[0])
    out["rank_pred"] = [names[i] for i in np.argsort(imp)[::-1]]
    out["rank_true"] = [names[i] for i in np.argsort(timp)[::-1]]
    k = names.index("thickness_mean")
    rows = np.array([np.nanmean(np.where(ms[:, r], phi[:, k, r], np.nan)) for r in range(H)])
    out["thk_row_profile"] = rows.tolist()
    out["thk_row_corr"] = float(np.corrcoef(rows, TRUE_ROW)[0, 1])
    out["mean_faith"] = float(np.mean([per[f]["faith"] for f in ("thickness_mean", "hotspot_sum")]))
    return out


def run(name):
    model, chans = load(name); rmodel, _ = load(name, randomize=True)
    names = [feats[c] for c in chans]
    T = temperature(model, chans)
    wafers = va[:NW]
    xs = X[wafers][:, chans].astype(np.float32); ms = M[wafers] == 1
    pool = [X[tr][:, c][M[tr] == 1] for c in chans]
    mu = np.array([p.mean() for p in pool], np.float32)
    ref_pool = X[tr][:, chans]
    res = {"model": name, "T": float(T), "n_wafers": NW, "methods": {}}
    example = int(np.argsort(M[wafers].sum((1, 2)))[NW // 2])
    res["example_wafer"] = int(wafers[example])
    store = {}
    for mname, fn in METHODS.items():
        kw = dict(mu=mu, ref_pool=ref_pool, ms=ms, pool=pool)
        LAST.clear()
        phi = fn(model, xs, **kw)
        store[mname] = phi.astype(np.float16)
        if "gap" in LAST:
            store[mname + "__gap"] = LAST["gap"].astype(np.float16)
        ev = evaluate(phi, xs, ms, mu, [f for f in names if f in BETA], T, prob_scale=(mname == "OCC-0")) \
            if set(names) <= set(BETA) else evaluate(phi[:, :3], xs[:, :3], ms, mu[:3], names[:3], T, prob_scale=(mname == "OCC-0"))
        ns = min(20, NW)
        phir = fn(rmodel, xs[:ns], **dict(kw, ms=ms[:ns]))
        san = [spearmanr(phi[w, c][ms[w]], phir[w, c][ms[w]])[0] for w in range(ns) for c in range(len(chans)) if ms[w].sum() > 3]
        ev["sanity_rho"] = float(np.nanmean(np.abs(san)))
        ev["example_maps"] = np.round(phi[example], 4).tolist()
        res["methods"][mname] = ev
        pf = ev["per_feature"]
        print(f"[{name}] {mname:9s} faith thk {pf['thickness_mean']['faith']:+.3f} hot {pf['hotspot_sum']['faith']:+.3f} "
              f"cd {pf['cd_mean']['faith']:+.3f} | slope thk {pf['thickness_mean']['slope_cal']:+.2f} hot {pf['hotspot_sum']['slope_cal']:+.2f} "
              f"| tau {ev['rank_tau']:+.2f} | row corr {ev['thk_row_corr']:+.2f} | sanity {ev['sanity_rho']:.2f}", flush=True)
    np.savez_compressed(HERE / f"phi_{name}_{TAG}.npz", wafers=wafers, mu=mu, **store)
    res["n_pts"] = [int(v) for v in d["n_pts"][wafers]] if "n_pts" in d.files else []
    res["example_inputs"] = np.round(X[res["example_wafer"]][chans], 4).tolist()
    res["example_mask"] = M[res["example_wafer"]].astype(int).tolist()
    return res


if __name__ == "__main__":
    out = [run("fcn_3ch"), run("fcn_4ch")]
    (HERE / f"bench_{TAG}.json").write_text(json.dumps(out))
