"""
Wafer visualisations for the random-size virtual wafers.

  figs/01_sampling.png     example wafers of different sizes + size / coverage distributions (random vs fixed40)
  figs/02_pipeline.png     one wafer through the pipeline: raw points -> 30x30 grid -> Kriging per channel -> label / mask
  figs/03_population.png   ground-truth 200x200 fields vs the average of kriged maps over all virtual wafers
  figs/04_artifact.png     label vs measured-cell mask vs FCN prediction (needs fcn_3ch_random.pt)
  figs/05_impact.png       original occlusion vs upgraded location impact (needs attrib_*_random.json)

Usage: python extension/attribution/viz.py [all|data|model]
"""
import json, os, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LANG = os.environ.get("FIG_LANG", "en")
FIG = HERE / ("figs_ko" if LANG == "ko" else "figs"); FIG.mkdir(exist_ok=True)
plt.rcParams.update({"axes.unicode_minus": False, "font.size": 9,
                     "axes.titlesize": 10, "figure.dpi": 130})
H = W = 30
base = pd.read_csv(ROOT / "data/wafer_site_data.csv")
R = np.load(HERE / "dataset_random.npz", allow_pickle=True)
F = np.load(HERE / "dataset_fixed40.npz", allow_pickle=True)
feats = list(R["feats"])
LAB = {"cd_mean": "cd (mean)", "thickness_mean": "thickness (mean)", "hotspot_sum": "hotspot (sum)", "E_sum": "E_true (sum)"}


def save(fig, name):
    if LANG == "ko":
        from ko_labels import translate
        translate(fig)
    fig.savefig(FIG / name, bbox_inches="tight")


def random_wafer_points():
    """replays prep.py's RNG to recover each wafer's raw rows"""
    rng = np.random.default_rng(42)
    sizes = rng.integers(20, 201, 1000)
    return [rng.choice(len(base), n, replace=False) for n in sizes]


def imshow(ax, z, title, cmap="viridis", **kw):
    im = ax.imshow(z, origin="lower", extent=(-1, 1, -1, 1), cmap=cmap, **kw)
    ax.set_title(title); ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1])
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    return im


def fig_data():
    pts = random_wafer_points()
    n = R["n_pts"]
    order = np.argsort(n)
    picks = [order[5], order[len(order) // 2], order[-5]]

    # 01 sampling
    fig = plt.figure(figsize=(13, 7.2))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 0.8], hspace=0.38, wspace=0.32)
    bg = base.p_defect.values.reshape(200, 200) if False else None
    for k, w in enumerate(picks):
        ax = fig.add_subplot(gs[0, k])
        d = base.iloc[pts[w]]
        ax.scatter(base.x[::23], base.y[::23], s=1, c="#d6d9e3", lw=0)
        ax.scatter(d.x[d.failure == 1], d.y[d.failure == 1], s=10, c="#d98a7e", label="failure=1", lw=0)
        ax.scatter(d.x[d.failure == 0], d.y[d.failure == 0], s=16, c="#2c5ea8", marker="s", label="failure=0", lw=0)
        h = d.hotspot_mask == 1
        ax.scatter(d.x[h], d.y[h], s=110, marker="*", c="#18c45a", edgecolors="#0b2b16", lw=0.9, zorder=5, label="hotspot")
        ax.set_aspect("equal"); ax.set_xlim(-1.05, 1.05); ax.set_ylim(-1.05, 1.05)
        ax.set_title(f"wafer {w}: n = {n[w]} points")
        if k == 0: ax.legend(loc="lower left", fontsize=7, framealpha=0.9)
    ax = fig.add_subplot(gs[0, 3])
    ax.hist(n, bins=30, color="#3542b8", alpha=0.85)
    ax.axvline(40, color="#b86e00", ls="--", lw=1.5); ax.text(43, ax.get_ylim()[1] * 0.9, "original study: 40", color="#b86e00")
    ax.set_title("Points per wafer"); ax.set_xlabel("n (points)"); ax.set_ylabel("wafers")
    ax = fig.add_subplot(gs[1, :2])
    ax.hist(F["M"].sum((1, 2)), bins=30, alpha=0.7, label="fixed40 (original)", color="#b86e00")
    ax.hist(R["M"].sum((1, 2)), bins=30, alpha=0.7, label="random 20–200", color="#3542b8")
    ax.set_title("Measured grid cells per wafer (of 30×30 = 900)"); ax.set_xlabel("measured cells"); ax.legend()
    ax = fig.add_subplot(gs[1, 2:])
    cov_f = F["M"].mean(0); cov_r = R["M"].mean(0)
    ax.plot(np.arange(H), cov_f.mean(1), color="#b86e00", label="fixed40")
    ax.plot(np.arange(H), cov_r.mean(1), color="#3542b8", label="random")
    ax.set_title("P(cell measured) by grid row (sawtooth = 200 coords binned 6–7 per cell)"); ax.set_xlabel("grid row (y)"); ax.set_ylabel("P(cell measured)"); ax.legend()
    fig.suptitle("Virtual wafers: each wafer draws a random number of sites independently from the 40,000", fontsize=12)
    save(fig, "01_sampling.png"); plt.close(fig)

    # 02 pipeline for one wafer
    w = picks[1]; d = base.iloc[pts[w]]
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.6))
    ax = axes[0, 0]
    sc = ax.scatter(d.x, d.y, c=d.thickness, s=22, cmap="viridis"); ax.set_aspect("equal")
    ax.set_xlim(-1.05, 1.05); ax.set_ylim(-1.05, 1.05); ax.set_title(f"① Raw points (n={len(d)}) · thickness")
    plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
    edges = np.linspace(-1, 1, W + 1)
    gx = np.clip(np.digitize(d.x, edges) - 1, 0, W - 1); gy = np.clip(np.digitize(d.y, edges) - 1, 0, H - 1)
    g = np.full((H, W), np.nan)
    for (a, b), v in pd.Series(d.thickness.values, index=pd.MultiIndex.from_arrays([gy, gx])).groupby(level=[0, 1]).mean().items():
        g[a, b] = v
    imshow(axes[0, 1], g, "② 30×30 grid aggregate (empty = NaN)")
    for k, c in enumerate(feats):
        ax = axes[0, 2] if k == 0 else axes[0, 3] if k == 1 else axes[1, k - 2]
        imshow(ax, R["X"][w, k], f"③ Kriging · {LAB[c]}")
    imshow(axes[1, 2], R["Y"][w], "④ Label Y (defined at measured cells only)", cmap="Reds", vmin=0, vmax=1)
    imshow(axes[1, 3], R["M"][w], "⑤ Measured-cell mask M", cmap="Greys", vmin=0, vmax=1)
    fig.suptitle(f"Preprocessing pipeline · wafer {w}", fontsize=12); fig.tight_layout()
    save(fig, "02_pipeline.png"); plt.close(fig)

    # 03 population: truth vs mean kriged map
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.6))
    truth = {"cd_mean": "cd", "thickness_mean": "thickness", "hotspot_sum": "hotspot", "E_sum": "E_true"}
    bs = base.sort_values(["y", "x"])
    for k, c in enumerate(feats):
        imshow(axes[0, k], bs[truth[c]].values.reshape(200, 200), f"Ground truth 200×200 · {truth[c]}")
        imshow(axes[1, k], R["X"][:, k].mean(0), f"Mean over 1,000 virtual wafers · {LAB[c]}")
    fig.suptitle("All virtual wafers come from one physical wafer: the mean maps follow the true structure (thickness tilt, cd pattern)", fontsize=12)
    fig.tight_layout(); save(fig, "03_population.png"); plt.close(fig)
    print("data figures done")


def fig_model():
    import torch
    sys.path.insert(0, str(HERE))
    import os; os.environ["TAG"] = "random"
    from attrib import load, logit
    torch.set_grad_enabled(False)
    va = np.load(HERE / "split_random.npz")["va"]
    model, ch = load("fcn_3ch")
    n = R["n_pts"][va]; picks = [va[np.argsort(n)[3]], va[np.argsort(n)[len(n) // 2]], va[np.argsort(n)[-3]]]
    fig, axes = plt.subplots(3, 3, figsize=(10.5, 10))
    for r, w in enumerate(picks):
        p = 1 / (1 + np.exp(-logit(model, R["X"][w:w + 1][:, ch])[0]))
        imshow(axes[r, 0], R["Y"][w], f"wafer {w} (n={R['n_pts'][w]}) · label Y", cmap="Reds", vmin=0, vmax=1)
        imshow(axes[r, 1], R["M"][w], "Measured-cell mask M", cmap="Greys", vmin=0, vmax=1)
        imshow(axes[r, 2], p, "FCN predicted probability", cmap="Reds", vmin=0, vmax=1)
    fig.suptitle("Labels exist only at measured cells, so the FCN prediction tracks where we measured", fontsize=12)
    fig.tight_layout(); save(fig, "04_artifact.png"); plt.close(fig)

    A = {r["model"]: r for r in json.load(open(HERE / "attrib_results_random.json"))}["fcn_3ch"]
    Pp = {r["model"]: r for r in json.load(open(HERE / "attrib_pipeline_random.json"))}["fcn_3ch"]
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2))
    L = A["location"]["thickness_mean"]
    occ = np.array(L["occ_map"]); am = L["occ_argmax"]
    imshow(axes[0], occ, "Original: wafer-averaged occlusion I_c(s)", cmap="RdBu_r",
           vmin=-np.abs(occ).max(), vmax=np.abs(occ).max())
    axes[0].plot(-1 + (am[1] + .5) * 2 / W, -1 + (am[0] + .5) * 2 / H, "k*", ms=14)
    Lm = np.array(L["map"]); sig = np.array(L["sig"])
    imshow(axes[1], np.where(sig, Lm, np.nan), "SHAP-map location impact (simultaneous 95% significant cells)", cmap="RdBu_r",
           vmin=-np.nanmax(np.abs(Lm)), vmax=np.nanmax(np.abs(Lm)))
    prof = Pp["location"]["thickness_mean"]
    yy = -1 + (np.arange(H) + .5) * 2 / H
    ax = axes[2]
    ax.fill_between(yy, prof["lo"], prof["hi"], color="#c9cdf5", label="simultaneous 95% band")
    ax.plot(yy, prof["row_profile"], color="#3542b8", lw=2, label="SHAP-pipe")
    ax.axhline(0, color="k", lw=0.6)
    ax2 = ax.twinx(); ax2.plot(yy, 0.2 * yy, color="#b86e00", ls="--", lw=1.6, label="truth β·E[Δthickness | y]")
    ax2.set_ylabel("truth (logit)", color="#b86e00")
    ax.set_title(f"Location impact along y · corr with truth {prof.get('corr_truth_rows', float('nan')):.2f}")
    ax.set_xlabel("y"); ax.set_ylabel("φ (model logit)"); ax.legend(loc="upper left", fontsize=7)
    ax = axes[3]
    single = np.zeros((H, W))
    from attrib import occlusion
    xs = R["X"][va][:, ch]
    occ_all = occlusion(model, xs)[:, 1]
    for o in occ_all:
        i, j = np.unravel_index(o.argmax(), (H, W)); single[i, j] += 1
    imshow(axes[3], single, "Per-wafer argmax locations (original definition)", cmap="magma")
    fig.suptitle("Location Impact of thickness: single argmax → significance region and confidence band", fontsize=12)
    fig.tight_layout(); save(fig, "05_impact.png"); plt.close(fig)
    print("model figures done")




METHOD_ORDER = ["OCC-0", "OCC-mean", "IG", "SHAP-map", "SHAP-pipe"]
MCOL = {"OCC-0": "#b86e00", "OCC-mean": "#e0b36a", "IG": "#8a8fa3", "SHAP-map": "#8f9bff", "SHAP-pipe": "#3542b8"}


def sfx(tag):
    return "" if tag == "random" else f"_{tag}"


def fig_bench(model_name="fcn_3ch", tag="random"):
    B = {r["model"]: r for r in json.load(open(HERE / f"bench_{tag}.json"))}[model_name]
    Ms = B["methods"]
    feats3 = ["thickness_mean", "hotspot_sum", "cd_mean"]
    # 06 scorecard
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2))
    x = np.arange(len(METHOD_ORDER))
    for k, f in enumerate(["thickness_mean", "hotspot_sum"]):
        ax = axes[k]
        v = [Ms[m]["per_feature"][f]["faith"] for m in METHOD_ORDER]
        lo = [Ms[m]["per_feature"][f]["faith_lo"] for m in METHOD_ORDER]; hi = [Ms[m]["per_feature"][f]["faith_hi"] for m in METHOD_ORDER]
        ax.bar(x, v, color=[MCOL[m] for m in METHOD_ORDER], yerr=[np.array(v) - lo, np.array(hi) - v], capsize=3)
        ax.axhline(0, color="k", lw=0.6); ax.set_xticks(x); ax.set_xticklabels(METHOD_ORDER, rotation=30)
        ax.set_title(f"Local faithfulness · {f}\nSpearman(φ, true contribution), 95% CI")
    ax = axes[2]
    v = [Ms[m]["thk_row_corr"] for m in METHOD_ORDER]
    ax.bar(x, v, color=[MCOL[m] for m in METHOD_ORDER]); ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(x); ax.set_xticklabels(METHOD_ORDER, rotation=30); ax.set_ylim(-1, 1)
    ax.set_title("Location: thickness y-profile\ncorr with true tilt")
    ax = axes[3]
    v = [Ms[m]["sanity_rho"] for m in METHOD_ORDER]
    ax.bar(x, v, color=[MCOL[m] for m in METHOD_ORDER])
    ax.set_xticks(x); ax.set_xticklabels(METHOD_ORDER, rotation=30); ax.set_ylim(0, 1)
    ax.set_title("Sanity check: |ρ| with a weight-randomised model\n(lower = depends more on the trained model)")
    fig.suptitle(f"Attribution benchmark against the recovered ground truth · {model_name} · {B['n_wafers']} validation wafers", fontsize=12)
    fig.tight_layout(); save(fig, f"06_bench_{model_name}{sfx(tag)}.png"); plt.close(fig)

    # 07 calibrated direction slopes vs truth
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    for k, f in enumerate(feats3):
        ax = axes[k]
        v = [Ms[m]["per_feature"][f]["slope_cal"] for m in METHOD_ORDER]
        ax.bar(x, v, color=[MCOL[m] for m in METHOD_ORDER])
        ax.axhline(Ms["IG"]["per_feature"][f]["beta"], color="#b4432f", ls="--", lw=1.6, label="true β")
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xticks(x); ax.set_xticklabels(METHOD_ORDER, rotation=30); ax.set_title(f"Direction (calibrated logit per unit) · {f}")
        if k == 0: ax.legend()
    fig.suptitle("Feature Impact direction: estimated effect vs true coefficient (OCC-0 is on the probability scale)", fontsize=12)
    fig.tight_layout(); save(fig, f"07_slopes_{model_name}{sfx(tag)}.png"); plt.close(fig)

    # 08 example wafer maps per method
    ex_in = np.array(B["example_inputs"]); ex_m = np.array(B["example_mask"])
    fig, axes = plt.subplots(3, len(METHOD_ORDER) + 1, figsize=(19, 9.6))
    for r, f in enumerate(feats3):
        k = ["cd_mean", "thickness_mean", "hotspot_sum"].index(f)
        truth = BETA_V[f] * (ex_in[k] - ex_in[k][ex_m == 1].mean())
        tz = np.where(ex_m == 1, truth, np.nan); lim = np.nanmax(np.abs(tz)) or 1
        imshow(axes[r, 0], tz, f"TRUE contribution · {f}", cmap="RdBu_r", vmin=-lim, vmax=lim)
        for c, m in enumerate(METHOD_ORDER):
            z = np.where(ex_m == 1, np.array(Ms[m]["example_maps"])[k], np.nan); lim = np.nanmax(np.abs(z)) or 1
            imshow(axes[r, c + 1], z, f"{m} · {f}", cmap="RdBu_r", vmin=-lim, vmax=lim)
    fig.suptitle(f"One validation wafer (#{B['example_wafer']}): per-cell attribution at measured cells vs the true contribution", fontsize=12)
    fig.tight_layout(); save(fig, f"08_maps_{model_name}{sfx(tag)}.png"); plt.close(fig)

    # 09 thickness y-profile per method
    fig, ax = plt.subplots(figsize=(7.5, 4))
    yy = -1 + (np.arange(H) + .5) * 2 / H
    for m in METHOD_ORDER:
        prof = np.array(Ms[m]["thk_row_profile"]); s = np.nanstd(prof) or 1
        ax.plot(yy, (prof - np.nanmean(prof)) / s, color=MCOL[m], lw=2 if m == "SHAP-pipe" else 1.3, label=f"{m} (r={Ms[m]['thk_row_corr']:+.2f})")
    ax.plot(yy, (0.2 * yy) / np.std(0.2 * yy), "k--", lw=2, label="truth")
    ax.set_xlabel("y"); ax.set_ylabel("standardised row mean of φ_thickness"); ax.legend(fontsize=7, ncol=2)
    ax.set_title("Location Impact along y: which method recovers the thickness tilt?")
    fig.tight_layout(); save(fig, f"09_profile_{model_name}{sfx(tag)}.png"); plt.close(fig)
    print("bench figures done", model_name)


BETA_V = {"cd_mean": -1.785, "thickness_mean": 1.0, "hotspot_sum": -2.5}



# ======================================================================== extra figures
def fig_gallery():
    pts = random_wafer_points(); n = R["n_pts"]
    order = np.argsort(n); picks = order[np.linspace(2, len(order) - 3, 12).astype(int)]
    fig, axes = plt.subplots(3, 4, figsize=(14, 10.5))
    for ax, w in zip(axes.ravel(), picks):
        d = base.iloc[pts[w]]
        ax.scatter(base.x[::23], base.y[::23], s=1, c="#e3e5ec", lw=0)
        ok = d.failure == 1
        ax.scatter(d.x[ok], d.y[ok], s=9, c="#d98a7e", lw=0, label="failure = 1")
        ax.scatter(d.x[~ok], d.y[~ok], s=14, c="#2c5ea8", marker="s", lw=0, label="failure = 0")
        h = d.hotspot_mask == 1
        ax.scatter(d.x[h], d.y[h], s=110, marker="*", c="#18c45a", edgecolors="#0b2b16", lw=0.9, zorder=5, label="hotspot")
        ax.set_aspect("equal"); ax.set_xlim(-1.05, 1.05); ax.set_ylim(-1.05, 1.05); ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1])
        ax.set_title(f"wafer {w} · n = {n[w]} · fail {ok.mean():.0%} · hot {int(h.sum())}")
    axes[0, 0].legend(loc="lower left", fontsize=7, framealpha=0.9)
    fig.suptitle("Sample virtual wafers, ordered by number of points (raw measured sites)", fontsize=13)
    fig.tight_layout(); save(fig, "00_gallery_points.png"); plt.close(fig)

    fig, axes = plt.subplots(3, 4, figsize=(14, 10.5))
    for ax, w in zip(axes.ravel(), picks):
        im = ax.imshow(R["X"][w, 1], origin="lower", extent=(-1, 1, -1, 1), cmap="viridis", vmin=0.3, vmax=0.7)
        gy, gx = np.where(R["M"][w] == 1)
        ax.scatter(-1 + (gx + .5) * 2 / W, -1 + (gy + .5) * 2 / H, s=6, c="white", lw=0)
        d = base.iloc[pts[w]]; h = d.hotspot_mask == 1
        ax.scatter(d.x[h], d.y[h], s=110, marker="*", c="#18c45a", edgecolors="#0b2b16", lw=0.9, zorder=5, label="hotspot")
        ax.set_title(f"wafer {w} · n = {n[w]} · hotspots {int(h.sum())}"); ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1])
    fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02, label="thickness")
    fig.suptitle("Same wafers after Kriging, thickness channel (white dots = measured cells, green stars = hotspots): the y-tilt shows at every size", fontsize=13)
    save(fig, "00_gallery_kriged.png"); plt.close(fig)


def fig_baseline():
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.6))
    for k, c in enumerate(feats):
        v = R["X"][:, k][R["M"] == 1]
        ax = axes[k]
        ax.hist(v, bins=60, color="#8a8fa3")
        ax.axvline(0, color="#b4432f", lw=2, label="OCC-0 baseline (0)")
        ax.axvline(v.mean(), color="#3542b8", lw=2, ls="--", label="population mean")
        ax.set_title(f"{LAB[c]}\n0 is {abs(v.mean()) / v.std():.1f} SD from the mean")
        if k == 0: ax.legend(fontsize=7)
    fig.suptitle("Where the occlusion baseline sits relative to the data (values at measured cells)", fontsize=12)
    fig.tight_layout(); save(fig, "10_baseline.png"); plt.close(fig)


def load_phi(model, tag="random"):
    return np.load(HERE / f"phi_{model}_{tag}.npz")


def fig_scatter(model="fcn_3ch", tag="random"):
    D = np.load(HERE / f"dataset_{tag}.npz", allow_pickle=True)
    P = load_phi(model, tag); wafers = P["wafers"]; mu = P["mu"]; ms = D["M"][wafers] == 1
    fig, axes = plt.subplots(2, 5, figsize=(19, 7.4))
    for r, (k, f, beta) in enumerate([(1, "thickness_mean", 1.0), (2, "hotspot_sum", -2.5)]):
        tv = beta * (D["X"][wafers][:, k] - mu[k])[ms]
        for c, m in enumerate(METHOD_ORDER):
            pv = P[m][:, k].astype(float)[ms]
            ax = axes[r, c]
            ax.hexbin(tv, pv, gridsize=35, cmap="Blues", bins="log", mincnt=1)
            rho = spearmanr_(tv, pv)
            ax.set_title(f"{m} · {f}\npooled Spearman ρ = {rho:+.2f}")
            ax.set_xlabel("true contribution (logit)"); ax.set_ylabel("attribution φ")
            ax.axhline(0, color="k", lw=0.5); ax.axvline(0, color="k", lw=0.5)
    fig.suptitle(f"Attribution vs true per-cell contribution, all measured cells of 120 validation wafers · {model}", fontsize=12)
    fig.tight_layout(); save(fig, f"11_scatter_{model}{sfx(tag)}.png"); plt.close(fig)


def spearmanr_(a, b):
    from scipy.stats import spearmanr
    return float(spearmanr(a, b)[0])


def fig_calibration():
    import torch
    os.environ["TAG"] = "random"; sys.path.insert(0, str(HERE))
    from attrib import load, logit
    torch.set_grad_enabled(False)
    B = {r["model"]: r for r in json.load(open(HERE / "bench_random.json"))}
    va = np.load(HERE / "split_random.npz")["va"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for i, name in enumerate(["fcn_3ch", "fcn_4ch"]):
        model, ch = load(name); T = B[name]["T"]
        z = logit(model, R["X"][va][:, ch]); msk = R["M"][va] == 1
        y = R["Y"][va][msk]; zz = z[msk]
        ax = axes[i]
        for lab_, p, col in [("raw", 1 / (1 + np.exp(-zz)), "#b86e00"), (f"temperature T = {T:.2f}", 1 / (1 + np.exp(-zz / T)), "#3542b8")]:
            bins = np.linspace(0, 1, 11); idx = np.clip(np.digitize(p, bins) - 1, 0, 9)
            px = [p[idx == b].mean() for b in range(10) if (idx == b).sum() > 20]
            py = [y[idx == b].mean() for b in range(10) if (idx == b).sum() > 20]
            ax.plot(px, py, "o-", color=col, label=lab_)
        ax.plot([0, 1], [0, 1], "k--", lw=1); ax.set_xlabel("predicted probability"); ax.set_ylabel("observed label rate")
        ax.set_title(f"Reliability · {name} (measured cells)"); ax.legend(fontsize=8)
        if i == 0:
            ax3 = axes[2]
            p_all = 1 / (1 + np.exp(-z))
            ax3.hist(p_all[msk], bins=40, alpha=0.7, color="#b4432f", label="measured cells", density=True)
            ax3.hist(p_all[~msk], bins=40, alpha=0.7, color="#8a8fa3", label="unmeasured cells", density=True)
            ax3.set_yscale("log"); ax3.set_xlabel("FCN predicted probability"); ax3.set_title("fcn_3ch: predictions separate measured vs unmeasured cells")
            ax3.legend(fontsize=8)
    fig.suptitle("Calibration on measured cells is poor: low predicted probabilities still hold 65–80% positives; temperature scaling only softens the logits", fontsize=12)
    fig.tight_layout(); save(fig, "12_calibration.png"); plt.close(fig)


def fig_efficiency():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for i, model in enumerate(["fcn_3ch", "fcn_4ch"]):
        P = load_phi(model); ms = R["M"][P["wafers"]] == 1
        s_ = P["SHAP-pipe"].astype(float).sum(1)[ms]; g = P["SHAP-pipe__gap"].astype(float)[ms]
        ax = axes[i]; ax.scatter(g, s_, s=3, alpha=0.3, color="#3542b8")
        lim = [min(g.min(), s_.min()), max(g.max(), s_.max())]; ax.plot(lim, lim, "k--", lw=1)
        ax.set_xlabel("G(x) − E[G(x')]  (model output gap)"); ax.set_ylabel("Σ_c φ_c")
        ax.set_title(f"SHAP-pipe efficiency · {model} · max |err| {np.abs(s_ - g).max():.1e}")
    fig.suptitle("Shapley efficiency: per-cell attributions add up exactly to the output change (float16 storage)", fontsize=12)
    fig.tight_layout(); save(fig, "13_efficiency.png"); plt.close(fig)


def fig_density(model="fcn_3ch"):
    B = {r["model"]: r for r in json.load(open(HERE / "bench_random.json"))}[model]
    n = np.array(B["n_pts"])
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.4))
    for k, f in enumerate(["thickness_mean", "hotspot_sum"]):
        ax = axes[k]
        bins = np.array([20, 60, 100, 140, 201])
        for m in METHOD_ORDER:
            rho = np.array(B["methods"][m]["per_feature"][f]["rho_per_wafer"])
            mids, means = [], []
            for a, b in zip(bins[:-1], bins[1:]):
                sel = (n >= a) & (n < b)
                if sel.sum() > 3: mids.append((a + b) / 2); means.append(rho[sel].mean())
            ax.plot(mids, means, "o-", color=MCOL[m], lw=2.2 if m == "SHAP-pipe" else 1.3, label=m)
        ax.axhline(0, color="k", lw=0.6); ax.set_xlabel("points per wafer (binned)"); ax.set_ylabel("mean per-wafer Spearman ρ")
        ax.set_title(f"Faithfulness vs sampling density · {f}")
        if k == 0: ax.legend(fontsize=8)
    fig.suptitle(f"Does more measurement make attribution more faithful? · {model}", fontsize=12)
    fig.tight_layout(); save(fig, f"14_density_{model}.png"); plt.close(fig)


def fig_rankheat():
    S = json.load(open(HERE / "bench_summary.json"))
    from scipy.stats import rankdata
    fig, axes = plt.subplots(1, 2, figsize=(14, 3.6))
    for i, model in enumerate(["fcn_3ch", "fcn_4ch"]):
        tab = S["models"][model]["table"]; crit = S["criteria"]
        Rk = np.array([rankdata([tab[m][c] for m in METHOD_ORDER]) for c in crit]).T
        ax = axes[i]; im = ax.imshow(Rk, cmap="Blues", vmin=1, vmax=5)
        ax.set_xticks(range(len(crit))); ax.set_xticklabels(crit, rotation=25, ha="right")
        ax.set_yticks(range(len(METHOD_ORDER))); ax.set_yticklabels([f"{m}  ({S['models'][model]['mean_rank'][m]:.2f})" for m in METHOD_ORDER])
        for a in range(Rk.shape[0]):
            for b in range(Rk.shape[1]):
                ax.text(b, a, f"{Rk[a, b]:.1f}", ha="center", va="center", color="white" if Rk[a, b] > 3.5 else "black", fontsize=8)
        ax.set_title(f"Rank per criterion (5 = best) · {model}")
    fig.colorbar(im, ax=axes, fraction=0.02)
    fig.suptitle("Benchmark scorecard: rank of each method on each ground-truth criterion (mean rank in brackets)", fontsize=12)
    save(fig, "15_rankheat.png"); plt.close(fig)


def fig_spike():
    w = int(np.argsort(R["n_pts"])[500]); X1 = R["X"][w, 1]; M1 = R["M"][w]
    r = int(np.argmax(M1.sum(1)))
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
    ax = axes[0]
    ax.plot(np.arange(W), X1[r], "-", color="#3542b8", label="kriged thickness along one grid row")
    mc = np.where(M1[r] == 1)[0]
    ax.plot(mc, X1[r, mc], "o", color="#b4432f", ms=7, label="measured cells (original value kept)")
    ax.set_xlabel("grid column"); ax.set_ylabel("thickness"); ax.legend(fontsize=8)
    ax.set_title(f"wafer {w}, row {r}: measured cells stick out of the smooth Kriging surface")
    ax = axes[1]
    from scipy.ndimage import uniform_filter
    lap = []
    for k in range(R["X"].shape[1]):
        x = R["X"][:, k]; dev = np.abs(x - uniform_filter(x, size=(1, 3, 3))); s_ = x.std()
        lap.append((dev[R["M"] == 1].mean() / s_, dev[R["M"] == 0].mean() / s_))
    lap = np.array(lap); xx = np.arange(len(feats))
    ax.bar(xx - 0.2, lap[:, 0], 0.4, color="#b4432f", label="measured cells")
    ax.bar(xx + 0.2, lap[:, 1], 0.4, color="#8a8fa3", label="unmeasured cells")
    ax.set_xticks(xx); ax.set_xticklabels([LAB[c] for c in feats], rotation=15)
    ax.set_ylabel("|value − 3×3 local mean| / SD"); ax.set_title("Local discontinuity is larger at measured cells in every channel"); ax.legend(fontsize=8)
    fig.suptitle("Why the FCN can find the measured cells", fontsize=12)
    fig.tight_layout(); save(fig, "16_spike.png"); plt.close(fig)


def fig_boot(model="fcn_3ch", tag="random"):
    D = np.load(HERE / f"dataset_{tag}.npz", allow_pickle=True)
    P = load_phi(model, tag); wafers = P["wafers"]; mu = P["mu"]; ms = D["M"][wafers] == 1
    T = {r["model"]: r for r in json.load(open(HERE / f"bench_{tag}.json"))}[model]["T"]
    rng = np.random.default_rng(5)
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    for i, (k, f, beta) in enumerate([(2, "hotspot_sum", -2.5), (1, "thickness_mean", 1.0), (0, "cd_mean", -1.785)]):
        dev = [(D["X"][wafers][w, k] - mu[k])[ms[w]] for w in range(len(wafers))]
        ph = [P["SHAP-pipe"][w, k].astype(float)[ms[w]] for w in range(len(wafers))]
        bs = []
        for _ in range(500):
            wb = rng.integers(0, len(wafers), len(wafers))
            dv = np.concatenate([dev[j] for j in wb]); pv = np.concatenate([ph[j] for j in wb])
            bs.append((dv * pv).sum() / (dv ** 2).sum() / T)
        ax = axes[i]; ax.hist(bs, bins=40, color="#3542b8", alpha=0.85)
        ax.axvline(beta, color="#b4432f", lw=2.2, ls="--", label=f"true β = {beta}")
        ax.axvline(0, color="k", lw=0.8)
        ax.set_title(f"{f}: calibrated effect, 500 wafer bootstraps"); ax.legend(fontsize=8)
    fig.suptitle(f"SHAP-pipe Feature Impact direction with uncertainty · {model}", fontsize=12)
    fig.tight_layout(); save(fig, f"17_boot_{model}{sfx(tag)}.png"); plt.close(fig)



def fig_dense_examples():
    import torch
    os.environ["TAG"] = "dense"; sys.path.insert(0, str(HERE))
    D = np.load(HERE / "dataset_dense.npz", allow_pickle=True)
    from train import FCN
    ck = torch.load(HERE / "fcn_3ch_dense.pt"); m = FCN(len(ck["chans"])); m.load_state_dict(ck["state"]); m.eval()
    va = np.load(HERE / "split_dense.npz")["va"]; n = D["n_pts"][va]
    picks = [va[np.argsort(n)[3]], va[np.argsort(n)[len(n) // 2]], va[np.argsort(n)[-3]]]
    fig, axes = plt.subplots(3, 4, figsize=(14, 10))
    for r, w in enumerate(picks):
        with torch.no_grad():
            p = torch.sigmoid(m(torch.tensor(D["X"][w:w + 1][:, ck["chans"]])))[0, 0].numpy()
        imshow(axes[r, 0], D["X"][w, 1], f"wafer {w} (n={D['n_pts'][w]}) · thickness input")
        imshow(axes[r, 1], D["Y"][w], "dense target: kriged failure rate", cmap="Reds", vmin=0.6, vmax=1)
        imshow(axes[r, 2], p, "FCN prediction", cmap="Reds", vmin=0.6, vmax=1)
        imshow(axes[r, 3], D["M"][w], "Measured-cell mask M", cmap="Greys", vmin=0, vmax=1)
    fig.suptitle("Retrained on a dense target: the prediction is a smooth field and no longer copies the mask", fontsize=12)
    fig.tight_layout(); save(fig, "18_dense_examples.png"); plt.close(fig)


def fig_compare():
    A = {r["model"]: r for r in json.load(open(HERE / "bench_random.json"))}["fcn_3ch"]["methods"]
    B = {r["model"]: r for r in json.load(open(HERE / "bench_dense.json"))}["fcn_3ch"]["methods"]
    panels = [("Faithfulness · thickness\n(measured cells)", lambda e: e["per_feature"]["thickness_mean"]["faith"], None),
              ("Faithfulness · hotspot\n(measured cells)", lambda e: e["per_feature"]["hotspot_sum"]["faith"], None),
              ("Faithfulness · thickness\n(all 900 cells)", lambda e: e["per_feature"]["thickness_mean"]["faith_all"], None),
              ("Calibrated β̂ · thickness\n(true +1.0)", lambda e: e["per_feature"]["thickness_mean"]["slope_cal"], 1.0),
              ("Calibrated β̂ · hotspot\n(true −2.5)", lambda e: e["per_feature"]["hotspot_sum"]["slope_cal"], -2.5),
              ("Location: thickness y-profile\ncorr with true tilt", lambda e: e["thk_row_corr"], None)]
    fig, axes = plt.subplots(1, 6, figsize=(22, 4.2))
    x = np.arange(len(METHOD_ORDER)); wdt = 0.38
    for ax, (ttl, fn, ref) in zip(axes, panels):
        a = [fn(A[m]) for m in METHOD_ORDER]; b = [fn(B[m]) for m in METHOD_ORDER]
        ax.bar(x - wdt / 2, a, wdt, color="#b9bdcc", label="sparse label (capstone)")
        ax.bar(x + wdt / 2, b, wdt, color=[MCOL[m] for m in METHOD_ORDER], label="dense target")
        if ref is not None: ax.axhline(ref, color="#b4432f", ls="--", lw=1.5, label="truth")
        ax.axhline(0, color="k", lw=0.6); ax.set_xticks(x); ax.set_xticklabels(METHOD_ORDER, rotation=35); ax.set_title(ttl)
    axes[0].legend(fontsize=7)
    fig.suptitle("Before vs after retraining (3-channel model, 120 validation wafers): grey = sparse label, colour = dense target", fontsize=12)
    fig.tight_layout(); save(fig, "19_compare.png"); plt.close(fig)



def fig_shap():
    """SHAP-focused before/after figure: scatter vs truth, y-profile with simultaneous band, per tag."""
    from scipy.stats import spearmanr
    fig, axes = plt.subplots(2, 4, figsize=(19, 8.6))
    yy = -1 + (np.arange(H) + .5) * 2 / H
    for r, (tag, lab_) in enumerate([("random", "sparse label (capstone)"), ("dense", "dense target")]):
        D = np.load(HERE / f"dataset_{tag}.npz", allow_pickle=True)
        P = load_phi("fcn_3ch", tag); w = P["wafers"]; mu = P["mu"]; ms = D["M"][w] == 1
        T = {q["model"]: q for q in json.load(open(HERE / f"bench_{tag}.json"))}["fcn_3ch"]["T"]
        for c, (k, f, beta) in enumerate([(1, "thickness_mean", 1.0), (2, "hotspot_sum", -2.5), (0, "cd_mean", -1.785)]):
            tv = beta * (D["X"][w][:, k] - mu[k])[ms]; pv = P["SHAP-pipe"][:, k].astype(float)[ms] / T
            ax = axes[r, c]
            ax.hexbin(tv, pv, gridsize=35, cmap="Blues", bins="log", mincnt=1)
            lim = [min(tv.min(), pv.min()), max(tv.max(), pv.max())]
            ax.plot(lim, lim, color="#b4432f", ls="--", lw=1.2, label="φ = true contribution")
            ax.set_title(f"{lab_} · {f}\nSpearman ρ = {spearmanr(tv, pv)[0]:+.2f}")
            ax.set_xlabel("true contribution (logit)"); ax.set_ylabel("SHAP-pipe φ / T")
            if c == 0: ax.legend(fontsize=7, loc="upper left")
        pr = {q["model"]: q for q in json.load(open(HERE / f"attrib_pipeline_{tag}.json"))}["fcn_3ch"]["location"]["thickness_mean"]
        ax = axes[r, 3]
        ax.fill_between(yy, np.array(pr["lo"]) / T, np.array(pr["hi"]) / T, color="#c9cdf5", label="simultaneous 95% band")
        ax.plot(yy, np.array(pr["row_profile"]) / T, color="#3542b8", lw=2, label="SHAP-pipe row mean")
        ax.plot(yy, 0.2 * yy, color="#b4432f", ls="--", lw=1.6, label="truth β·E[Δthickness | y]")
        ax.axhline(0, color="k", lw=0.6)
        ax.set_title(f"{lab_} · thickness location along y\ncorr with truth {pr.get('corr_truth_rows', float('nan')):+.2f}")
        ax.set_xlabel("y"); ax.set_ylabel("φ / T (logit)"); ax.legend(fontsize=7, loc="upper left")
    fig.suptitle("SHAP-pipe before (top) and after (bottom) retraining on a dense target · 3-channel model, 120 validation wafers", fontsize=12)
    fig.tight_layout(); save(fig, "20_shap_before_after.png"); plt.close(fig)


def fig_shap_maps():
    """Dense model: one wafer, inputs, true contribution and SHAP-pipe attribution for each channel (all cells)."""
    D = np.load(HERE / "dataset_dense.npz", allow_pickle=True)
    P = load_phi("fcn_3ch", "dense"); w = P["wafers"]; mu = P["mu"]
    T = {q["model"]: q for q in json.load(open(HERE / "bench_dense.json"))}["fcn_3ch"]["T"]
    hot = np.array([D["X"][ww, 2].max() for ww in w]); i = int(np.argsort(hot)[-5])
    fig, axes = plt.subplots(3, 3, figsize=(13.5, 12))
    for r, (k, f, beta) in enumerate([(1, "thickness_mean", 1.0), (2, "hotspot_sum", -2.5), (0, "cd_mean", -1.785)]):
        imshow(axes[r, 0], D["X"][w[i], k], f"input · {f}")
        tz = beta * (D["X"][w[i], k] - mu[k]); lim = np.abs(tz).max()
        imshow(axes[r, 1], tz, f"TRUE contribution · {f}", cmap="RdBu_r", vmin=-lim, vmax=lim)
        z = P["SHAP-pipe"][i, k].astype(float) / T; lim2 = np.abs(z).max()
        imshow(axes[r, 2], z, f"SHAP-pipe φ / T · {f}", cmap="RdBu_r", vmin=-lim2, vmax=lim2)
    fig.suptitle(f"Dense-target model, validation wafer {w[i]} (n = {D['n_pts'][w[i]]}): SHAP-pipe attribution vs true contribution at every cell", fontsize=12)
    fig.tight_layout(); save(fig, "21_shap_maps_dense.png"); plt.close(fig)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("all", "data"): fig_data()
    if what in ("all", "gallery"): fig_gallery()
    if what in ("all", "model"): fig_model()
    if what in ("all", "bench"):
        fig_bench("fcn_3ch"); fig_bench("fcn_4ch")
    if what in ("all", "extra"):
        fig_baseline(); fig_scatter("fcn_3ch"); fig_scatter("fcn_4ch"); fig_calibration(); fig_efficiency()
        fig_density("fcn_3ch"); fig_density("fcn_4ch"); fig_rankheat(); fig_spike(); fig_boot("fcn_3ch")
    if what in ("all", "dense"):
        fig_dense_examples(); fig_compare()
        fig_bench("fcn_3ch", "dense"); fig_scatter("fcn_3ch", "dense"); fig_boot("fcn_3ch", "dense")
        fig_shap(); fig_shap_maps()
