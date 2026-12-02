"""Figures/tables for the similarity-law model story.
Usage: python -I src/model_figs.py <outputs_dir>"""
import sys, os, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = sys.argv[1]
TAB = os.path.join(OUT, "tables_model"); FIG = os.path.join(OUT, "figs_model"); os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
TW = pd.read_csv(os.path.join(TAB, "twin_test.csv")); V = pd.read_csv(os.path.join(TAB, "model_vs_gem_by_case.csv"))
PT = pd.read_csv(os.path.join(TAB, "model_vs_gem_points.csv")); R = pd.read_csv(os.path.join(TAB, "model_opt_vs_rule.csv"))
H3 = pd.read_csv(os.path.join(OUT, "cond_h23", "cond_h3_raw.csv"))
S = {}

# MF1 twin test
fig, axs = plt.subplots(1, 2, figsize=(10, 4))
for ax, (b, g), c in zip(axs, TW.groupby("base"), ["#1f5aa6", "#6c4ab6"]):
    ax.scatter(np.log10(g.F_orig), np.log10(g.F_twin), s=14, color=c, alpha=.7)
    lo, hi = np.log10(g[["F_orig", "F_twin"]].values).min() - .05, np.log10(g[["F_orig", "F_twin"]].values).max() + .05
    ax.plot([lo, hi], [lo, hi], "k--", lw=.8); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel(f"log10 objective — {b} (original)"); ax.set_ylabel(f"log10 objective — {b} twin")
    d = np.abs(np.log10(g.F_twin) - np.log10(g.F_orig)).max(); S[f"twin_maxdiff_{b}"] = float(d)
    ax.set_title(f"{b}: 120 gain points, max |difference| = {d:.1e}", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "MF1_twin.png"), dpi=140); plt.close(fig)

# MF2 model vs GEM (all LHS points), by speed
L = PT[PT.kind == "lhs"]
fig, axs = plt.subplots(1, 3, figsize=(12, 3.8), sharex=True, sharey=True)
for ax, sp in zip(axs, [0.2, 0.5, 0.9]):
    g = L[L.speed == sp]
    ax.hexbin(np.log10(g.F_model), np.log10(g.F_gem), gridsize=45, bins="log", cmap="Blues", mincnt=1)
    ax.plot([-3, 0], [-3, 0], "r--", lw=.8)
    rho = V[V.speed == sp].spearman_F.median()
    ax.set_title(f"speed = {sp:.1f} × nominal\nmedian Spearman per case = {rho:.3f}", fontsize=9)
    ax.set_xlabel("log10 objective — dimensionless model")
axs[0].set_ylabel("log10 objective — GEM simulation")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "MF2_model_vs_gem.png"), dpi=140); plt.close(fig)
S["valid_spearman_median"] = float(V.spearman_F.median()); S["valid_share_ge095"] = float(100 * (V.spearman_F >= 0.95).mean())
S["valid_by_speed"] = V.groupby("speed").spearman_F.median().round(3).to_dict(); S["valid_by_ref"] = V.groupby("ref").spearman_F.median().round(3).to_dict()
S["n_points"] = int(len(L)); S["n_cases"] = int(len(V))

# MF4 where the model deviates: Pi map
fig, ax = plt.subplots(figsize=(6.2, 4.2))
sc = ax.scatter(V.eta, V.th, c=V.spearman_F.clip(0.5, 1), cmap="RdYlGn", vmin=0.5, vmax=1, s=40, edgecolor="k", lw=.3)
ax.axvline(1, color="k", ls=":", lw=1); ax.text(0.98, 0.012, "back-EMF >\nvoltage limit →", fontsize=8, ha="right")
ax.set_xlabel("s5 = ωe·ψ / (Udc/2)   (back-EMF ratio)"); ax.set_ylabel("s4 = ωe·Ts   (electrical angle per sample, rad)")
fig.colorbar(sc, ax=ax, label="Spearman(model, GEM) per case")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "MF4_where_model_deviates.png"), dpi=140); plt.close(fig)
bad = V[V.spearman_F < 0.9]
S["n_bad_cases"] = int(len(bad)); S["bad_eta_min"] = float(bad.eta.min()) if len(bad) else None; S["bad_th_min"] = float(bad.th.min()) if len(bad) else None
S["good_eta_max"] = float(V[V.spearman_F >= 0.95].eta.max())

# MF3 zero-data gain selection: model vs rule vs data-driven GP (zero-shot) and GP with 270 runs
gp0 = H3[(H3.model == "TR") & (H3.N == 0)].groupby(["target", "speed", "udc", "ref"]).regret_pct.median()
gp270 = H3[(H3.model == "IND") & (H3.N == 270)].groupby(["target", "speed", "udc", "ref"]).regret_pct.median()
rows = []
for ref in ["step", "ramp", "dynamic", "all"]:
    sel = (R.ref == ref) if ref != "all" else np.ones(len(R), bool)
    g0 = gp0 if ref == "all" else gp0[gp0.index.get_level_values("ref") == ref]
    g1 = gp270 if ref == "all" else gp270[gp270.index.get_level_values("ref") == ref]
    rows.append(dict(reference=ref, model_only=R[sel].model_regret_pct.median(), textbook_rule=R[sel].rule_regret_pct.median(),
                     transfer_gp_0runs=g0.median(), independent_gp_270runs=g1.median(),
                     model_share_le5=100 * (R[sel].model_regret_pct <= 5).mean(), rule_share_le5=100 * (R[sel].rule_regret_pct <= 5).mean()))
T3 = pd.DataFrame(rows); T3.to_csv(os.path.join(TAB, "zero_data_selection_summary.csv"), index=False)
S["sel"] = T3.round(2).to_dict(orient="records")
fig, ax = plt.subplots(figsize=(8, 3.9))
cats = ["step", "ramp", "dynamic"]; x = np.arange(3); w = 0.2
for i, (col, lab, c) in enumerate([("model_only", "dimensionless model (0 runs)", "#1f5aa6"), ("textbook_rule", "textbook rule (0 runs)", "#8a939c"),
                                    ("transfer_gp_0runs", "transfer GP (0 runs on new motor)", "#e9a03b"), ("independent_gp_270runs", "independent GP (270 runs)", "#d1495b")]):
    v = T3.set_index("reference").loc[cats, col].values
    ax.bar(x + (i - 1.5) * w, np.maximum(v, 0.1), w, color=c, label=lab)
ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels(cats); ax.set_ylabel("performance loss vs best known gains [%]\n(median over 6 motors × 9 speed/Udc)")
ax.legend(fontsize=8, ncol=2); ax.set_ylim(0.08, 2000)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "MF3_zero_data_selection.png"), dpi=140); plt.close(fig)
json.dump(S, open(os.path.join(OUT, "summary_model.json"), "w"), indent=1, default=float)
print(json.dumps(S, indent=1, default=float))
