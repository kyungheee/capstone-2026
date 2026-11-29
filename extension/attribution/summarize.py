"""Rank-aggregate the benchmark (bench_random.json) into one score per method. -> bench_summary.json"""
import json, os
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
HERE = Path(__file__).resolve().parent
TAG = os.environ.get("TAG", "random")
B = json.load(open(HERE / f"bench_{TAG}.json"))
methods = ["OCC-0", "OCC-mean", "IG", "SHAP-map", "SHAP-pipe"]
crit = {
    "faith_thickness": lambda e: e["per_feature"]["thickness_mean"]["faith"],
    "faith_hotspot": lambda e: e["per_feature"]["hotspot_sum"]["faith"],
    "sign_correct": lambda e: (e["per_feature"]["thickness_mean"]["slope_cal"] > 0) + (e["per_feature"]["hotspot_sum"]["slope_cal"] < 0),
    "rank_tau": lambda e: e["rank_tau"],
    "thk_profile_corr": lambda e: e["thk_row_corr"],
    "sanity(lower)": lambda e: -e["sanity_rho"],
}
out = {"criteria": list(crit), "models": {}}
for r in B:
    tab = {m: {c: float(f(r["methods"][m])) for c, f in crit.items()} for m in methods}
    ranks = {c: rankdata([tab[m][c] for m in methods]) for c in crit}           # higher value -> higher rank
    score = {m: float(np.mean([ranks[c][i] for c in crit])) for i, m in enumerate(methods)}
    out["models"][r["model"]] = {"table": tab, "mean_rank": score}
overall = {m: np.mean([out["models"][k]["mean_rank"][m] for k in out["models"]]) for m in methods}
out["overall_mean_rank"] = {m: float(v) for m, v in overall.items()}
out["best"] = max(overall, key=overall.get)
(HERE / ("bench_summary.json" if TAG == "random" else f"bench_summary_{TAG}.json")).write_text(json.dumps(out, indent=1))
for k, v in out["models"].items():
    print(k, {m: round(s, 2) for m, s in v["mean_rank"].items()})
print("overall", {m: round(s, 2) for m, s in overall.items()}, "best:", out["best"])
