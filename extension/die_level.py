"""
Die-level hotspot repair prioritisation (P3 extension).

Site s good with prob p_s (H1 reading of p_defect). Die d = block of sites.
Die d is good iff  F_d = #failed sites in d  <=  r   (r = redundancy / repairable cells; r=0 -> all sites must pass).
Repairing hotspot i sets h_i = 0:  p_i -> q_i = sigma(eta_i).
Choose repairs z (budget B) to maximise expected good dies  sum_d P(F_d <= r | z).

Policies compared: random, site-greedy (largest q_i - p_i), die-aware greedy (largest marginal die gain),
and exact multiple-choice knapsack DP (per-die value curves V_d(m), budget split across dies).

Usage: python extension/die_level.py
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
rng = np.random.default_rng(7)
df = pd.read_csv(ROOT / "data/wafer_site_data.csv").sort_values(["y", "x"]).reset_index(drop=True)
N = 200
p = df.p_defect.values                                   # P(site good) under H1
q = expit(-(df.E_true.values - 2.5002 * df.hotspot.values))   # after removing hotspot
hot = np.where(df.hotspot_mask.values == 1)[0]
gain_site = q - p


def pb_cdf(probs_fail, r):
    """P(sum Bernoulli(probs_fail) <= r) via DP (Poisson-binomial)."""
    dist = np.zeros(r + 2); dist[0] = 1.0
    for f in probs_fail:
        dist[1:] = dist[1:] * (1 - f) + dist[:-1] * f      # last bin accumulates ">r" overflow approx
        dist[0] *= (1 - f)
    return dist[: r + 1].sum()


def run(k, r, budgets):
    nb = N // k
    die = (np.arange(N)[:, None] // k * nb + np.arange(N)[None, :] // k).ravel()
    n_die = nb * nb
    members = [np.where(die == d)[0] for d in range(n_die)]
    hot_by_die = {d: [i for i in hot if die[i] == d] for d in np.unique(die[hot])}

    def die_yield(d, repaired):
        pf = 1 - p[members[d]].copy()
        if repaired:
            idx = np.searchsorted(members[d], list(repaired))
            pf[idx] = 1 - q[list(repaired)]
        return pb_cdf(pf, r)

    base = np.array([die_yield(d, ()) for d in range(n_die)])
    Y0 = base.sum()

    # per-die value curve: best m repairs inside die (greedy within die, exact enough: few hotspots per die)
    curves = {}
    for d, hs in hot_by_die.items():
        chosen, vals, cur = [], [base[d]], base[d]
        remaining = list(hs)
        while remaining:
            best = max(remaining, key=lambda i: die_yield(d, chosen + [i]))
            chosen.append(best); remaining.remove(best)
            vals.append(max(die_yield(d, chosen), vals[-1]))
        curves[d] = (chosen, np.array(vals))

    def eval_set(rep):
        by = {}
        for i in rep: by.setdefault(die[i], []).append(i)
        return Y0 + sum(die_yield(d, v) - base[d] for d, v in by.items())

    out = {"k": k, "r": r, "n_die": n_die, "sites_per_die": k * k, "base_yield": Y0 / n_die,
           "hot_per_die_mean": len(hot) / n_die,
           "dies_with_hot": len(hot_by_die), "budgets": budgets, "policies": {}}
    # random
    rnd = []
    for B in budgets:
        rnd.append(np.mean([eval_set(rng.choice(hot, B, replace=False)) for _ in range(5)]) / n_die)
    out["policies"]["random"] = rnd
    # site greedy
    order = hot[np.argsort(-gain_site[hot])]
    out["policies"]["site_greedy"] = [eval_set(order[:B]) / n_die for B in budgets]
    # die-aware greedy: marginal gain of next repair in each die's curve
    ptr = {d: 0 for d in curves}; tot = Y0; seq = [Y0]
    Bmax = max(budgets)
    for _ in range(Bmax):
        cand = [(curves[d][1][ptr[d] + 1] - curves[d][1][ptr[d]], d) for d in curves if ptr[d] + 1 < len(curves[d][1])]
        if not cand: seq.append(tot); continue
        g, d = max(cand); ptr[d] += 1; tot += g; seq.append(tot)
    out["policies"]["die_greedy"] = [seq[B] / n_die for B in budgets]
    # exact multiple-choice knapsack over dies (unit cost per repair)
    dp = np.full(Bmax + 1, 0.0)
    for d, (_, vals) in curves.items():
        inc = vals - vals[0]
        new = dp.copy()
        for m in range(1, len(inc)):
            new[m:] = np.maximum(new[m:], dp[: Bmax + 1 - m] + inc[m])
        dp = new
    dp = np.maximum.accumulate(dp)
    out["policies"]["mckp_exact"] = [(Y0 + dp[B]) / n_die for B in budgets]
    # where does the die-aware optimum spend its budget? margin analysis at a mid budget
    Bm = budgets[len(budgets) // 2]
    ptr2 = {d: 0 for d in curves}
    for _ in range(Bm):
        cand = [(curves[d][1][ptr2[d] + 1] - curves[d][1][ptr2[d]], d) for d in curves if ptr2[d] + 1 < len(curves[d][1])]
        g, d = max(cand); ptr2[d] += 1
    picked_die = [d for d in curves if ptr2[d] > 0]
    site_picked_die = set(die[order[:Bm]])
    out["mid_budget"] = Bm
    out["overlap_die_sets"] = len(set(picked_die) & site_picked_die) / max(1, len(set(picked_die) | site_picked_die))
    out["base_yield_of_picked_dies"] = {"die_greedy": float(np.mean(base[picked_die])),
                                        "site_greedy": float(np.mean(base[list(site_picked_die)]))}
    return out


if __name__ == "__main__":
    res = []
    budgets = [0, 25, 50, 100, 150, 200, 300, 400, 600, 810]
    for k, r in [(2, 0), (10, 13), (20, 50)]:
        o = run(k, r, budgets); res.append(o)
        print(f"\n=== die {k}x{k} sites, redundancy r={r}: {o['n_die']} dies, base die yield {o['base_yield']:.3f}, "
              f"hot/die {o['hot_per_die_mean']:.2f}, dies with hotspot {o['dies_with_hot']}")
        for name, v in o["policies"].items():
            print(f"{name:12s}", " ".join(f"{x*100:6.2f}" for x in v))
        print("mid budget", o["mid_budget"], "die-set overlap", round(o["overlap_die_sets"], 2),
              "base yield of chosen dies", {k_: round(v, 3) for k_, v in o["base_yield_of_picked_dies"].items()})
    (Path(__file__).parent / "die_results.json").write_text(json.dumps(res, default=float))
