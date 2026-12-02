"""(1) Twin-motor test of the similarity law in GEM: physically different motors with identical Pi groups.
(2) Model-only (zero-data) gain selection: argmin of the dimensionless model, re-simulated in GEM, vs textbook rule.
Usage: python -I src/model_opt.py <motors.json> <sim_cond_dir> <out_dir>"""
import sys, os, json, warnings
from dataclasses import replace
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.stats import qmc
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import Motor, make_env, run_episode, metrics
from dimless_model import pi_groups, simulate

warnings.filterwarnings("ignore")
Ts = 1e-4
LO = np.array([-2, -5, -2, -5.0]); HI = np.array([0, -1, 0, -1.0])


def gem_F(m, sp, z_list, ref="step", env=None):
    om = sp * m.n_nom * np.pi / 30; env = env or make_env(m, om, Ts); out = []
    for z in z_list:
        kp_d, ki_d, kp_q, ki_q = 10 ** np.asarray(z)
        e = metrics(run_episode(m, (kp_d * m.ld / Ts, ki_d * m.ld / Ts**2, kp_q * m.lq / Ts, ki_q * m.lq / Ts**2), om, ref=ref, tau=Ts, env=env), m, tau=Ts)
        f = lambda v: min(v, 1.0) if np.isfinite(v) else 1.0
        out.append((f(e["iae_d"]), f(e["iae_q"])))
    return np.array(out)


def opt_task(args):
    md, sp, uf, ref, fbest, frule = args
    m = replace(Motor(**md), u_dc=md["u_dc"] * uf)
    P = pi_groups(Motor(**md), sp, uf)
    rng = np.random.default_rng(3)
    cand = np.vstack([LO + rng.random((6000, 4)) * (HI - LO)])
    jd, jq = simulate(P, cand, ref=ref); z = cand[np.maximum(jd, jq).argmin()]
    # local refinement on the model only (no GEM calls): small random search around z
    loc = np.clip(z + rng.normal(0, 0.08, (3000, 4)), LO, HI); jd2, jq2 = simulate(P, loc, ref=ref)
    z2 = loc[np.maximum(jd2, jq2).argmin()]
    Fm = gem_F(m, sp, [z2], ref=ref)[0].max()
    return dict(motor=md["name"], speed=sp, udc=uf, ref=ref, F_model_opt=Fm, F_rule=frule, F_best=fbest,
                z_kpd=z2[0], z_kid=z2[1], z_kpq=z2[2], z_kiq=z2[3])


if __name__ == "__main__":
    MJ, SIMD, OUT = sys.argv[1:4]
    TAB = os.path.join(OUT, "tables_model"); os.makedirs(TAB, exist_ok=True)
    mds = json.load(open(MJ)); motors = {d["name"]: Motor(**d) for d in mds}
    # ---------------- (1) twins of BLY171D and Prius2004: same Pi groups, different physical size
    U = qmc.LatinHypercube(d=4, seed=11).random(120); Zs = LO + U * (HI - LO)
    trows = []
    for base, (kL, kI, kp) in [("BLY171D", (10.0, 0.5, 2)), ("Prius2004", (0.1, 4.0, 2))]:
        m = motors[base]
        # L, R scaled by kL (tau kept), Imax by kI; Udc and psi scaled to keep nu and eta; pole pairs x kp and speed / kp keep we
        kU = kL * kI
        tw = replace(m, name=base + "-twin", rs=m.rs * kL, ld=m.ld * kL, lq=m.lq * kL, i_max=m.i_max * kI, u_dc=m.u_dc * kU,
                     psi=m.psi * kU, p=m.p * kp, n_nom=m.n_nom / kp)
        P0, P1 = pi_groups(m, 0.5), pi_groups(tw, 0.5)
        F0, F1 = gem_F(m, 0.5, Zs), gem_F(tw, 0.5, Zs)
        Fmod = np.column_stack(simulate(P0, Zs))
        for i in range(len(Zs)):
            trows.append(dict(base=base, i=i, F_orig=F0[i].max(), F_twin=F1[i].max(), F_model=Fmod[i].max()))
        print(base, {k: (round(P0[k], 5), round(P1[k], 5)) for k in P0},
              "twin physical:", dict(Rs=tw.rs, Lq=tw.lq, Imax=tw.i_max, Udc=tw.u_dc, psi=tw.psi, p=tw.p, n=tw.n_nom))
    TW = pd.DataFrame(trows); TW.to_csv(os.path.join(TAB, "twin_test.csv"), index=False)
    for b, g in TW.groupby("base"):
        print(b, "max |log10 twin - log10 orig| =", np.abs(np.log10(g.F_twin) - np.log10(g.F_orig)).max().round(5),
              " corr model-GEM =", np.corrcoef(np.log10(g.F_model), np.log10(g.F_orig))[0, 1].round(4))
    # ---------------- (2) model-only gain selection on all 162 cases
    D = pd.read_csv(os.path.join(SIMD, "conditions.csv")); D["F"] = np.maximum(D.obj_d, D.obj_q)
    KEY = ["motor", "speed", "udc", "ref"]; FB = D.groupby(KEY).F.min(); FR = D[D.kind == "rule"].set_index(KEY).F
    tasks = [(next(d for d in mds if d["name"] == k[0]), k[1], k[2], k[3], FB.loc[k], FR.loc[k]) for k in FB.index]
    with Pool(8) as pool:
        R = pd.DataFrame(pool.map(opt_task, tasks))
    R["F_best2"] = np.minimum(R.F_best, R.F_model_opt)  # model may beat the earlier reference
    R["model_regret_pct"] = 100 * (R.F_model_opt / R.F_best2 - 1); R["rule_regret_pct"] = 100 * (R.F_rule / R.F_best2 - 1)
    R.to_csv(os.path.join(TAB, "model_opt_vs_rule.csv"), index=False)
    print(R.groupby("ref")[["model_regret_pct", "rule_regret_pct"]].median().round(1))
    print(R.groupby("speed")[["model_regret_pct", "rule_regret_pct"]].median().round(1))
    print("overall median", R.model_regret_pct.median().round(2), R.rule_regret_pct.median().round(2),
          " share model<=5%:", (R.model_regret_pct <= 5).mean().round(3), " model beats ref:", (R.F_model_opt < R.F_best).mean().round(3))
