"""Build the Korean HTML report from EDA outputs (all numbers read from CSV/JSON written by eda.py / generate.py).
Usage: python -I src/build_report.py <outputs_dir> <sim_dir> <report_dir>
"""
import sys, os, json, shutil, html
import numpy as np, pandas as pd

OUT, SIM, REP = sys.argv[1], sys.argv[2], sys.argv[3]
T = lambda n: pd.read_csv(os.path.join(OUT, "tables", n))
S = json.load(open(os.path.join(OUT, "summary.json")))
os.makedirs(os.path.join(REP, "figs"), exist_ok=True)
for f in sorted(os.listdir(os.path.join(OUT, "figs"))):
    shutil.copy(os.path.join(OUT, "figs", f), os.path.join(REP, "figs", f))

metas = {r: json.load(open(os.path.join(SIM, f"meta_{r}_s0.5.json"))) for r in ["step", "ramp", "dynamic"]}
A = {r: pd.read_csv(os.path.join(SIM, f"designA_{r}_s0.5.csv")) for r in metas}
B = pd.read_csv(os.path.join(SIM, "designB_step_s0.5.csv"))
n_runs = sum(len(v) for v in A.values()) + len(B)
n_div = int(sum(v.diverged.sum() for v in A.values()) + B.diverged.sum())
sec = sum(m["seconds"] for m in metas.values())

T1, T3, T4, T6, T8 = T("T1_motors.csv"), T("T3_metric_sensitivity.csv"), T("T4_objective_stats.csv"), T("T6_optimum_spread.csv"), T("T8_similarity_summary.csv")
T9, T10, T11, T12, T2 = T("T9_sobol.csv"), T("T10_pareto.csv"), T("T11_physics_vs_optimum.csv"), T("T12_reference_dependence.csv"), T("T2_timeseries_examples.csv")
sim8 = T8.set_index("space"); sp6 = T6.set_index("space")
rng = lambda s: s.max() / s.min()


def tbl(df, fmt=None, cls="", caption=""):
    fmt = fmt or {}
    h = [f'<div class="tw"><table class="{cls}">']
    if caption: h.append(f"<caption>{caption}</caption>")
    h.append("<thead><tr>" + "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns) + "</tr></thead><tbody>")
    for _, r in df.iterrows():
        cells = []
        for c in df.columns:
            v = r[c]
            if c in fmt and isinstance(v, (int, float, np.floating, np.integer)) and pd.notna(v):
                s = fmt[c].format(v)
            elif isinstance(v, (float, np.floating)):
                s = f"{v:.3g}"
            else:
                s = html.escape(str(v))
            num = isinstance(v, (int, float, np.floating, np.integer))
            cells.append(f'<td class="{"n" if num else ""}">{s}</td>')
        h.append("<tr>" + "".join(cells) + "</tr>")
    h.append("</tbody></table></div>")
    return "\n".join(h)


def fig(name, cap, wide=False):
    return f'<figure class="{"wide" if wide else ""}"><img src="figs/{name}" alt="{html.escape(cap)}" loading="lazy"><figcaption>{cap}</figcaption></figure>'


f2 = lambda x: f"{x:.2f}"; f3 = lambda x: f"{x:.3f}"
# ---------------------------------------------------------------- derived statements (all from tables)
best_space = sim8.spearman_mean.idxmax()
ratio_a = rng(T11.a_q_M4); ratio_kp = rng(T11.kp_q_M5); ratio_Kp = rng(T11.Kp_q_opt)
kiM5 = T11.Ki_q_opt * 1e-4**2 / (T11.Lq_mH * 1e-3); ratio_ki = rng(kiM5)
peak_q = T3[(T3.metric == "peak") & (T3.axis == "q")]
iae_q = T3[(T3.metric == "iae") & (T3.axis == "q")]
sob_q = T9[(T9.objective == "obj_q")].groupby("var").ST.mean()
sob_d = T9[(T9.objective == "obj_d")].groupby("var").ST.mean()
dyn = T12[T12.ref == "dynamic"]; ramp = T12[T12.ref == "ramp"]

motor_tbl = T1[["motor", "p", "Rs_ohm", "Ld_mH", "Lq_mH", "psi_mWb", "Imax_A", "Udc_V", "n_nom_rpm"]].rename(columns={
    "motor": "모터", "p": "극쌍", "Rs_ohm": "Rs [Ω]", "Ld_mH": "Ld [mH]", "Lq_mH": "Lq [mH]", "psi_mWb": "ψf [mWb]",
    "Imax_A": "Imax [A]", "Udc_V": "Udc [V]", "n_nom_rpm": "정격 [rpm]"})
pi_tbl = T1[["motor", "tau_q_ms", "Ts_over_tau_q", "saliency_Lq_Ld", "we_tau_q", "emf_over_umax", "step_volt_margin"]].rename(columns={
    "motor": "모터", "tau_q_ms": "τq [ms]", "Ts_over_tau_q": "Ts/τq", "saliency_Lq_Ld": "Lq/Ld", "we_tau_q": "ωe·τq",
    "emf_over_umax": "역기전력/(Udc/2)", "step_volt_margin": "q-step 전압 여유"})
src_rows = "".join(f"<li><b>{html.escape(r.motor)}</b>: {html.escape(r.source)}</li>" for r in T1.itertuples())

sim_tbl = T8.reset_index(drop=True)[["space", "spearman_mean", "spearman_min", "rmse_z_mean", "rmse_log_mean", "transfer_regret_log10_mean", "transfer_regret_log10_max"]]
sim_tbl = sim_tbl.rename(columns={"space": "공간", "spearman_mean": "Spearman 평균", "spearman_min": "Spearman 최소", "rmse_z_mean": "RMSE(z) 평균",
                                  "rmse_log_mean": "RMSE(log) 평균", "transfer_regret_log10_mean": "전이 regret 평균", "transfer_regret_log10_max": "전이 regret 최대"})
spread_tbl = T6.rename(columns={"space": "공간", "lx_std": "최적 x 표준편차", "ly_std": "최적 y 표준편차", "lx_range": "최적 x 범위", "ly_range": "최적 y 범위"})
opt_tbl = T11[["motor", "tau_q_ms", "Kp_q_opt", "Ki_q_opt", "a_q_M4", "kp_q_M5", "zero_over_pole_q", "minimax"]].copy()
opt_tbl.insert(6, "κi_q (M5)", kiM5.values)
opt_tbl = opt_tbl.rename(columns={"motor": "모터", "tau_q_ms": "τq [ms]", "Kp_q_opt": "Kp_q*", "Ki_q_opt": "Ki_q*", "a_q_M4": "a_q* (M4)",
                                  "kp_q_M5": "κp_q* (M5)", "zero_over_pole_q": "(Ki/Kp)/(R/L)", "minimax": "minimax 목적함수"})
met_tbl = T3.pivot_table(index=["motor", "axis"], columns="metric", values="ratio_q95_q05").reset_index()[["motor", "axis", "peak", "p99", "rmse", "iae"]]
met_tbl.columns = ["모터", "축", "Peak q95/q05", "P99 q95/q05", "RMSE q95/q05", "IAE q95/q05"]
obj_tbl = T4[["motor", "diverged_pct", "sat_ratio_mean", "iae_d_min", "iae_d_median", "iae_q_min", "iae_q_median", "minimax_min"]].rename(columns={
    "motor": "모터", "diverged_pct": "발산 [%]", "sat_ratio_mean": "전압포화 비율", "iae_d_min": "IAE_d 최소", "iae_d_median": "IAE_d 중앙값",
    "iae_q_min": "IAE_q 최소", "iae_q_median": "IAE_q 중앙값", "minimax_min": "minimax 최소"})
sob_tbl = T9[T9.objective.isin(["obj_d", "obj_q"])].pivot_table(index=["motor", "objective"], columns="var", values="ST").reset_index()
sob_tbl.columns = ["모터", "목적함수"] + list(sob_tbl.columns[2:])
par_tbl = T10.rename(columns={"motor": "모터", "n_pareto": "Pareto 점 수", "best_d": "최소 IAE_d", "best_q": "최소 IAE_q", "best_minimax": "최소 minimax",
                              "corr_d_q_spearman": "IAE_d–IAE_q Spearman"})
ref_tbl = T12.rename(columns={"motor": "모터", "ref": "지령", "spearman_vs_step": "Step과 Spearman", "same_best_idx": "최적점 동일", "step_best_rank_in_ref": "Step 최적해의 순위(/200)"})
ex_tbl = T2[["motor", "kappa_p", "iae_d", "iae_q", "overshoot_q", "sat_ratio"]].rename(columns={"motor": "모터", "kappa_p": "κp", "iae_d": "IAE_d", "iae_q": "IAE_q", "overshoot_q": "q 오버슈트", "sat_ratio": "포화 비율"})
ex_spread = T2.groupby("kappa_p").iae_d.agg(lambda s: s.max() / s.min())
cross_st_max = max(T9[(T9.objective == "obj_d") & T9["var"].str.contains("_q")].ST.max(), T9[(T9.objective == "obj_q") & T9["var"].str.contains("_d")].ST.max())
dq_corr_max = T10.corr_d_q_spearman.abs().max()
reg5 = sim8.loc["M5", "transfer_regret_log10_mean"]

g = lambda sp, c: sim8.loc[sp, c]
H = f"""<title>이종 PMSM 전류제어 전이</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+KR:wght@400;500;700&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>
/* Layout: single reading column (max 980px) with wide figures; engineering-notebook palette (ink blue + signal amber) */
:root {{
  --bg:#f6f7f9; --surface:#ffffff; --ink:#18212b; --muted:#566170; --line:#d9dee5; --accent:#1f5aa6; --accent-soft:#e6eef8;
  --warn:#b4540a; --warn-soft:#fbefe3; --good:#2a7d5f; --good-soft:#e5f3ed; --figbg:#ffffff;
  --f-body:"IBM Plex Sans KR", system-ui, -apple-system, "Apple SD Gothic Neo", "Malgun Gothic", sans-serif;
  --f-mono:"IBM Plex Mono", ui-monospace, Menlo, monospace;
}}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{
  --bg:#11161c; --surface:#171e26; --ink:#e4e9ef; --muted:#9aa6b4; --line:#2a3440; --accent:#7fb0ec; --accent-soft:#1c2a3b;
  --warn:#f0a35e; --warn-soft:#33251a; --good:#6fcfa5; --good-soft:#15291f; --figbg:#f4f6f8; color-scheme:dark; }} }}
:root[data-theme="dark"] {{ --bg:#11161c; --surface:#171e26; --ink:#e4e9ef; --muted:#9aa6b4; --line:#2a3440; --accent:#7fb0ec; --accent-soft:#1c2a3b;
  --warn:#f0a35e; --warn-soft:#33251a; --good:#6fcfa5; --good-soft:#15291f; --figbg:#f4f6f8; color-scheme:dark; }}
body {{ background:var(--bg); color:var(--ink); font-family:var(--f-body); font-size:15px; line-height:1.7; }}
.wrap {{ max-width:980px; margin:0 auto; padding-block:40px 80px; padding-left:max(16px, env(safe-area-inset-left, 0px)); padding-right:max(16px, env(safe-area-inset-right, 0px)); }}
header .eyebrow {{ font-family:var(--f-mono); font-size:12px; letter-spacing:.08em; color:var(--muted); text-transform:uppercase; }}
h1 {{ font-size:30px; line-height:1.3; margin:.3em 0 .2em; text-wrap:balance; }}
h1 small {{ display:block; font-size:15px; font-weight:400; color:var(--muted); margin-top:.4em; }}
h2 {{ font-size:21px; margin:56px 0 12px; padding-top:16px; border-top:1px solid var(--line); text-wrap:balance; }}
h3 {{ font-size:16.5px; margin:30px 0 8px; }}
p, li {{ max-width:72ch; }}
.muted {{ color:var(--muted); }}
code, .mono {{ font-family:var(--f-mono); font-size:.92em; }}
.key {{ display:grid; gap:10px; margin:22px 0; }}
.key div {{ background:var(--surface); border:1px solid var(--line); border-radius:8px; padding:12px 16px; }}
.key b {{ color:var(--accent); }}
.callout {{ border-radius:8px; padding:14px 18px; margin:18px 0; }}
.callout.warn {{ background:var(--warn-soft); border:1px solid color-mix(in srgb, var(--warn) 35%, transparent); }}
.callout.good {{ background:var(--good-soft); border:1px solid color-mix(in srgb, var(--good) 35%, transparent); }}
.callout.info {{ background:var(--accent-soft); border:1px solid color-mix(in srgb, var(--accent) 30%, transparent); }}
.callout b.t {{ display:block; margin-bottom:4px; }}
figure {{ margin:22px 0; }}
figure img {{ display:block; width:100%; max-width:100%; background:var(--figbg); border:1px solid var(--line); border-radius:6px; padding:6px; box-sizing:border-box; }}
figcaption {{ font-size:13px; color:var(--muted); margin-top:6px; }}
.tw {{ overflow-x:auto; margin:14px 0 22px; border:1px solid var(--line); border-radius:6px; background:var(--surface); }}
table {{ border-collapse:collapse; width:100%; font-size:13px; font-variant-numeric:tabular-nums; }}
caption {{ text-align:left; padding:8px 12px; font-size:12.5px; color:var(--muted); caption-side:top; }}
th, td {{ padding:6px 10px; border-bottom:1px solid var(--line); white-space:nowrap; text-align:left; }}
th {{ background:var(--accent-soft); font-weight:500; }}
td.n {{ text-align:right; font-family:var(--f-mono); font-size:12.5px; }}
tbody tr:last-child td {{ border-bottom:0; }}
.eq {{ font-family:var(--f-mono); background:var(--surface); border:1px solid var(--line); border-radius:6px; padding:12px 16px; overflow-x:auto; white-space:pre; font-size:13.5px; line-height:1.6; }}
.verdict {{ display:inline-block; font-family:var(--f-mono); font-size:12px; padding:1px 8px; border-radius:99px; margin-right:6px; }}
.v-ok {{ background:var(--good-soft); color:var(--good); }} .v-no {{ background:var(--warn-soft); color:var(--warn); }} .v-tbd {{ background:var(--accent-soft); color:var(--accent); }}
nav.toc {{ background:var(--surface); border:1px solid var(--line); border-radius:8px; padding:12px 18px; margin:24px 0; font-size:14px; }}
nav.toc ol {{ margin:0; padding-left:20px; columns:2; column-gap:32px; }}
@media (max-width:640px) {{ nav.toc ol {{ columns:1; }} h1 {{ font-size:24px; }} }}
a {{ color:var(--accent); }}
a:focus-visible {{ outline:2px solid var(--accent); outline-offset:2px; }}
</style>
<div class="wrap">
<header>
  <div class="eyebrow">MDS Capstone · Direction B · Pilot EDA · GEM 3.0.3</div>
  <h1>물리 기반 제어변수 정규화와 전이 GP를 활용한 이종 PMSM 전류제어 최적화
  <small>Cross-Motor Current Control Optimization via Physics-Normalized Transfer Gaussian Processes. 이번 회차에서는 시뮬레이션 환경 구축, 문헌 모터 6종 확보, 파일럿 데이터 생성, 목적함수 EDA를 수행했습니다. GP 학습은 다음 단계입니다.</small></h1>
</header>

<div class="key">
  <div><b>먼저 답할 질문.</b> 모터마다 다르게 나타나는 전류 추종 목적함수를 물리 변환으로 얼마나 비슷하게 만들 수 있는가. 파일럿 결과, <b>가장 비슷해지는 공간은 {best_space}</b>였습니다. 모터 쌍별 Spearman 평균은 {best_space} {g(best_space,'spearman_mean'):.2f}, 원래 Gain(raw) {g('raw','spearman_mean'):.2f}, 연속시간 정규화(M4) {g('M4','spearman_mean'):.2f}입니다.</div>
  <div><b>예상과 달랐던 결과.</b> 제안안의 연속시간 무차원화 M4(a = Kp/Rs, b = Ki·L/Rs²)는 오히려 raw보다 모터 간 유사도를 떨어뜨렸습니다. 모터별 최적 a_q가 최대 {ratio_a:.0f}배 차이 나고, τq와의 상관이 log 기준 r = {S['corr_log_tau_vs_log_aM4']:.2f}입니다. 반면 샘플링 주기 Ts를 넣은 이산시간 무차원화 M5(κp = Kp·Ts/L, κi = Ki·Ts²/L)에서는 최적 κp_q의 모터 간 차이가 {ratio_kp:.2f}배, 최적 κi_q는 {ratio_ki:.2f}배에 그쳤습니다.</div>
  <div><b>물리적 해석.</b> Ts가 10 kHz로 고정된 디지털 전류제어에서는 달성 가능한 대역폭을 모터 시정수 τe가 아니라 1샘플 연산지연이 정합니다. 그래서 Gain을 정규화하는 기준 시간도 τe가 아니라 Ts가 되어야 합니다. 정규화로 지워지지 않고 남는 차이는 대부분 <b>q축 전압 여유</b>(Prius·GEM의 계단 응답이 기울기 제한을 받음, log 상관 r = {S['corr_log_voltmargin_vs_log_best_iae_q']:.2f})와 <b>적분 Gain 최적비</b>에서 나옵니다. 최적 Ki/Kp는 R/L의 {T11.zero_over_pole_q.min():.1f}–{T11.zero_over_pole_q.max():.1f}배이고, τq/Ts와 log 상관 r = {S['corr_log_tauTs_vs_log_zero_ratio']:.2f}입니다.</div>
  <div><b>목적함수 선택.</b> Peak Error는 Gain을 바꿔도 거의 변하지 않습니다(q축 q95/q05 비 {peak_q.ratio_q95_q05.min():.2f}–{peak_q.ratio_q95_q05.max():.2f}). 그래서 주 목적함수는 IAE(시간평균 |e|/Imax)로 정했습니다. IAE의 q95/q05 비는 q축 {iae_q.ratio_q95_q05.min():.1f}–{iae_q.ratio_q95_q05.max():.1f}입니다.</div>
</div>

<nav class="toc"><ol>
<li><a href="#overview">연구 개요와 이번 회차 범위</a></li><li><a href="#env">시뮬레이션 환경</a></li><li><a href="#motors">문헌 모터 데이터셋</a></li>
<li><a href="#norm">정규화 유도 (Q2)</a></li><li><a href="#design">파일럿 실험 설계</a></li><li><a href="#eda1">EDA ① 응답과 목적함수 선택</a></li>
<li><a href="#eda2">EDA ② 목적함수 형태와 최적점</a></li><li><a href="#eda3">EDA ③ 정규화별 모터 간 유사성</a></li><li><a href="#eda4">EDA ④ 민감도·Pareto·물리 관계</a></li>
<li><a href="#eda5">EDA ⑤ 지령 유형 의존성</a></li><li><a href="#hyp">가설 점검과 연구 설계 수정</a></li><li><a href="#next">다음 단계</a></li><li><a href="#repro">재현 방법</a></li></ol></nav>

<h2 id="overview">1. 연구 개요와 이번 회차 범위</h2>
{tbl(pd.DataFrame([
 ["Motivation", "신규 모터를 들여올 때마다 전류제어 Calibration 최적화를 반복해야 함 (현대차 과제: CAL 52개, 전류 추종 오차)"],
 ["Problem", "모터별 물리 특성(R, L, ψ, 전압 여유, 샘플링 주기)에 따라 목적함수와 최적 Gain이 달라짐"],
 ["Research Question", "기존 모터에서 학습한 목적함수를 신규 모터로 전이할 수 있는가"],
 ["Decision Variable", "x = [Kp_d, Ki_d, Kp_q, Ki_q] (4차원)"],
 ["Objective", "d/q축 전류 추종 오차 (주 목적함수: IAE/Imax, minimax = max(IAE_d, IAE_q))"],
 ["Simulator", "gym-electric-motor 3.0.3, Cont-CC-PMSM"],
 ["이번 회차 범위", "환경 구축 · 문헌 모터 6종 · 파일럿 14k회 · 목적함수 EDA · 정규화 4종 비교"],
 ["제외 범위", "고장 진단, 불확실성 추정, 복잡한 샘플링 전략 (사용자 지정)"]], columns=["구분", "내용"]))}

<h2 id="env">2. 시뮬레이션 환경 (GEM)</h2>
<p>플랜트로 GEM의 <code>Cont-CC-PMSM-v0</code>을 씁니다. 이상 DC 전원, 연속 B6 인버터, 정속 부하로 구성했고 제어 주기는 Ts = 100 µs입니다. 제어기는 GEM 바깥에서 직접 구현했으며, 실제 DSP 전류제어에서 문제가 되는 비이상성을 일부러 넣었습니다.</p>
<ul>
<li><b>1샘플 연산지연</b>: GEM <code>DeadTimeProcessor(steps=1)</code>. 지령 전압이 한 주기 늦게 인가됩니다.</li>
<li><b>전압 포화</b>: |u_dq| ≤ Udc/2 (GEM B6 선형 범위). 원형으로 제한하고, 조건부 적분으로 anti-windup을 겁니다.</li>
<li><b>교차결합 보상</b>: 공칭 파라미터로 전향보상합니다(u_d,ff = −ωe·Lq·iq, u_q,ff = ωe(Ld·id + ψ)). 파라미터 오차 옵션(<code>param_err</code>)도 구현했지만 이번 파일럿에서는 0으로 두었습니다.</li>
<li><b>측정</b>: 이상 측정이며 잡음은 넣지 않았습니다. 같은 Gain이면 결과가 결정론적으로 같습니다.</li>
</ul>
<div class="callout info"><b class="t">GEM 사용 시 확인한 사항</b>GEM 3.x는 <code>limit_values</code>/<code>nominal_values</code> 키를 쓰고, dq 행동값은 Udc/2로 정규화됩니다(0.2 → 30 V @ Udc = 300 V로 확인). 실행 속도는 약 1.4만 step/s, 22 ms 에피소드 한 번에 약 0.02 s입니다. 전체 {n_runs:,}회가 약 {sec/60:.1f}분(3개 프로세스 병렬 합산)에 끝났습니다.</div>

<h2 id="motors">3. 문헌 모터 데이터셋 (Q3)</h2>
<p>무작위 가상 모터 대신 출처가 있는 실제 모터 6종을 썼습니다. 57 W 서보부터 50 kW급 EV 트랙션 모터까지이며, 시정수 τq는 {T1.tau_q_ms.min():.2f}–{T1.tau_q_ms.max():.1f} ms로 약 {rng(T1.tau_q_ms):.0f}배, 돌극비 Lq/Ld는 {T1.saliency_Lq_Ld.min():.2f}–{T1.saliency_Lq_Ld.max():.2f}입니다.</p>
{tbl(motor_tbl, caption="표 1. 모터 파라미터 (data/motors.json)")}
{tbl(pi_tbl, caption="표 2. 정규화와 관련된 무차원량 (시험 속도 = 정격의 50%, Ts = 100 µs). 'q-step 전압 여유' = (Udc/2 − ωe·ψ) / (Lq·0.5·Imax/Ts)")}
{fig("F01_motor_overview.png", "그림 1. 모터 6종의 시정수, Ts/τq, 돌극비, 시험 속도에서의 역기전력 비율")}
<div class="callout warn"><b class="t">출처와 가정 (값마다 원문 확인)</b><ul style="margin:0">{src_rows}</ul>
Prius·McMaster의 Ld/Lq/ψ는 FEA나 측정 플럭스맵에 맞춘 기준값이라 실제로는 전류에 따라 변합니다. 관성 J는 정속 부하라서 결과에 영향이 없고, 일부 값은 자리채움입니다. GEM 기본 모터가 Brusa HSM16.17.12라는 통설은 GEM 코드에서 확인되지 않아 'GEM-IPM'으로 표기했습니다. Teknic M-2310P도 확보했지만(TI MotorWare) BLY171D와 특성이 비슷해 이번 파일럿에서는 뺐습니다.</div>

<h2 id="norm">4. 물리 기반 Gain 정규화 유도 (Q2)</h2>
<h3>4-1. 연속시간 (제안안 M4)</h3>
<div class="eq">교차결합이 보상되었다고 가정한 축별 플랜트   G(s) = 1 / (L s + R),    PI   C(s) = Kp + Ki/s
폐루프   H(s) = (Kp s + Ki) / (L s² + (R + Kp) s + Ki)
u = s·τe,  τe = L/R  로 두면     H(u) = (a u + b) / (u² + (1 + a) u + b),    a = Kp/R,  b = Ki·L/R²</div>
<p>이 결과는 시간축을 τe로 스케일했을 때만 성립합니다. 실제 평가는 물리 시간(ms)으로, 같은 Ts로 이뤄지므로 모터마다 Ts/τe가 다르면 같은 (a, b)라도 같은 응답이 나오지 않습니다. 이번 모터 세트에서 Ts/τq는 {T1.Ts_over_tau_q.min():.4f}–{T1.Ts_over_tau_q.max():.3f}입니다.</p>
<h3>4-2. 이산시간 (M5, 이번에 추가)</h3>
<div class="eq">ZOH 이산화 플랜트   i[k+1] = e^(−Ts/τe) i[k] + (1 − e^(−Ts/τe))/R · u[k−1]      (u[k−1]: 1샘플 지연)
Ts ≪ τe 이면           i[k+1] ≈ i[k] + (Ts/L) · u[k−1]
PI (forward Euler)     u[k] = Kp e[k] + Ki Ts Σ e[j]
→ 폐루프 특성다항식은 다음 두 무차원 Gain과 (작은) Ts/τe 만의 함수:
      κp = Kp·Ts/L ,   κi = Ki·Ts²/L          (+ Ts/τe → 0 극한에서 사라짐)</div>
<p>τe가 Ts보다 훨씬 길면(여기서는 τq/Ts = {(1/T1.Ts_over_tau_q).min():.0f}–{(1/T1.Ts_over_tau_q).max():.0f}) 저항 R은 폐루프 동특성에서 빠지고, 인덕턴스 L과 Ts만 남습니다. 1샘플 지연이 있을 때 안정성과 대역폭은 κp로 정해지고, 고전 디지털 설계 규칙(ωc·Ts ≈ 0.1–0.3)이 바로 κp 기준입니다. M3(대역폭 기준, Kp/(L·ωb))는 ωb가 상수라서 Kp 축이 M5와 상수배 차이만 납니다. 반면 Ki 축은 R로 나누기 때문에 M5와 다릅니다.</p>
<h3>4-3. 모터 간 목적함수가 같아지는 조건</h3>
<p>무차원 폐루프가 같아지려면 다음 항목이 모두 맞아야 합니다. 이번 EDA는 각 항목이 실제로 얼마나 깨지는지를 확인합니다.</p>
{tbl(pd.DataFrame([
 ["κp, κi (또는 a, b)", "정규화가 맞추는 대상", "—"],
 ["Ts/τe", "M5에서는 Ts≪τe이면 무시 가능 / M4에서는 시간 스케일 자체가 다름", "표 2"],
 ["지령 크기/Imax, 평가창/Ts", "오차를 Imax로, 시간을 같은 물리 창으로 평가", "설계로 고정"],
 ["전압 여유 (Udc/2 − ωe·ψ)/(L·ΔI/Ts)", "정규화로 제거 불가. 포화 시 기울기 제한 응답", "그림 15 좌"],
 ["ωe·τe (교차결합)", "전향보상이 완벽하면 사라지지만, 1샘플 지연 탓에 잔류함", "표 2"],
 ["돌극비, 파라미터 오차", "d/q 축별 정규화로 흡수. 보상 오차는 남음", "향후 실험"]], columns=["무차원 군", "의미", "근거"]))}

<h2 id="design">5. 파일럿 실험 설계</h2>
{tbl(pd.DataFrame([
 ["Design A (전역 4D)", f"LHS {metas['step']['n']}점 × 모터 6종 × 지령 3종(step/ramp/dynamic)", f"{sum(len(v) for v in A.values()):,}",
  "κp ∈ [10^−2, 1], κi ∈ [10^−5, 10^−1] (log-uniform, 축별). 모든 모터에 같은 단위 큐브 설계(seed 2026)"],
 ["Design B (q축 2D 단면)", f"공간 4종(raw/M3/M4/M5) × {metas['step']['grid']}×{metas['step']['grid']} 격자 × 모터 6종", f"{len(B):,}",
  "각 공간에서 모든 모터가 같은 격자점을 공유 → 점대점 비교 가능. d축 Gain은 ωc = 0.1/Ts 극-영점 상쇄 설계로 고정"],
 ["운전 조건", "속도 = 정격 50%, Udc = 모터별 공칭값, Ts = 100 µs 고정", "—", "Step: id* → −0.3 Imax @2 ms, iq* → 0.5 Imax @12 ms, 22 ms 평가"],
 ["목적함수", "IAE_d, IAE_q (시간평균 |e|/Imax, t ≥ 2 ms), minimax = max(IAE_d, IAE_q)", "—", f"발산 {n_div}건 (발산 시 1.0으로 대체할 예정이었음)"]],
 columns=["구분", "구성", "실행 수", "비고"]))}
<p class="muted">계획서의 27,000회 전체 조합(모터 5 × Gain 200 × Udc 3 × 속도 3 × 지령 3) 대신, 단일 운전 조건으로 먼저 함수 구조를 확인했습니다. 실행 비용이 낮아(1회 ≈ 0.02 s) 전체 조합도 직렬 약 10분이면 끝납니다.</p>

<h2 id="eda1">6. EDA ① 전류 응답과 목적함수 선택</h2>
{fig("F02_timeseries_examples.png", "그림 2. 같은 M5 Gain(κp = 0.02 / 0.1 / 0.5, 극-영점 상쇄)을 모터 6종에 적용했을 때의 id/iq 응답. 점선이 지령입니다. 전압 여유가 작은 Prius2004와 GEM-IPM은 κp가 커지면 q축 계단이 램프처럼 기울기 제한을 받습니다.", wide=True)}
<p>같은 κp를 쓰면 τq가 {rng(T1.tau_q_ms):.0f}배 다른 모터들이 거의 같은 응답을 냅니다. 모터 간 IAE_d의 최대/최소 비는 κp = 0.02일 때 {ex_spread.loc[0.02]:.2f}, 0.1일 때 {ex_spread.loc[0.1]:.2f}, 0.5일 때 {ex_spread.loc[0.5]:.2f}입니다. Gain이 클수록 차이가 벌어지는데, 대부분 전압 포화와 연산지연 때문입니다.</p>
{tbl(ex_tbl, caption="표 3. 그림 2 사례의 지표")}
{fig("F03_metric_sensitivity_boxplots.png", "그림 3. Design A(step) 200점에서 지표별 분포(log). Peak는 Gain에 거의 반응하지 않습니다.", wide=True)}
{tbl(met_tbl, caption="표 4. 지표별 동적 범위 = 상위 5% / 하위 5% 값의 비 (1에 가까울수록 Gain에 둔감)")}
<div class="callout good"><b class="t">결정: 주 목적함수는 IAE</b>계단 입력이 바뀌는 순간의 오차는 모든 Gain에서 같으므로 Peak(q축 동적 범위 {peak_q.ratio_q95_q05.min():.2f}–{peak_q.ratio_q95_q05.max():.2f}배)와 P99는 목적함수로 쓰기 어렵습니다. d축 Peak가 일부 모터에서 변하는 것은 q축 계단 때의 교차결합 외란 때문입니다. IAE는 {T3[T3.metric=='iae'].ratio_q95_q05.min():.1f}–{T3[T3.metric=='iae'].ratio_q95_q05.max():.1f}배로 가장 민감해 주 목적함수로, RMSE는 보조 목적함수로 씁니다.</div>
{fig("F04_objective_distributions.png", "그림 4. 모터별 목적함수 분포(Design A, step)", wide=True)}
{tbl(obj_tbl, caption="표 5. 목적함수 기술통계 (Design A, step, 200점/모터)")}

<h2 id="eda2">7. EDA ② 목적함수 형태와 최적점 (q축 단면)</h2>
{fig("F05_contours_by_space.png", "그림 5. q축 (Kp_q, Ki_q) 단면의 log10 IAE_q. 행은 정규화 공간, 열은 모터이며 빨간 별이 격자 최적점입니다. 공간마다 별도의 공통 격자를 씁니다.", wide=True)}
<p>raw와 M4 행에서는 좋은 영역(노란색)이 모터마다 다른 위치에 있습니다. M5 행에서는 모든 모터의 좋은 영역이 log κp ≈ −0.5 부근의 같은 세로 띠로 정렬됩니다. M4 격자에서 Prius2004와 GEM-IPM의 최적점이 위쪽 경계에 붙은 것은 이 두 모터의 최적 b가 격자 범위를 넘기 때문입니다. M4가 불리한 비교일 수 있어 경계 영향이 없는 Design A 결과(표 8)로 다시 확인했습니다.</p>
{fig("F06_optimum_location_by_space.png", "그림 6. 공간별 모터 최적점 위치. 점들이 모일수록 최적 Gain을 그대로 전이하기 쉽습니다.", wide=True)}
{tbl(spread_tbl, caption="표 6. 공간별 모터 간 최적점 분산 (log10 단위, Design B)")}
{fig("F09_profile_functions.png", "그림 7. Profile function: 각 Kp 좌표에서 Ki에 대해 최소화한 log IAE_q", wide=True)}
{fig("F10_designA_scatter_by_space.png", "그림 8. Design A 전체 점: 정규화된 Kp_q 대 IAE_q. M5에서 모터별 곡선이 겹치고(collapse), M4에서는 좌우로 흩어집니다.", wide=True)}

<h2 id="eda3">8. EDA ③ 정규화별 모터 간 유사성 (H1의 핵심)</h2>
<p>공간마다 공통 격자(Design B, 441점) 위에서 모터 쌍 15개의 log IAE_q를 비교했습니다. <b>전이 regret</b>은 모터 i의 격자 최적점을 모터 j에 그대로 적용했을 때 모터 j의 log10 IAE가 자신의 최적값보다 얼마나 나빠지는지입니다. 0.1은 약 26% 악화를 뜻합니다.</p>
{tbl(sim_tbl, caption="표 7. 공간별 모터 간 유사성 요약 (모터 쌍 15개). M2(z-score)는 log Gain에 적용하면 같은 설계 상자에서 M5와 동일해지므로 따로 두지 않았습니다.")}
{fig("F08_similarity_by_space.png", "그림 9. 공간별 쌍별 Spearman ρ(좌)와 전이 regret(우)")}
{fig("F07_similarity_heatmaps.png", "그림 10. 공간별 모터 쌍 Spearman ρ 행렬", wide=True)}
<div class="callout warn"><b class="t">H1 판정: 정규화 방식에 따라 결과가 갈림</b>M5(이산시간)와 M3는 raw보다 유사도를 높였습니다. Spearman 평균은 {g('M5','spearman_mean'):.2f}/{g('M3','spearman_mean'):.2f}로 raw {g('raw','spearman_mean'):.2f}보다 높고, 전이 regret 평균은 {g('M5','transfer_regret_log10_mean'):.3f}/{g('M3','transfer_regret_log10_mean'):.3f}로 raw {g('raw','transfer_regret_log10_mean'):.3f}보다 작습니다. 반면 제안안 M4는 Spearman {g('M4','spearman_mean'):.2f}, regret {g('M4','transfer_regret_log10_mean'):.3f}으로 raw보다 나빴습니다. 따라서 'τe 기반 무차원화가 모터 간 차이를 줄인다'는 가설은 고정 Ts 디지털 제어라는 이번 조건에서 기각되고, 'Ts 기반 무차원화가 줄인다'는 가설은 지지됩니다. 다만 전압 여유가 작은 모터 쌍에서는 M5도 ρ가 {g('M5','spearman_min'):.2f}까지 떨어집니다. Transfer GP의 모터별 항 h_m이 맡아야 할 부분이 바로 이것입니다.</div>

<h2 id="eda4">9. EDA ④ 민감도 · d/q Trade-off · 물리 관계</h2>
{fig("F11_sobol_total.png", "그림 11. Sobol 총효과 지수 S_T. Design A에 RandomForest 대리모델을 맞추고 Saltelli 표본으로 계산했습니다(입력은 M5 좌표).", wide=True)}
<p>IAE_d는 d축 Gain만, IAE_q는 q축 Gain만으로 거의 설명됩니다. 평균 S_T는 log κp_d → IAE_d {sob_d['log κp_d']:.2f}, log κp_q → IAE_q {sob_q['log κp_q']:.2f}이고, 반대 축 Gain의 S_T는 최대 {cross_st_max:.3f}입니다. 비간섭 보상이 잘 작동해 4D 문제가 사실상 2D + 2D로 나뉩니다. 적분 Gain의 비중은 τq가 짧은 BLY171D에서만 큽니다.</p>
{tbl(sob_tbl, caption="표 8a. Sobol 총효과 지수 (모터 × 목적함수)")}
{fig("F12_pareto_dq.png", "그림 12. d/q 오차 산점도와 Pareto front (Design A, step)")}
{tbl(par_tbl, caption=f"표 9. Pareto 요약. IAE_d와 IAE_q의 상관이 약해(|ρ| ≤ {dq_corr_max:.2f}) 두 축을 동시에 개선할 수 있고, 그 결과 Pareto front가 작습니다.")}
{fig("F13_physics_vs_optimal_gain.png", "그림 13. 모터 물리량과 최적 Gain (Design A minimax 최적점)", wide=True)}
{tbl(opt_tbl, caption="표 8. 모터별 최적 Gain (Design A, minimax 기준). 경계 영향이 없는 결과입니다.")}
<p>log 상관으로 보면 raw 최적 Kp_q는 Lq와 r = {S['corr_log_L_vs_log_Kp_raw']:.2f}로 비례합니다(Kp ∝ L/Ts). M4의 a_q는 τq와 r = {S['corr_log_tau_vs_log_aM4']:.2f}로 따라 움직여 정규화가 실패한 것으로 보이고, M5의 κp_q는 τq와 r = {S['corr_log_tau_vs_log_kpM5']:.2f}로 사실상 독립입니다. 모터 간 최적값의 최대/최소 비는 raw Kp {ratio_Kp:.1f}배, M4 a {ratio_a:.0f}배, M5 κp {ratio_kp:.2f}배입니다.</p>
{fig("F15_nonideal_groups.png", "그림 14. 정규화로 지워지지 않는 차이. 좌: q축 전압 여유가 작을수록 달성 가능한 최소 IAE_q가 커집니다. 우: τq/Ts가 클수록 최적 적분 영점이 극-영점 상쇄(=1)에서 멀어집니다.")}

<h2 id="eda5">10. EDA ⑤ 지령 유형 의존성</h2>
{fig("F14_reference_type_dependence.png", "그림 15. 같은 Gain 200점의 minimax 목적함수: Step 대 Ramp/Dynamic", wide=True)}
{tbl(ref_tbl, caption="표 10. 지령 유형 간 순위 일치도. 'Step 최적해의 순위' = Step에서 고른 최적 Gain이 다른 지령에서 200개 중 몇 위인지")}
<p>Ramp는 Step과 순위가 꽤 일치합니다(Spearman {ramp.spearman_vs_step.min():.2f}–{ramp.spearman_vs_step.max():.2f}). Dynamic은 일치도가 낮고({dyn.spearman_vs_step.min():.2f}–{dyn.spearman_vs_step.max():.2f}), Step 최적해가 Dynamic에서 {dyn.step_best_rank_in_ref.min()}–{dyn.step_best_rank_in_ref.max()}위로 밀립니다. 목적함수는 지령 유형에 따라 달라지므로 운전 조건 c에 지령 유형을 넣거나, 여러 지령을 가중합한 목적함수를 정의해야 합니다.</p>

<h2 id="hyp">11. 가설 점검과 연구 설계 수정</h2>
{tbl(pd.DataFrame([
 ["H1 물리 정규화는 모터 간 목적함수 차이를 줄인다", "부분 지지", "M5/M3는 지지, M4(τe 기반)는 기각. 연구의 물리적 기여를 'Ts·지연을 포함한 이산시간 무차원화'로 고쳐 잡는 것을 제안"],
 ["H2 물리 Transfer GP는 독립 GP보다 적은 데이터로 근사한다", "다음 단계", f"M5 공간의 높은 순위 상관(평균 ρ = {g('M5','spearman_mean'):.2f})은 zero-shot 사전분포로 쓸 만하다는 근거. h_m은 전압 여유·적분 영점 차이를 학습해야 함"],
 ["H3 전이로 신규 모터의 실험 횟수를 줄인다", "다음 단계", f"M5에서 최적점을 그대로 옮겨도 regret이 평균 {reg5:.3f} log10(약 {(10**reg5-1)*100:.0f}%)이라 Baseline 1이 이미 강함 → 비교 기준을 높여야 함"],
 ["Baseline 2 (물리 대역폭 설계)의 위력", "주의", f"최적 κp_q = {T11.kp_q_M5.min():.2f}–{T11.kp_q_M5.max():.2f}, κi_q = {kiM5.min():.3f}–{kiM5.max():.3f}로 6종이 좁은 범위에 모임. GP의 명분은 '포화·지연·지령 다양성·파라미터 오차가 있는 조건'에서 찾아야 함"]],
 columns=["가설", "판정", "근거와 수정안"]))}
<div class="callout info"><b class="t">연구 질문 재정의 제안</b>이 조건에서는 '정규화만으로 문제가 상당 부분 풀린다'(계획서의 경고)가 실제로 확인됐습니다. Transfer GP의 존재 이유를 분명히 하려면 정규화로 지워지지 않는 요인을 실험 축으로 키워야 합니다. ① 운전 조건(속도·Udc → 전압 여유) ② Ts를 모터별로 바꾸기(M4와 M5 분리) ③ 파라미터 오차와 포화가 있는 비보상 조건 ④ 지령 다양성. 이 요인들에서 정규화 후 잔차 h_m이 커질 때 GP 전이가 Baseline 1/2를 이기는지가 핵심 결과가 됩니다.</div>

<h2 id="next">12. 다음 단계</h2>
<ol>
<li><b>운전 조건 확장</b>: 속도 3수준 × Udc 3수준 × 지령 3종, Design A 200점 → 6 × 200 × 27 = 32,400회 (1회 ≈ 0.02 s 기준 약 11분).</li>
<li><b>M4 대 M5 분리 실험</b>: Ts를 모터별로 τe에 비례하게 바꾼 조건을 추가합니다. 이 조건에서는 M4도 맞아야 합니다.</li>
<li><b>비이상 조건</b>: 비간섭 보상 파라미터 오차 ±20%, 측정 잡음, 인버터 데드타임.</li>
<li><b>GP 단계</b>: Independent / Pooled / Multi-task(ICM) / Physics-normalized / Physics-normalized Transfer GP를 Leave-One-Motor-Out, few-shot 0/5/10/20/50으로 평가하고, 같은 최적화기와 같은 예산을 씁니다.</li>
<li><b>모터 추가</b>: Teknic M-2310P, Prius 2010(ψ는 그래프에서 읽기), Miao 2018 표 4.1의 IPMSM.</li>
</ol>

<h2 id="repro">13. 재현 방법</h2>
<div class="eq">cd pmsm
.venv/bin/python -I src/generate.py data/motors.json data/sim --n 200 --grid 21 --ref step
.venv/bin/python -I src/generate.py data/motors.json data/sim --n 200 --ref ramp --skip-slices
.venv/bin/python -I src/generate.py data/motors.json data/sim --n 200 --ref dynamic --skip-slices
.venv/bin/python -I src/eda.py data/motors.json data/sim outputs
.venv/bin/python -I src/build_report.py outputs data/sim report</div>
<p class="muted">코드: <code>src/sim.py</code>(GEM 환경·PI·지표), <code>src/normalize.py</code>(M1–M5), <code>src/generate.py</code>, <code>src/eda.py</code>(그림 15장, 표 12개, summary.json), <code>src/build_report.py</code>. 이 페이지의 수치는 모두 <code>outputs/tables/*.csv</code>와 <code>outputs/summary.json</code>에서 읽었습니다. 이전 ITSC 탐색 자료(CEITEC/KAIST 원본 포함)는 <code>pmsm/itsc_scouting/</code>에 보관했습니다.</p>
<p class="muted">참고: Tighineanu et al., Transfer Learning with Gaussian Processes for Bayesian Optimization, AISTATS 2022 · Balakrishna et al., gym-electric-motor (JOSS 2021, upb-lea) · Zezula et al. arXiv 2504.12193 · Miao, McMaster PhD thesis 2018 · ORNL/TM-2004/247, ORNL/TM-2010/253 · TI MotorWare user.h · MathWorks Motor Control Blockset.</p>
</div>
"""
open(os.path.join(REP, "index.html"), "w").write(H)
print("written", os.path.join(REP, "index.html"), len(H))
