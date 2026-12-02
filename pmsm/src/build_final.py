"""Report: problem -> physics model Phi (4 gains + 6 dimensionless numbers) -> residual GP definition -> GP learning -> results.
Numbers from outputs JSON/CSV. Usage: python -I src/build_final.py <outputs_dir> <report_dir>"""
import sys, os, json, shutil
import pandas as pd

OUT, REP = sys.argv[1], sys.argv[2]
fd = os.path.join(REP, "figs"); shutil.rmtree(fd, ignore_errors=True); os.makedirs(fd)
FIG = {"P1": "figs_motivation/P1_motivation.png", "MF2": "figs_model/MF2_model_vs_gem.png", "Q2": "figs_exp/Q2_selection.png", "R1": "figs_exp/R1_ablation.png",
       **{k: f"figs_eda2/{v}.png" for k, v in [("T1", "T1_optimum_spread"), ("T2", "T2_landscape_overlap"), ("T3", "T3_ladder"), ("T4", "T4_residual_structure"),
                                                ("T5", "T5_residual_similarity"), ("T6", "T6_delta"), ("T7", "T7_optimum_shift"), ("T0", "T0_optimum"), ("T4b", "T4b_residual_gain"), ("T8", "T8_gp_weights"), ("T5m", "T5m_similarity_per_motor"), ("T5b", "T5m_borrow_per_motor")]}, "C1": "figs_exp/C1_cost_reduction.png", "T4c": "figs_eda2/T4c_gain_input_why.png"}
for v in FIG.values(): shutil.copy(os.path.join(OUT, v), fd)
J = lambda n: json.load(open(os.path.join(OUT, n)))
MOT, SM, EX, E2, OP = J("summary_motivation.json"), J("summary_model.json"), J("summary_exp.json"), J("summary_eda2.json"), J("summary_opt.json")
stp = {d["case"]: d for d in OP["step"]}
QS = J("summary_q2.json"); GWY = J("summary_gainwhy.json")
import glob as _g, numpy as _np
_sw = _np.vstack([_np.loadtxt(f, usecols=(5, 6)) for f in sorted(_g.glob(os.path.join(OUT, "tables_eda2", "sweep_*.txt")))])
SW = dict(n=len(_sw), better=int((_sw[:, 1] < _sw[:, 0]).sum()), worse=int((_sw[:, 1] > _sw[:, 0]).sum()), mean_phi=_sw[:, 0].mean(), mean_g=_sw[:, 1].mean(), over_phi=100 * (_sw[:, 0] > 10).mean(), over_g=100 * (_sw[:, 1] > 10).mean()); T5M = pd.DataFrame(J("summary_t5m.json")); _gb = (T5M.gain_g_vs_mean_pct > 0).sum()
RG = J("summary_resgain.json"); GW = J("summary_gpw.json"); gwf = sorted(GW["fam_weight_share"].items(), key=lambda kv: -kv[1])
import re, numpy as np
_ls = np.array([[float(x) for x in re.search(r"length_scale=\[([^\]]+)\]", k).group(1).split(",")] for i in J("exp_kernel/meta.json")["info"] for k in i["GKS"]])
LSm = np.median(_ls, axis=0); LSlo = np.percentile(_ls, 25, axis=0); LShi = np.percentile(_ls, 75, axis=0)
_snm = ["s₁ (Ts/τd)", "s₂ (Ts/τq)", "s₃ (Lq/Ld)", "s₄ (ωe·Ts, 속도)", "s₅ (역기전력 비중)", "s₆ (전압 여유)"]
_f = lambda v: f"{v:.1f}" if v < 10 else f"{v:.0f}"
_lab = lambda v: "<b>중요</b>" if v < 3 else ("약함" if v < 50 else "무시")
lsrows = "".join(f"<tr><td>{_snm[j]}</td><td class='n'>{LSm[4+j]:.1f}</td><td class='n'>{_f(LSlo[4+j])} – {_f(LShi[4+j])}</td><td>{_lab(LSm[4+j])}</td></tr>" for j in range(6))
KW = pd.read_csv(os.path.join(OUT, "tables_exp", "kernel_wilcoxon.csv")); kwr = KW[(KW.metric == "rmse_logF") & (KW.vs == "GK")].set_index("N").GKS_better_share
AB = pd.read_csv(os.path.join(OUT, "tables_exp", "ablation.csv")); al = AB.pivot(index="key", columns="N", values="loss"); ar = AB.pivot(index="key", columns="N", values="rmse")
Q2 = pd.read_csv(os.path.join(OUT, "tables_exp", "q2_summary.csv")); q2m = Q2.pivot(index="strategy", columns="N", values="median_regret")
q2s = Q2.pivot(index="strategy", columns="N", values="share_le5"); q2b = Q2.pivot(index="strategy", columns="N", values="median_regret_best_measured")
twin = max(SM["twin_maxdiff_BLY171D"], SM["twin_maxdiff_Prius2004"])
img = lambda k, cap: f'<figure><img src="figs/{os.path.basename(FIG[k])}" alt="{cap}"><figcaption>{cap}</figcaption></figure>'
cell = lambda v, f="{:.0f}%": "—" if pd.isna(v) else f.format(v)
t3 = E2["T3"]; t4 = E2["T4"]; t5 = E2["T5"]; t6 = E2["T6"]; t7 = E2["T7"]
ph, pg, pgd = "Φ only", "Φ + g", "Φ + g + δ (10 runs)"
P = "PHYS_GKS"; NIT = 5 * 3 * 9 * 10
# ablation table
AN = [("S0", "GP만 (물리 없음, 전이 없음)"), ("S1", "전이 GP (물리 없음)"), ("S2", "Multi-task GP (물리 없음)"),
      ("G0", "물리 + 잔차 상수 보정"), ("GK", "물리 + 잔차 GP g(κ)"), (P, "<b>물리 + 잔차 GP g(κ, s) (제안)</b>")]
abrows = "".join(f"<tr><td>{nm}</td>" + "".join(f"<td class='n'>{cell(al.loc[k, n]) if n in al.columns else '—'}</td>" for n in [0, 5, 10, 20, 50])
                 + f"<td class='n'>{cell(ar.loc[k, 0], '{:.3f}')}</td></tr>" for k, nm in AN)
QN = {"S0-BO": "GP만 + 순차 BO", "S4-RND": "제안 모델 + 무작위", "S4-LOC": "제안 모델 + 최적점 주변", "S4-BO": "<b>제안 모델 + 순차 BO</b>"}
q2rows = "".join(f"<tr><td>{QN[k]}</td>" + "".join(f"<td class='n'>{q2m.loc[k, n]:.1f}%</td>" for n in [5, 10, 20]) + f"<td class='n'>{q2s.loc[k, 10]:.0f}%</td></tr>" for k in QN)
# per-motor optimum table
OPT = pd.read_csv(os.path.join(OUT, "tables_eda2", "optimum_real.csv")); MJ = {d["name"]: d for d in json.load(open(os.path.join(OUT, "..", "data", "motors.json")))}
OPT["kpq"] = 10 ** OPT.z_kpq; G = OPT.groupby("motor").agg(Kp_q=("Kp_q", "median"), kpq=("kpq", "median")); G["Lq"] = [MJ[m]["lq"] * 1e3 for m in G.index]; G = G.sort_values("Lq")
NM = {"McMaster12kW": "McMaster 12kW", "Prius2004": "Prius 2004", "Estun400W": "Estun 400W"}
k_lo, k_hi = G.kpq.min(), G.kpq.max(); r_raw, r_k = G.Kp_q.max() / G.Kp_q.min(), G.kpq.max() / G.kpq.min()
krows = "".join(f"<tr><td>{NM.get(m, m)}</td><td class='n'>{r.Lq:.1f} mH</td><td class='n'>{r.Kp_q:.1f}</td><td class='n'>{r.kpq:.2f}</td></tr>" for m, r in G.iterrows())
krows += f"<tr><td><b>최대 / 최소</b></td><td class='n'>{G.Lq.max() / G.Lq.min():.1f}배</td><td class='n'><b>{r_raw:.1f}배</b></td><td class='n'><b>{r_k:.1f}배</b></td></tr>"
ex = G.loc["Estun400W"]; ex2 = G.loc["BLY171D"]

H = f"""<title>이종 PMSM 전류제어 전이</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+KR:wght@400;500;700&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>
/* Layout: one column; EDA findings each end in a "→" line that maps to one part of S3 */
:root {{ --bg:#f6f7f9; --surface:#fff; --ink:#18212b; --muted:#5a6573; --line:#dde2e8; --accent:#1f5aa6; --soft:#e8eff8; --figbg:#fff;
  --f-body:"IBM Plex Sans KR", system-ui, -apple-system, "Apple SD Gothic Neo", sans-serif; --f-mono:"IBM Plex Mono", ui-monospace, Menlo, monospace; }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{ --bg:#11161c; --surface:#171e26; --ink:#e4e9ef; --muted:#9aa6b4; --line:#2a3440; --accent:#86b4ee; --soft:#1c2a3b; --figbg:#f4f6f8; color-scheme:dark; }} }}
:root[data-theme="dark"] {{ --bg:#11161c; --surface:#171e26; --ink:#e4e9ef; --muted:#9aa6b4; --line:#2a3440; --accent:#86b4ee; --soft:#1c2a3b; --figbg:#f4f6f8; color-scheme:dark; }}
body {{ background:var(--bg); color:var(--ink); font-family:var(--f-body); font-size:15.5px; line-height:1.75; }}
.wrap {{ max-width:820px; margin:0 auto; padding-block:40px 72px; padding-left:max(16px, env(safe-area-inset-left, 0px)); padding-right:max(16px, env(safe-area-inset-right, 0px)); }}
.eyebrow {{ font-family:var(--f-mono); font-size:12px; letter-spacing:.08em; color:var(--muted); text-transform:uppercase; }}
h1 {{ font-size:25px; line-height:1.4; margin:.3em 0 .5em; text-wrap:balance; }}
h2 {{ font-size:19px; margin:48px 0 8px; }} h2 span {{ font-family:var(--f-mono); font-size:13px; color:var(--accent); margin-right:8px; }}
h3 {{ font-size:16px; margin:30px 0 4px; }}
p, li {{ max-width:68ch; }} ul {{ padding-left:20px; }}
.key {{ background:var(--surface); border:1px solid var(--accent); border-radius:10px; padding:14px 18px; }}
.key li {{ margin:3px 0; }}
.to {{ border-left:3px solid var(--accent); background:var(--soft); padding:6px 12px; border-radius:0 6px 6px 0; margin:8px 0 0; }}
.eq {{ font-family:var(--f-mono); font-size:13.5px; background:var(--soft); border-radius:6px; padding:10px 14px; overflow-x:auto; white-space:pre; }}
figure {{ margin:12px 0; }} figure img {{ display:block; width:100%; max-width:100%; background:var(--figbg); border:1px solid var(--line); border-radius:6px; padding:6px; box-sizing:border-box; }}
figcaption {{ font-size:13px; color:var(--muted); margin-top:5px; }}
.tw {{ overflow-x:auto; border:1px solid var(--line); border-radius:6px; background:var(--surface); margin:12px 0; }}
table {{ border-collapse:collapse; width:100%; font-size:13.5px; font-variant-numeric:tabular-nums; }}
th, td {{ padding:6px 10px; border-bottom:1px solid var(--line); text-align:left; white-space:nowrap; }} th {{ background:var(--soft); font-weight:500; }}
td.n {{ text-align:right; font-family:var(--f-mono); }} tbody tr:last-child td {{ border-bottom:0; }}
td.w {{ white-space:normal; }}
.lead {{ font-size:18px; line-height:1.6; margin:.2em 0 18px; }}
.flow {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(170px, 1fr)); gap:8px; }}
.st {{ background:var(--surface); border:1px solid var(--line); border-top:3px solid var(--accent); border-radius:8px; padding:10px 12px; }}
.st span {{ font-family:var(--f-mono); color:var(--accent); margin-right:6px; }} .st b {{ font-size:14.5px; }}
.st em {{ display:block; font-style:normal; font-size:13px; color:var(--muted); margin-top:4px; line-height:1.5; }}
.note {{ font-size:12.5px; color:var(--muted); margin-top:8px; }}
.take {{ font-size:16px; font-weight:500; border-left:3px solid var(--accent); padding:2px 0 2px 12px; }}
details {{ margin:8px 0; }} summary {{ cursor:pointer; color:var(--accent); font-size:14px; }}
</style>
<div class="wrap">
<div class="eyebrow">MDS Capstone · 2026-11-30</div>
<h1>물리 기반 전이 Gaussian Process와 Few-shot Adaptation을 활용한 이종 PMSM의 제어변수 최적화</h1>
<p class="lead">새 모터의 최적 PI Gain을 <b>실험 50회 대신 5회</b>로 찾는다. 물리 방정식으로 목적함수의 큰 틀을 계산하고, 물리가 못 맞힌 부분(잔차)만 GP로 배운다.</p>
<div class="flow">
<div class="st"><span>①</span><b>물리 모델 Φ</b><em>Gain 4개 + 무차원 수 6개<br>실험 0회, 손실 {MOT['copy_regret_median']:.0f}% → {EX['phi_median']:.0f}%</em></div>
<div class="st"><span>②</span><b>잔차 GP g(κ, s)</b><em>기존 모터로 학습<br>실험 0회, {EX['phi_median']:.0f}% → {al.loc[P, 0]:.0f}%</em></div>
<div class="st"><span>③</span><b>신규 모터 보정 δ(κ)</b><em>n회 실험으로 학습<br>순차 BO 10회, → {q2m.loc['S4-BO', 10]:.0f}%</em></div>
</div>
<p class="note">손실 = 고른 Gain의 전류 추종 오차가 그 모터의 최고 Gain보다 몇 % 나쁜지 (중앙값). 실험 = 실제 모터(모델과 다른 모터) 1회 시험.</p>

<h2><span>1</span>문제: 모터가 바뀌면 최적 Gain이 바뀐다</h2>
{img("P1", "(a) 모터별 목적함수 지형과 최적점(별) (b) 최적 Gain은 L·R을 따라 움직임 (c) 다른 모터의 최적 Gain을 복사하면 손실 [%]")}
<p class="take">다른 모터의 Gain을 그대로 쓰면 손실 {MOT['copy_regret_median']:.0f}%. 모터마다 처음부터 튜닝해야 한다.</p>

<h2><span>2</span>물리 방정식 기반 모델 Φ</h2>
<h3>2.1 목적함수: 최적 Gain이란</h3>
<p>전류 지령을 계단처럼 바꿨을 때 실제 전류가 지령을 얼마나 못 따라가는지를 잰다: <b>오차 F</b> = 지령과 실제 전류 차이의 시간 평균 (Imax 대비 %, d·q축 중 나쁜 쪽). F가 가장 작은 Gain 조합이 최적 Gain이다.</p>
{img("T0", "(a) BLY171D, 비례 Gain만 바꾼 q축 계단 응답 (b) 6종 모두 비례 Gain을 훑었을 때 오차 F. 가로축 = 보정률")}
<p class="take">비례 Gain이 작으면 느리게 따라가고(F {stp['too small']['F_pct']:.1f}%), 크면 지연 때문에 출렁인다(F {stp['too large']['F_pct']:.1f}%). 그 사이 F가 가장 작은 지점({stp['optimum']['F_pct']:.1f}%)이 최적.</p>

<h3>2.2 입력 변수: Gain 4개 + 무차원 수 6개</h3>
<p>전류를 Imax, 시간을 제어주기 Ts, 전압을 Lq·Imax/Ts로 나누면 d·q 전류 방정식에 남는 변수는 아래 10개뿐이다.</p>
<div class="tw"><table><thead><tr><th>구분</th><th>변수</th><th>정의</th><th>물리적 의미</th></tr></thead><tbody>
<tr><td rowspan="2">제어변수 (4)</td><td>비례 보정률 κp (d, q)</td><td>Kp · Ts ÷ L</td><td class="w">한 샘플에 고치는 오차 비율</td></tr>
<tr><td>적분 보정률 κi (d, q)</td><td>Ki · Ts² ÷ L</td><td class="w">누적 오차를 고치는 비율</td></tr>
<tr><td rowspan="6">모터·운전조건 (6)</td><td>s₁, s₂</td><td>Ts ÷ τd, Ts ÷ τq</td><td class="w">전기 시정수 대비 제어주기</td></tr>
<tr><td>s₃</td><td>Lq ÷ Ld</td><td class="w">돌극성</td></tr>
<tr><td>s₄</td><td>ωe · Ts</td><td class="w">한 샘플 동안 회전각 (속도)</td></tr>
<tr><td>s₅</td><td>ωe·ψ ÷ (Udc/2)</td><td class="w">역기전력 비중</td></tr>
<tr><td>s₆</td><td>(Udc/2)·Ts ÷ (Lq·Imax)</td><td class="w">전압 여유</td></tr>
</tbody></table></div>
<div class="eq">ĩd[k+1] = (1−s₁)·ĩd[k] + s₃·(ũd + s₄·ĩq)
ĩq[k+1] = (1−s₂)·ĩq[k] + ũq − (s₄/s₃)·ĩd − s₅·s₆      |ũ| ≤ s₆,   ũ = κp·e + κi·Σe
→  F = Φ(κ ; s)     (κ, s가 같으면 크기가 다른 모터도 F가 같다. 쌍둥이 모터 차이 {twin:.0e})</div>
<p>명판값(R, L, ψ, Imax, Udc)과 운전속도만 있으면 실험 없이 계산할 수 있다.</p>

<h3>2.3 왜 이 변수인가: 보정률로 보면 모터 간 최적점이 모인다</h3>
<div class="tw"><table><thead><tr><th>모터</th><th>q축 인덕턴스 Lq</th><th>최적 비례 Gain [V/A]</th><th>최적 비례 보정률</th></tr></thead><tbody>{krows}</tbody></table></div>
<p>실제 모터, 운전조건 9가지의 중앙값. 예: Estun {ex.Kp_q:.1f} × 0.0001 ÷ {ex.Lq/1e3:.4f} ≈ {ex.kpq:.2f}.</p>
<p class="take">비례 Gain으로는 {r_raw:.0f}배 다르지만 보정률로는 {k_lo:.2f}–{k_hi:.2f}로 거의 같다(한 샘플에 오차 {100*k_lo:.0f}–{100*k_hi:.0f}% 보정). 남는 {r_k:.1f}배 차이를 s₁…s₆가 설명한다.</p>
<details><summary>모델 검증 그림</summary>
{img("MF2", "이상적 시뮬레이션에서 모델 Φ 대 GEM. 점선 위 = 일치. 고속일수록 어긋남")}
{img("T1", "실제 모터 162경우 전체의 최적 Gain. 원래 단위는 퍼지고 보정률(κ)은 모인다")}
{img("T2", "한 조건에서 Gain 축을 따라 본 목적함수. κ 축에서는 모터별 최저점이 모인다(노란 띠)")}
</details>

<h2><span>3</span>잔차 GP 모델 정의</h2>
<h3>3.1 잔차: 물리 모델이 실제와 다른 만큼</h3>
<p>실제 모터에는 Φ에 없는 자기포화, 데드타임, 명판 오차(±20%), 센서 잡음이 있다. <b>잔차 r = log₁₀ F<sub>실제</sub> − log₁₀ Φ</b> (r = 0.12 → 실제 오차가 모델의 1.3배).</p>
{img("T4", "잔차 r. (a) 운전조건별 (b) 적분 보정률 축 따라 (c) 모터 계열별")}
<p class="take">Φ는 어디서나 실제 오차를 평균 {10**t4['r_mean']:.1f}배 작게 보고, 잔차는 Gain·조건·모터에 따라 체계적으로 변한다(잔차 분산의 {100*t4['share_of_var']['gain point']:.0f}%를 Gain 위치가 설명). 무작위 잡음이 아니므로 학습할 수 있다.</p>
<h3>3.1.1 왜 잔차 GP에 Gain이 입력으로 들어가야 하나</h3>
<p><b>핵심 논리.</b> 잔차 보정이 Gain을 보지 않으면(모터·조건마다 상수) Φ 곡선을 위아래로 옮길 뿐이라 <b>최소점 위치가 Φ와 똑같다</b>. 최적 Gain을 바꾸려면 잔차가 Gain에 따라 달라야 한다.</p>
{img("T4c", "(a) 예시: Gain을 안 보는 보정(주황, 이 경우의 정확한 평균 잔차를 써도)은 Φ와 같은 곳을 고른다. g(κ, s)는 곡선 모양을 바꿔 실제 최적 근처를 고른다 (b) 162경우 실험 0회: 잔차 보정 방식별 손실 (c) 잔차 분산이 어디서 생기나")}
<p class="take">(a) Φ는 적분 Gain을 바꿔도 오차가 거의 그대로라고 본다(포화·데드타임·명판 오차 같은 "꾸준한 외란"이 모델에 없어서 적분 동작이 필요 없다고 봄). 실제 모터는 적분 Gain이 작으면 오차가 크다. 상수 보정은 이를 못 고쳐 손실 {GWY['sweep_loss']['const']:.0f}%, g(κ, s)는 {GWY['sweep_loss']['phig']:.0f}%. (b) 전체 162경우에서 상수 보정 {GWY['decision_N0']['G0']:.1f}% → Gain을 넣으면 {GWY['decision_N0']['GK']:.1f}–{GWY['decision_N0']['GKS']:.1f}%. (c) 잔차 분산 중 상수로 고칠 수 있는 부분(모터·조건)은 {100*GWY['v_case']:.0f}%뿐이고, {100*(GWY['v_gain']+GWY['v_int']):.0f}%가 Gain에 따라 변한다. 그중 {100*GWY['v_int']:.0f}%는 Gain과 모터·조건에 함께 의존하므로 입력에 κ와 s가 둘 다 필요하다.</p>
<p>(a)는 효과가 큰 예시다. 1차원 스윕 {SW['n']}개(3계열 × 3대 × 9조건 × Gain 3축)에서 g(κ, s)가 Φ보다 나은 경우 {SW['better']}, 나쁜 경우 {SW['worse']}, 같은 경우 {SW['n']-SW['better']-SW['worse']}. 평균 손실 {SW['mean_phi']:.0f}% → {SW['mean_g']:.0f}%, 손실 10% 초과 비율 {SW['over_phi']:.0f}% → {SW['over_g']:.0f}%.</p>
<details><summary>Gain 위치 효과가 우연이 아님을 확인 (순열 검정, 재현성)</summary>
{img("T4b", "모든 경우가 같은 Gain 200점을 시험했으므로 Gain 점끼리 묶어 확인. (a) Gain 위치가 설명하는 잔차 분산 비율 대 무작위로 섞었을 때 (b) 경우를 반씩 나눠 구한 Gain 점별 평균 잔차 (c) Gain 점별 평균 잔차 (빨강 = 모델이 오차를 작게 봄)")}
<p class="take">Gain 위치가 잔차 분산의 {100*RG['eta2']:.0f}%를 설명한다(무작위로 섞으면 최대 {100*RG['null_max']:.1f}%). 경우를 반씩 나눠도 Gain 점별 평균 잔차가 거의 같고(상관 {RG['split_half_corr']:.2f}), 적분 보정률이 작을수록 모델이 오차를 더 작게 본다(최대 {10**RG['gm_max']:.1f}배). → 잔차 GP의 입력에 Gain(κ)이 필요하다.</p>
</details>

<h3>3.2 잔차는 s가 비슷한 모터끼리 닮았다</h3>
{img("T5", "좌: 두 경우의 잔차 패턴 상관 대 s 거리 (13,041쌍). 회색 = 다른 계열 모터 / 우: 다른 계열 모터에서 잔차를 빌려 왔을 때 오차")}
<p class="take">s가 가까우면 잔차 패턴 상관 {t5['corr_near']:.2f}, 멀면 {t5['corr_far']:.2f}. 다른 계열 모터(회색)도 s가 가까우면 닮는다. 그래서 잔차 GP의 입력에 모터 ID가 아니라 s를 넣으면 처음 보는 모터에도 쓸 수 있다.</p>
<p><b>모터별로 보면.</b> 각 모터를 신규 모터로 놓고, 그 모터의 경우와 다른 계열 모터 경우 사이의 잔차 상관을 s 거리별로 봤다.</p>
{img("T5m", "모터 6종 각각을 신규 모터로 놓았을 때: 다른 계열 모터 경우와의 잔차 패턴 상관 대 s 거리. 색 = 상대 모터, 검은 선 = 구간 중앙값")}
{img("T5b", "모터별 잔차 예측 오차: 잔차 = 0 (물리만) / 다른 모터 잔차 평균 / s를 쓴 공유 GP. 괄호 = s가 가장 가까운 다른 모터와 거리")}
<p class="take">6종 모두 s가 멀어질수록 잔차 상관이 떨어진다(순위 상관 {T5M.rank_corr.min():.2f} ~ {T5M.rank_corr.max():.2f}). s를 쓴 GP가 단순 평균보다 나은 모터는 6종 중 {_gb}종이고, 가까운 모터가 있을수록 이득이 크다(Prius 2004: GEM-IPM과 거리 {T5M.set_index('motor').loc['Prius2004','nearest_dist']:.1f}, {T5M.set_index('motor').loc['Prius2004','gain_g_vs_mean_pct']:.0f}% 개선). Estun 400W는 거리가 멀어도 상관이 잘 안 떨어져(가장 먼 10%도 {T5M.set_index('motor').loc['Estun400W','corr_far10']:.2f}) 평균과 차이가 없다({T5M.set_index('motor').loc['Estun400W','gain_g_vs_mean_pct']:+.0f}%).</p>
<details><summary>왜 s를 따라 닮나</summary>
<p>Φ에 없는 요인을 같은 무차원 방정식에 넣으면 크기가 s × (모터별 불일치량 ε)로 나온다: 데드타임 2·dtr·s₆, 명판 자속 오차 eψ·s₅·s₆, 인덕턴스 오차는 보정률을 (1+eL)배 이동, 포화는 전류에 따라 s₁·s₂를 바꿈. 따라서 r = R(κ; s, ε). ε에 대한 평균은 s만의 함수라서 다른 모터에서 빌려 올 수 있고, 그 모터의 ε에서 오는 편차는 그 모터에서 실험으로 보정해야 한다.</p>
</details>

<h3>3.3 모델 정의</h3>
<div class="eq">log₁₀ F̂(κ ; s) = log₁₀ Φ(κ ; s)  +  g(κ, s)  +  δ(κ)

g(κ, s) ~ GP(0, k_g)     k_g = σ²·Matern₅/₂(κ, s ; 길이척도 10개) + 잡음
δ(κ)    ~ GP(c, k_δ)     k_δ = σ²·Matern₅/₂(κ ; 길이척도 1개)   + 잡음 0.001
d축, q축 오차를 각각 예측하고 F̂ = max(F̂d, F̂q)</div>
<div class="tw"><table><thead><tr><th>구성</th><th>입력</th><th>학습 데이터</th><th>담당</th></tr></thead><tbody>
<tr><td>Φ 물리 모델</td><td>κ (4), s (6)</td><td>없음 (명판값)</td><td class="w">모터 크기·속도에 따른 큰 변화</td></tr>
<tr><td>g 공유 잔차 GP</td><td>κ (4), s (6)</td><td>기존 모터</td><td class="w">물리 모델이 놓친 부분 중 모터 간 공통인 것</td></tr>
<tr><td>δ 신규 모터 GP</td><td>κ (4)</td><td>신규 모터 n회</td><td class="w">그 모터만의 오차</td></tr>
</tbody></table></div>
<h3>3.4 "s가 비슷하면 잔차가 닮는다"가 GP에 들어가는 방식</h3>
<p><b>커널 = 두 점의 잔차가 얼마나 닮았을지에 대한 가정.</b> g의 커널은 Gain 차이와 s 차이를 합친 거리 d가 작을수록 크다.</p>
<div class="eq">k_g((κ,s), (κ',s')) = σ²·Matern(d),   d² = Σⱼ (κⱼ−κ'ⱼ)²/ℓⱼ²  +  Σₘ (sₘ−s'ₘ)²/ℓₘ²
ℓ (길이척도) = "이만큼 떨어지면 더 이상 닮지 않는다"는 거리. 데이터로 학습 (주변우도 최대화)</div>
<p>3.2의 "s 거리에 따른 잔차 상관" 그림(가까우면 {t5['corr_near']:.2f}, 멀면 {t5['corr_far']:.2f})은 이 커널을 데이터로 직접 잰 것과 같다. 그 그림이 이 커널 구조의 근거다.</p>
<p><b>학습과 예측 (축마다 따로, d·q).</b> 기존 모터 N = {GW['n_train']:,}점의 입력 xᵢ = (κᵢ, sᵢ)와 잔차 rᵢ = log F − log Φ.</p>
<div class="eq">① 하이퍼파라미터 θ = (σ_f, ℓ₁…ℓ₁₀, σ_n): 주변우도 최대화
   log p(r | θ) = −½ (r − r̄)ᵀ (K + σ_n² I)⁻¹ (r − r̄) − ½ log|K + σ_n² I| − (N/2) log 2π
   K_ij = k_g(xᵢ, xⱼ)   (N × N),   r̄ = 잔차 평균

② 새 모터 (s*), Gain κ*에서의 사후분포   x* = (κ*, s*),  k* = [k_g(x*, xᵢ)]ᵢ (N × 1)
   평균     μ_g(x*) = r̄ + k*ᵀ (K + σ_n² I)⁻¹ (r − r̄)  =  r̄ + Σᵢ wᵢ (rᵢ − r̄)
   불확실성 σ_g²(x*) = k_g(x*, x*) − k*ᵀ (K + σ_n² I)⁻¹ k*

③ 신규 모터 실험 n회: 남은 오차 eⱼ = log Fⱼ − log Φⱼ − μ_g(κⱼ, s*) 로 δ의 GP를 같은 방식(입력 κ만)으로 학습 → μ_δ, σ_δ

④ 예측과 결정
   log F̂(κ) = log Φ(κ; s*) + μ_g(κ, s*) + μ_δ(κ),    F̂ = max(F̂_d, F̂_q)
   다음 실험  κ_(n+1) = argmin [ log F̂(κ) − 2 σ_δ(κ) ]       최종 Gain  κ̂ = argmin log F̂(κ)</div>
<p><b>평균 식의 두 항.</b> r̄는 모든 기존 모터 공통 보정(모델이 평균 {10**GW['rbar']:.2f}배 과소평가), Σ wᵢ(rᵢ − r̄)는 s·κ가 가까운 기존 모터에서 빌려 온 보정이다. 가까운 점이 없으면 k* ≈ 0 → 평균은 r̄로 돌아가고 σ_g는 사전 분산 σ_f²까지 커진다.</p>
{img("T8", f"신규 모터 {GW['family']}(학습에서 제외)의 실제 계산. (a) 기존 모터 경우별 가중치 wᵢ 합 대 s 거리 (b) 계열별 가중치 비율 (c) 실험 0회에서의 예측 평균 ± 2σ 대 실제 모터")}
<p class="take">{GW['family']}에 대해 GP는 s가 가장 가까운 {gwf[0][0]}(거리 {GW['fam_s_dist'][gwf[0][0]]:.1f})에 가중치 {100*gwf[0][1]:.0f}%, 다음 {gwf[1][0]}({GW['fam_s_dist'][gwf[1][0]]:.1f})에 {100*gwf[1][1]:.0f}%를 주고, s가 먼 모터(거리 4 이상)는 합쳐 {100*sum(v for k, v in gwf[2:]):.0f}%만 쓴다. 최적 Gain 위치에서 공통 보정 {GW['rbar']:+.3f}에 빌려 온 보정 {GW['borrowed']:+.3f}가 더해져 {GW['mu_at_opt']:+.3f}. 실험 0회인데도 Gain 축을 따라 실제 모터와의 오차가 Φ만 {GW['rmse_phi']:.3f} → Φ + ĝ {GW['rmse_phig']:.3f}로 준다. 다만 ±2σ 띠는 넓다(평균 σ {GW['sd_mean']:.2f}): 실제 오차보다 불확실성을 보수적으로 잡는다.</p>
<p>s를 빼면(g(κ)) k*가 s 거리를 보지 않아 모든 모터가 같은 무게로 섞인다. 신규 모터 예측 오차(실험 0회, 전체 평균): 상수 {ar.loc['G0', 0]:.3f}, g(κ) {ar.loc['GK', 0]:.3f}, <b>g(κ, s) {ar.loc[P, 0]:.3f}</b>.</p>
<p><b>학습된 길이척도: 어느 s가 중요한가.</b> 입력은 표준화했으므로 ℓ ≈ 1이면 "1 표준편차만 달라도 잔차가 달라짐(중요)", 수백 이상이면 "무시".</p>
<div class="tw"><table><thead><tr><th>무차원 수</th><th>길이척도 ℓ 중앙값</th><th>25–75% (계열 6 × d·q축 = 12개 GP)</th><th>해석</th></tr></thead><tbody>{lsrows}</tbody></table></div>
<p class="take">GP가 데이터만 보고 고른 중요 변수 s₅, s₆은 무차원 방정식에서 유도한 잔차 원인과 같다(데드타임 오차 ∝ s₆, 자속 오차 ∝ s₅·s₆). 물리로 예상한 것과 데이터로 학습한 것이 일치한다.</p>
<p><b>활용.</b> ① s 거리에 따라 잔차 상관이 줄어든다는 결과가 g의 입력에 s를 넣는 근거. ② 새 모터의 s가 정해지면 어느 기존 모터를 얼마나 참고할지 커널이 자동으로 정함. ③ 새 모터의 s가 기존 모터 모두와 멀면 ĝ는 평균 쪽으로 물러나고 예측 불확실성이 커져, 순차 BO가 그 모터에서 더 많이 탐색한다.</p>

<h2><span>4</span>GP 학습</h2>
<ol>
<li><b>기존 모터 데이터</b>: 신규 모터를 뺀 5종 × 불일치 3세트 × 운전조건 9가지 × Gain 10점 = {NIT:,}회 실험.</li>
<li><b>g 학습</b>: 각 점의 잔차 r = log F − log Φ에 GP를 맞춤. 커널 하이퍼파라미터(길이척도 10개, 분산, 잡음)는 주변우도 최대화.</li>
<li><b>신규 모터, 실험 0회</b>: 명판값으로 s 계산 → Φ + g의 최소점을 첫 Gain으로 추천.</li>
<li><b>신규 모터, 실험 n회</b>: 실험한 점의 남은 오차(log F − log Φ − g)로 δ 학습.</li>
<li><b>다음 실험점</b>: 순차 BO. "예측 − 2×불확실성"이 가장 낮은 Gain을 실험하고 4로 돌아감.</li>
<li><b>최종 Gain</b>: Φ + g + δ 예측의 최소점 (후보 2,000개 중).</li>
</ol>
<p>평가: 모터 계열 하나씩 빼고 학습해 그 계열 3대 × 조건 9가지에서 평가, 반복 5회.</p>

<h2><span>5</span>결과</h2>
<h3>5.1 구성요소별 기여</h3>
{img("T3", "구성요소를 하나씩 더할 때 신규 모터 예측 오차(좌)와 순위 일치도(우)")}
<p class="take">Φ → +g → +δ(10회)로 신규 모터 예측 오차가 {t3['rmse'][ph]:.3f} → {t3['rmse'][pg]:.3f} → {t3['rmse'][pgd]:.3f}로 준다.</p>

<h3>5.2 비교 실험: 물리 모델과 s가 각각 얼마나 기여하나</h3>
{img("R1", "(a) 물리 모델 유무 (b) 잔차를 빌려 오는 방식. 실험점은 모두 같은 무작위 점")}
<div class="tw"><table><thead><tr><th>방법</th><th>0회</th><th>5회</th><th>10회</th><th>20회</th><th>50회</th><th>예측 오차 (0회)</th></tr></thead><tbody>{abrows}
<tr><td>물리 모델만</td><td class='n'>{EX['phi_median']:.0f}%</td><td></td><td></td><td></td><td></td><td></td></tr></tbody></table></div>
<p class="take">물리 모델이 있으면 GP만 쓸 때 50회 걸리는 손실 10%에 5회 만에 도달한다. 잔차 GP에 s를 넣으면 예측이 모든 실험 횟수에서 가장 정확하고(g(κ)보다 정확한 경우 {kwr.min():.0f}–{kwr.max():.0f}%), 손실은 5–10회에서 {al.loc[P, 5]:.0f}% vs {al.loc['GK', 5]:.0f}%로 앞선다(0회는 차이 없음). 50회처럼 데이터가 많으면 Multi-task GP({al.loc['S2', 50]:.0f}%)가 앞선다.</p>

<h3>5.3 어디를 실험할까: 모델이 가리킨 곳부터</h3>
{img("Q2", "실험점 고르는 방법별 손실. 순차 BO = 모델 최적점에서 시작해 '좋을 것 같거나 아직 모르는' Gain을 차례로 실험")}
<div class="tw"><table><thead><tr><th>실험점 선정</th><th>5회</th><th>10회</th><th>20회</th><th>손실≤5% 비율 (10회)</th></tr></thead><tbody>{q2rows}</tbody></table></div>
<p class="take">무작위로 실험하면 손실이 약 {q2m.loc['S4-RND', 10]:.0f}%에서 멈추고, 모델 최적점에서 시작하는 순차 BO는 10회 {q2m.loc['S4-BO', 10]:.0f}%. 모델 최적점이 실제 최적점과 가깝기 때문(거리 {t7['dist_phig']:.1f} vs 무작위 {t7['dist_rand']:.1f} decade).</p>
<details><summary>최적점 거리, 신규 모터 오차 δ의 성질</summary>
{img("T7", "(a) 모델 최적점 − 실제 최적점 (b) 실제 최적점까지 거리")}
{img("T6", "(a) g 적용 전후 잔차 분포 (b) 실제 모터별 δ 크기 대 명판 자속 오차 (c) 가까운 Gain끼리 δ가 비슷")}
</details>

<h2><span>6</span>결론: 실험 횟수를 얼마나 줄이나</h2>
<p><b>연구 질문.</b> 목적함수 전이를 통해 신규 모터의 최적 제어변수 탐색에 필요한 실험 횟수를 얼마나 줄일 수 있는가?</p>
<p><b>테스트 방법.</b> 신규 모터 역할의 모터 계열 하나(실제 모터 3대)를 학습에서 완전히 빼고, 그 3대 × 운전조건 9가지 = 27경우에서 실험 횟수 n을 0, 5, 10, 20, 50으로 바꿔 가며 반복했다. 매 n마다 각 방법이 고른 Gain을 그 실제 모터 시뮬레이터에 다시 돌려 손실을 잰다. 이를 6개 계열 모두에 대해, 반복 5회(실험점 무작위 시드만 다름) 수행해 경우 162 × 5 = 810개의 중앙값을 그린다. 두 방법은 같은 실험점(무작위) 또는 같은 규칙(순차 BO)으로 고른다.</p>
{img("C1", "실험 횟수에 따른 손실. 빨간 점선(손실 10%)에 처음 닿는 실험 횟수가 '필요한 실험 수'. (a) 실험점 무작위 (b) 순차 BO")}
<div class="tw"><table><thead><tr><th>비교 (실험점 고르는 방식은 같게)</th><th>전이 없음 (GP만)</th><th>전이 (물리 + 잔차 GP)</th><th>절감</th></tr></thead><tbody>
<tr><td>손실 10% 이내 도달, 무작위 실험점</td><td class='n'>{EX['N_at']['S0@10']}회</td><td class='n'><b>{EX['N_at']['S4@10']}회</b></td><td class='n'><b>{100*(1-EX['N_at']['S4@10']/EX['N_at']['S0@10']):.0f}%</b></td></tr>
<tr><td>손실 10% 이내 도달, 순차 BO</td><td class='n'>{QS['N_at']['S0-BO@10']}회</td><td class='n'><b>{QS['N_at']['S4-BO@10']}회</b></td><td class='n'><b>{100*(1-QS['N_at']['S4-BO@10']/QS['N_at']['S0-BO@10']):.0f}%</b></td></tr>
<tr><td>실험 10회일 때 손실, 순차 BO</td><td class='n'>{q2m.loc['S0-BO', 10]:.0f}%</td><td class='n'><b>{q2m.loc['S4-BO', 10]:.0f}%</b></td><td></td></tr>
<tr><td>실험 0회일 때 손실</td><td class='n'>— (불가)</td><td class='n'>{al.loc[P, 0]:.0f}%</td><td></td></tr>
</tbody></table></div>
<p class="take">같은 성능(손실 10% 이내)에 필요한 신규 모터 실험이 무작위 탐색 기준 {EX['N_at']['S0@10']}회 → {EX['N_at']['S4@10']}회({100*(1-EX['N_at']['S4@10']/EX['N_at']['S0@10']):.0f}% 절감), 순차 BO 기준 {QS['N_at']['S0-BO@10']}회 → {QS['N_at']['S4-BO@10']}회({100*(1-QS['N_at']['S4-BO@10']/QS['N_at']['S0-BO@10']):.0f}% 절감). 실험 없이도 명판값만으로 손실 {al.loc[P, 0]:.0f}%의 Gain을 바로 제시한다.</p>
<ul>
<li><b>효과가 큰 구간</b>: 실험 10회 이하. 20회가 되면 전이 없는 BO도 따라온다({q2m.loc['S0-BO', 20]:.1f}% vs {q2m.loc['S4-BO', 20]:.1f}%).</li>
<li><b>측정 범위</b>: 실험 횟수를 0/5/10/20/50회로만 측정했으므로 "{EX['N_at']['S4@10']}회"는 "5회 이하", 전이 없는 BO의 "{QS['N_at']['S0-BO@10']}회"는 "10–20회 사이"를 뜻한다.</li>
<li><b>못 한 것</b>: 손실 5% 목표는 20회까지 어느 방법도 도달하지 못함.</li>
<li><b>전제</b>: 시뮬레이션의 "실제 모터"(명판 ±20%, 포화, 데드타임, 잡음) 기준. 실제 하드웨어 검증은 아님.</li>
</ul>

<h2><span>7</span>가설 정리</h2>
<div class="tw"><table><thead><tr><th>가설</th><th>근거</th><th>판정</th></tr></thead><tbody>
<tr><td class="w">H1. 보정률 좌표에서 모터 간 최적점이 모인다</td><td class="w">최적 비례 Gain 차이 {r_raw:.0f}배 → {r_k:.1f}배 (2.3)</td><td>확인</td></tr>
<tr><td class="w">H2. 물리 모델의 잔차는 (κ, s)의 함수다</td><td class="w">s가 가까우면 잔차 상관 {t5['corr_near']:.2f}, 멀면 {t5['corr_far']:.2f} (3.2)</td><td>확인</td></tr>
<tr><td class="w">H3. 물리 + 잔차 GP가 물리 없는 전이 GP보다 낫다</td><td class="w">실험 0회 손실 {al.loc[P, 0]:.0f}% vs {al.loc['S1', 0]:.0f}%, 예측 오차 {ar.loc[P, 0]:.3f} vs {ar.loc['S1', 0]:.3f} (5.2)</td><td>확인</td></tr>
<tr><td class="w">H4. 잔차 GP에 s를 넣으면 고르게 섞는 것보다 낫다</td><td class="w">예측 오차 모든 n에서 우위, 손실은 5–10회 우위, 0회 차이 없음 (5.2)</td><td>부분 확인</td></tr>
<tr><td class="w">H5. 모델 최적점에서 탐색을 시작하면 실험이 준다</td><td class="w">10회 손실 {q2m.loc['S4-BO', 10]:.0f}% vs GP만 + BO {q2m.loc['S0-BO', 10]:.0f}% (5.3)</td><td>확인</td></tr>
</tbody></table></div>
<h3>한계와 다음</h3>
<ul>
<li>20회까지도 목표(손실 5%)에는 못 미침: 순차 BO 20회 {q2m.loc['S4-BO', 20]:.1f}%.</li>
<li>신규 모터 오차 δ의 원인은 아직 단서 수준(명판 자속 오차와 상관 {t6['spearman_abs_ePsi']:.2f}, 18대). 불일치 요인을 하나씩 켜는 원인 확인 실험 후, 원인이 하나로 모이면 그 물리 파라미터를 데이터로 추정하는 구조로 확장.</li>
</ul>
</div>
"""
open(os.path.join(REP, "index.html"), "w").write(H)
print("ok", len(H))
