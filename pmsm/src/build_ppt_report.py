"""Korean written report (paper style) following the capstone deck v2 order; uses the deck figures (report_ppt/ppt/)
plus outputs/ figures, with numbered figures/tables/equations. Numbers from outputs/. Usage: python -I src/build_ppt_report.py <outputs_dir> <report_dir>"""
import sys, os, json, re, shutil
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp_structures import Ts

OUT, REP = sys.argv[1], sys.argv[2]
fd = os.path.join(REP, "figs"); shutil.rmtree(fd, ignore_errors=True); os.makedirs(fd)
EXTRA = {"T4c": "figs_eda2/T4c_gain_input_why.png", "T3": "figs_eda2/T3_ladder.png", "Q2": "figs_exp/Q2_selection.png",
         "T1": "figs_eda2/T1_optimum_spread.png", "T4b": "figs_eda2/T4b_residual_gain.png", "T6": "figs_eda2/T6_delta.png"}
for v in EXTRA.values(): shutil.copy(os.path.join(OUT, v), fd)
PPT = {os.path.splitext(f)[0]: f for f in os.listdir(os.path.join(REP, "ppt"))}
J = lambda n: json.load(open(os.path.join(OUT, n)))
MOT, EX, E2, OP, QS, GWY = J("summary_motivation.json"), J("summary_exp.json"), J("summary_eda2.json"), J("summary_opt.json"), J("summary_q2.json"), J("summary_gainwhy.json")
RG, GW, LG, CO = J("summary_resgain.json"), J("summary_gpw.json"), J("summary_log.json"), J("summary_cost.json")
T5M = pd.DataFrame(J("summary_t5m.json")).set_index("motor")
stp = {d["case"]: d for d in OP["step"]}
t3, t4, t5, t6, t7 = E2["T3"], E2["T4"], E2["T5"], E2["T6"], E2["T7"]
MDS = json.load(open(os.path.join(OUT, "..", "data", "motors.json"))); MJ = {d["name"]: d for d in MDS}
_ls = np.array([[float(x) for x in re.search(r"length_scale=\[([^\]]+)\]", k).group(1).split(",")] for i in J("exp_kernel/meta.json")["info"] for k in i["GKS"]])
LSm, LSlo, LShi = np.median(_ls, 0), np.percentile(_ls, 25, 0), np.percentile(_ls, 75, 0)
AB = pd.read_csv(os.path.join(OUT, "tables_exp", "ablation.csv")); al = AB.pivot(index="key", columns="N", values="loss"); ar = AB.pivot(index="key", columns="N", values="rmse")
KW = pd.read_csv(os.path.join(OUT, "tables_exp", "kernel_wilcoxon.csv")); kwr = KW[(KW.metric == "rmse_logF") & (KW.vs == "GK")].set_index("N").GKS_better_share
Q2 = pd.read_csv(os.path.join(OUT, "tables_exp", "q2_summary.csv")); q2m = Q2.pivot(index="strategy", columns="N", values="median_regret")
q2s = Q2.pivot(index="strategy", columns="N", values="share_le5"); q2b = Q2.pivot(index="strategy", columns="N", values="median_regret_best_measured")
OPT = pd.read_csv(os.path.join(OUT, "tables_eda2", "optimum_real.csv")); OPT["kpq"] = 10 ** OPT.z_kpq
G = OPT.groupby("motor").agg(Kp_q=("Kp_q", "median"), kpq=("kpq", "median")); G["Lq"] = [MJ[m]["lq"] * 1e3 for m in G.index]; G = G.sort_values("Lq")
r_raw, r_k = G.Kp_q.max() / G.Kp_q.min(), G.kpq.max() / G.kpq.min()
P = "PHYS_GKS"; NIT = 5 * 3 * 9 * 10; N_LHS = LG["n"]

cell = lambda v, f="{:.0f}%": "—" if pd.isna(v) else f.format(v)
num = lambda v: f"<td class='n'>{v}</td>"

# motors table
mrows = "".join(f"<tr><td>모터 {i+1}</td><td>{d['name']}</td>{num(d['p'])}{num(f'{d['rs']:.3f}')}{num(f'{d['ld']*1e3:.2f}')}{num(f'{d['lq']*1e3:.2f}')}{num(f'{d['psi']:.4f}')}{num(f'{d['i_max']:.1f}')}{num(d['u_dc'])}{num(f'{d['n_nom']:,}')}</tr>" for i, d in enumerate(MDS))
krows = "".join(f"<tr><td>{m}</td>{num(f'{r.Lq:.1f} mH')}{num(f'{r.Kp_q:.1f}')}{num(f'{r.kpq:.2f}')}</tr>" for m, r in G.iterrows())
krows += f"<tr><td><b>최대 ÷ 최소</b></td>{num(f'{G.Lq.max()/G.Lq.min():.1f}배')}{num(f'<b>{r_raw:.1f}배</b>')}{num(f'<b>{r_k:.1f}배</b>')}</tr>"
_snm = ["s₁ (Ts/τd)", "s₂ (Ts/τq)", "s₃ (Lq/Ld)", "s₄ (ωe·Ts, 속도)", "s₅ (역기전력 비중)", "s₆ (전압 여유)"]
_f = lambda v: f"{v:.1f}" if v < 10 else f"{v:.0f}"
_lab = lambda v: "<b>중요</b>" if v < 3 else ("약함" if v < 50 else "거의 무시")
lsrows = "".join(f"<tr><td>{_snm[j]}</td>{num(f'{LSm[4+j]:.1f}')}{num(f'{_f(LSlo[4+j])} – {_f(LShi[4+j])}')}<td>{_lab(LSm[4+j])}</td></tr>" for j in range(6))
logrows = "".join(f"<tr><td>{k+1}분위</td>{num(f'{LG['sd_lin_by_phi_quintile'][k]:.3f}')}{num(f'{LG['sd_log_by_phi_quintile'][k]:.3f}')}</tr>" for k in range(5))
gwf = sorted(GW["fam_weight_share"].items(), key=lambda kv: -kv[1])
gwrows = "".join(f"<tr><td>{f}</td>{num(f'{GW['fam_s_dist'][f]:.1f}')}{num(f'{100*w:.1f}%')}</tr>" for f, w in gwf)
t5rows = "".join(f"<tr><td>{m}</td><td>{r.nearest_other}</td>{num(f'{r.nearest_dist:.1f}')}{num(f'{r.rank_corr:.2f}')}{num(f'{r.rmse_zero:.3f}')}{num(f'{r.rmse_mean:.3f}')}{num(f'<b>{r.rmse_g:.3f}</b>')}{num(f'{r.gain_g_vs_mean_pct:+.0f}%')}</tr>" for m, r in T5M.iterrows())
AN = [("S0", "GP만 (물리 없음, 전이 없음)"), ("S1", "전이 GP (물리 없음)"), ("S2", "Multi-task GP (물리 없음)"),
      ("G0", "물리 + 잔차 상수 보정"), ("GK", "물리 + 잔차 GP g(κ)"), (P, "<b>물리 + 잔차 GP g(κ, s)</b>")]
abrows = "".join(f"<tr><td>{nm}</td>" + "".join(num(cell(al.loc[k, n]) if n in al.columns else "—") for n in [0, 5, 10, 20, 50]) + num(cell(ar.loc[k, 0], "{:.3f}")) + "</tr>" for k, nm in AN)
abrows += f"<tr><td>물리 모델만</td>{num(f'{EX['phi_median']:.0f}%')}<td></td><td></td><td></td><td></td><td></td></tr>"
QN = {"S0-BO": "GP만 + 순차 BO", "S4-RND": "물리 + 잔차 GP + 무작위", "S4-LOC": "물리 + 잔차 GP + 최적점 주변", "S4-BO": "<b>물리 + 잔차 GP + 순차 BO</b>"}
q2rows = "".join(f"<tr><td>{QN[k]}</td>" + "".join(num(f"{q2m.loc[k, n]:.1f}%") for n in [5, 10, 20]) + num(f"{q2s.loc[k, 10]:.0f}%") + "</tr>" for k in QN)
ladrows = "".join(f"<tr><td>{a}</td>{num(f'{t3['rmse'][k]:.3f}')}{num(f'{t3['rho'][k]:.3f}')}</tr>" for k, a in [("Φ only", "물리 모델 Φ만"), ("Φ + g", "Φ + 공유 잔차 GP g"), ("Φ + g + δ (10 runs)", "Φ + g + 신규 모터 보정 δ (실험 10회)")])
sav = lambda a, b: f"{100*(1-b/a):.0f}%"
ca, cb = CO["(a) runs chosen at random"], CO["(b) runs chosen by sequential BO"]
pr = T5M.loc["Prius2004"]; es = T5M.loc["Estun400W"]; gbetter = int((T5M.gain_g_vs_mean_pct > 0).sum())

# ---------- numbered figures / tables / equations ----------
FIGS = {  # key: (src, caption)
    "proc": (f"ppt/{PPT['s03_process']}", "전류제어 캘리브레이션 과정. 신규 모터가 들어오면 Gain 후보마다 시뮬레이션을 반복해 d·q축 PI Gain을 최적화하고 CAL을 확정한다. 다음 신규 모터에서 이 과정을 처음부터 반복한다."),
    "opt": (f"ppt/{PPT['s04_optimum']}", "최적 Gain의 정의. (a) BLY171D에서 비례 Gain만 바꾼 q축 계단 응답. 작으면 느리고 크면 출렁인다. (b) 6종 모두 비례 Gain을 훑었을 때의 오차 F. 가로축은 보정률 Kp·Ts/L이다."),
    "pi": (f"ppt/{PPT['s05_pi']}", "PI 전류제어기 구조. 고전적 설계식은 Kp = ωc·L, Ki = ωc·R이다(ωc: 전류제어 대역폭)."),
    "land": (f"ppt/{PPT['s06_landscape']}", "모터별 목적함수 지형(log₁₀ IAE_q). 빨간 별은 그 모터의 최적점, 흰 점은 다른 두 모터의 최적점이다."),
    "concept": (f"ppt/{PPT['s07_concept']}", "목적함수 전이의 개념. 기존 모터의 평가 데이터 (x, θ, J)로 대리 모델 Ĵ(x; θ)를 학습하고, 신규 모터의 물성 θ′를 넣어 적은 실험으로 x*를 찾는다."),
    "frame": (f"ppt/{PPT['s09_framework']}", "제안 방법의 전체 구조. 기존 모터 A–E의 시험 데이터와 명판값·운전조건으로 물리 모델과 전이 가능한 잔차 GP를 구성하고(Zero-shot 최적화), 신규 모터 D의 소수 실험으로 적응한다(Few-shot 적응)."),
    "struct": (f"ppt/{PPT['s10_structure']}", "물리 모델과 잔차 GP의 결합. log₁₀ F̂ = log₁₀ Φ + ĝ, 즉 F̂ = Φ · 10^ĝ."),
    "T4c": (f"figs/{os.path.basename(EXTRA['T4c'])}", "잔차 GP에 Gain을 입력으로 넣어야 하는 이유. (a) GEM-IPM #3(학습 제외), 0.9n·0.8U에서 q축 적분 보정률 스윕. 상수 보정은 Φ와 같은 위치를 고르고 g(κ, s)는 실제 최적 근처를 고른다. (b) 162 경우, 실험 0회에서 보정 방식별 손실. (c) 잔차 분산의 분해."),
    "ex": (f"ppt/{PPT['s11_physics_residual']}", "물리 모델과 잔차 GP의 결합 예시(GEM-IPM #3, 0.9n·0.8U, q축 적분 보정률 스윕). (a) 물리 모델 Φ와 실제 모터 (b) 실제 잔차와 잔차 GP 예측 ± 2σ (c) Φ + g와 실제 모터. 별은 각 곡선의 최소점이다."),
    "zs": (f"ppt/{PPT['s12_zeroshot']}", "신규 모터 Prius 2004(학습 제외, 0.5n·1.0U)에 대한 q축 잔차 GP. (a) 기존 경우별 가중치 합 대 s 거리 (b) 모터별 가중치 비율 (c) 실험 0회 예측 평균 ± 2σ와 실제 모터."),
    "sim": (f"ppt/{PPT['s13_similarity']}", "모터 6종 각각을 신규 모터로 두었을 때, 다른 모터 경우와의 잔차 패턴 상관 대 s 거리. 색은 상대 모터, 검은 선은 구간 중앙값이다."),
    "rerr": (f"ppt/{PPT['s15_residual_error']}", "모터별 잔차 예측 오차(RMSE, log₁₀). 회색: 잔차 0 가정(물리 모델만), 하늘색: 다른 모터 평균 잔차, 파랑: s를 입력으로 쓴 공유 GP."),
    "abl": (f"ppt/{PPT['s16_ablation']}", "신규 모터 실험 횟수별 손실(중앙값). (a) 물리 모델 유무에 따른 비교 (b) 잔차를 빌려 오는 방식에 따른 비교. 실험점은 모든 방법이 같은 무작위 점을 쓴다."),
    "Q2": (f"figs/{os.path.basename(EXTRA['Q2'])}", "실험점 선정 방법별 손실(중앙값). 순차 BO는 모델 최적점에서 시작해 예측이 좋거나 불확실한 Gain을 차례로 실험한다."),
    "cost": (f"ppt/{PPT['s17_cost']}", "실험 횟수에 따른 손실. 선은 중앙값, 띠는 중간 50%. 빨간 점선(손실 10%)에 처음 닿는 횟수를 필요한 실험 수로 본다. (a) 무작위 실험점 (b) 순차 BO."),
}
AFIGS = {
    "T1": (f"figs/{os.path.basename(EXTRA['T1'])}", "실제 모터 162 경우의 최적 Gain. 원래 단위(V/A)에서는 넓게 퍼지고 보정률 κ에서는 모인다."),
    "T4b": (f"figs/{os.path.basename(EXTRA['T4b'])}", "Gain 위치 효과의 검정. (a) Gain 위치가 설명하는 잔차 분산과 순열 귀무분포 (b) 경우를 반씩 나눈 Gain 점별 평균 잔차의 재현성 (c) Gain 점별 평균 잔차."),
    "T3": (f"figs/{os.path.basename(EXTRA['T3'])}", "구성요소를 하나씩 더할 때 신규 모터 예측 오차(좌)와 순위 일치도(우)."),
    "T6": (f"figs/{os.path.basename(EXTRA['T6'])}", "신규 모터 고유 오차 δ. (a) g 적용 전후 잔차 분포 (b) 실제 모터별 δ 크기와 명판 자속 오차 (c) Gain 거리에 따른 δ의 유사도."),
    "A19": (f"ppt/{PPT['s19_appendix']}", "모터 1–3에서 비례 보정률 0.02 / 0.1 / 0.5일 때 d·q축 전류 응답."),
    "A20": (f"ppt/{PPT['s20_appendix']}", "모터 4–6에서 같은 조건의 전류 응답."),
}
fno = {k: i + 1 for i, k in enumerate(FIGS)}; ano = {k: f"A{i + 1}" for i, k in enumerate(AFIGS)}
F = lambda k: f"그림 {fno[k]}" if k in fno else f"그림 {ano[k]}"
def FIG(k):
    src, cap = (FIGS | AFIGS)[k]
    return f'<figure><img src="{src}" alt="{F(k)}" loading="lazy"><figcaption><b>{F(k)}.</b> {cap}</figcaption></figure>'
TORDER = ["var", "kopt", "motor", "cond", "mis", "log", "ls", "gw", "dec", "t5m", "lad", "abl", "q2", "cost"]
tno = {k: i + 1 for i, k in enumerate(TORDER)}
T = lambda k: f"표 {tno[k]}"
def TB(k, cap, head, rows, note=""):
    n = f"<p class='tnote'>{note}</p>" if note else ""
    return (f"<div class='tcap'><b>{T(k)}.</b> {cap}</div><div class='tw'><table><thead><tr>" + "".join(f"<th>{h}</th>" for h in head)
            + "</tr></thead><tbody>" + rows + f"</tbody></table></div>{n}")
EQ = lambda n, body: f"<div class='eqn'><div class='eqb'>{body}</div><span>({n})</span></div>"

var_rows = '''
<tr><td rowspan="2">Gain (x)</td><td>비례 보정률 κp (d, q)</td><td>Kp · Ts ÷ L</td><td class="w">한 샘플에 고치는 오차의 비율</td></tr>
<tr><td>적분 보정률 κi (d, q)</td><td>Ki · Ts² ÷ L</td><td class="w">누적 오차를 고치는 비율</td></tr>
<tr><td rowspan="6">모터·운전조건 (θ)</td><td>s₁, s₂</td><td>Ts ÷ τd, Ts ÷ τq</td><td class="w">제어주기 ÷ 전기 시정수</td></tr>
<tr><td>s₃</td><td>Lq ÷ Ld</td><td class="w">돌극성</td></tr>
<tr><td>s₄</td><td>ωe · Ts</td><td class="w">한 샘플 동안의 회전각(속도)</td></tr>
<tr><td>s₅</td><td>ωe · ψ ÷ (Udc/2)</td><td class="w">역기전력 비중</td></tr>
<tr><td>s₆</td><td>(Udc/2) · Ts ÷ (Lq · Imax)</td><td class="w">전압 여유</td></tr>'''
cond_rows = "".join(f"<tr><td>{sp} n ({lab})</td><td>{sp}n · 0.8U</td><td>{sp}n · 1.0U</td><td>{sp}n · 1.2U</td></tr>" for sp, lab in [(0.2, '저속'), (0.5, '중속'), (0.9, '고속')])
mis_rows = '''
<tr><td>명판 오차 (R, L, ψ)</td><td>각각 ±20% 균등분포</td></tr>
<tr><td>자기 포화 (d축, q축)</td><td>kd 0.05–0.3, kq 0.2–0.6</td></tr>
<tr><td>인버터 데드타임</td><td>Udc의 1–3%</td></tr>
<tr><td>전류 센서 잡음</td><td>Imax의 0.5% (표준편차)</td></tr>'''
dec_rows = f'''
<tr><td>공통 보정 r̄</td>{num(f"{GW['rbar']:+.3f}")}{num(f"×{10**GW['rbar']:.2f}")}</tr>
<tr><td>빌린 보정 Σᵢ wᵢ(rᵢ − r̄)</td>{num(f"{GW['borrowed']:+.3f}")}{num(f"×{10**GW['borrowed']:.2f}")}</tr>
<tr><td>예측 μ_g = 공통 + 빌린 보정</td>{num(f"{GW['mu_at_opt']:+.3f}")}{num(f"×{10**GW['mu_at_opt']:.2f}")}</tr>
<tr><td>실제 잔차</td>{num("+0.066")}{num("×1.16")}</tr>'''
cost_rows = f'''
<tr><td>손실 10% 이내 도달, 무작위 실험점</td>{num(f"{ca['gp_only']}회")}{num(f"{ca['transfer']}회")}{num(sav(ca['gp_only'], ca['transfer']))}</tr>
<tr><td>손실 10% 이내 도달, 순차 BO</td>{num(f"{cb['gp_only']}회")}{num(f"{cb['transfer']}회")}{num(sav(cb['gp_only'], cb['transfer']))}</tr>
<tr><td>실험 10회에서의 손실, 순차 BO</td>{num(f"{q2m.loc['S0-BO', 10]:.1f}%")}{num(f"{q2m.loc['S4-BO', 10]:.1f}%")}<td></td></tr>
<tr><td>실험 0회에서의 손실</td>{num("—")}{num(f"{al.loc[P, 0]:.1f}%")}<td></td></tr>'''
rs_lo, rs_hi = min(d['rs'] for d in MDS), max(d['rs'] for d in MDS); im_lo, im_hi = min(d['i_max'] for d in MDS), max(d['i_max'] for d in MDS)
far3 = 100 * sum(v for _, v in gwf[2:])

H = f"""<title>이종 PMSM 전류제어 Gain 전이</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Noto+Serif+KR:wght@400;600;700&family=IBM+Plex+Sans+KR:wght@500;700&family=IBM+Plex+Mono:wght@400&display=swap">
<style>
/* Layout: a written research report — single serif column, numbered sections, numbered figures/tables/equations; crimson from the deck used only for headings and labels. */
:root {{ --bg:#fbfaf9; --paper:#ffffff; --ink:#1e1b1c; --muted:#62595c; --line:#e3dcde; --accent:#8a1538; --soft:#f6ecef; --figbg:#ffffff;
  --f-body:"Noto Serif KR", "Apple SD Gothic Neo", Georgia, serif; --f-head:"IBM Plex Sans KR", system-ui, -apple-system, sans-serif; --f-mono:"IBM Plex Mono", ui-monospace, Menlo, monospace; }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{ --bg:#141112; --paper:#1b1718; --ink:#ebe5e7; --muted:#a69a9e; --line:#342b2e; --accent:#e9919f; --soft:#271c20; --figbg:#f5f2f3; color-scheme:dark; }} }}
:root[data-theme="dark"] {{ --bg:#141112; --paper:#1b1718; --ink:#ebe5e7; --muted:#a69a9e; --line:#342b2e; --accent:#e9919f; --soft:#271c20; --figbg:#f5f2f3; color-scheme:dark; }}
body {{ background:var(--bg); color:var(--ink); font-family:var(--f-body); font-size:16px; line-height:1.9; }}
.wrap {{ max-width:780px; margin:0 auto; padding-block:48px 88px; padding-left:max(16px, env(safe-area-inset-left, 0px)); padding-right:max(16px, env(safe-area-inset-right, 0px)); }}
header {{ text-align:center; margin-bottom:28px; }}
.kicker {{ font-family:var(--f-head); font-size:12.5px; letter-spacing:.1em; color:var(--accent); }}
h1 {{ font-family:var(--f-head); font-size:26px; line-height:1.45; margin:.5em 0 .3em; text-wrap:balance; }}
.en {{ font-size:14.5px; color:var(--muted); font-style:italic; margin:0; }}
.by {{ font-family:var(--f-head); font-size:14px; color:var(--muted); margin-top:12px; }}
.abs {{ background:var(--paper); border:1px solid var(--line); border-radius:4px; padding:18px 22px; margin:8px 0 10px; }}
.abs h2 {{ margin:0 0 6px; font-size:15px; border:0; padding:0; }}
.abs p {{ margin:0; font-size:15px; line-height:1.85; text-align:justify; }}
.kw {{ font-size:14px; color:var(--muted); margin:10px 0 0; }}
h2 {{ font-family:var(--f-head); font-size:20px; margin:56px 0 10px; text-wrap:balance; }}
h3 {{ font-family:var(--f-head); font-size:16.5px; margin:34px 0 6px; text-wrap:balance; }}
p {{ margin:0 0 14px; text-align:justify; word-break:keep-all; }}
.toc {{ font-family:var(--f-head); font-size:14px; columns:2 220px; margin:14px 0 0; padding-left:18px; }}
.toc a {{ color:var(--accent); text-decoration:none; }} .toc a:hover {{ text-decoration:underline; }}
figure {{ margin:22px 0 24px; }}
figure img {{ display:block; width:100%; max-width:100%; background:var(--figbg); border:1px solid var(--line); border-radius:3px; padding:6px; box-sizing:border-box; }}
figcaption, .tcap {{ font-family:var(--f-head); font-size:13.5px; line-height:1.65; color:var(--muted); margin-top:8px; }}
figcaption b, .tcap b {{ color:var(--accent); font-weight:700; }}
.tcap {{ margin:22px 0 6px; color:var(--ink); }}
.tnote {{ font-family:var(--f-head); font-size:12.5px; color:var(--muted); margin:-2px 0 18px; }}
.tw {{ overflow-x:auto; border-top:2px solid var(--ink); border-bottom:2px solid var(--ink); margin:0 0 18px; }}
table {{ border-collapse:collapse; width:100%; font-family:var(--f-head); font-size:13.5px; font-variant-numeric:tabular-nums; line-height:1.55; }}
th, td {{ padding:6px 10px; border-bottom:1px solid var(--line); text-align:left; white-space:nowrap; vertical-align:top; }}
th {{ font-weight:500; border-bottom:1px solid var(--ink); }} tbody tr:last-child td {{ border-bottom:0; }}
td.n {{ text-align:right; font-family:var(--f-mono); }} td.w {{ white-space:normal; min-width:170px; }}
.eqn {{ display:flex; align-items:center; gap:12px; margin:14px 0 18px; }}
.eqb {{ flex:1; min-width:0; overflow-x:auto; font-family:var(--f-mono); font-size:14px; line-height:1.75; white-space:pre; background:var(--soft); padding:10px 14px; border-radius:3px; }}
.eqn > span {{ font-family:var(--f-head); font-size:13.5px; color:var(--muted); flex:none; }}
ol.rq {{ margin:4px 0 16px; }} ol.rq li {{ margin:4px 0; }}
.ref {{ font-size:14px; line-height:1.7; padding-left:22px; }} .ref li {{ margin:4px 0; }}
sup {{ font-size:.7em; }}
a:focus-visible {{ outline:2px solid var(--accent); outline-offset:2px; }}
</style>
<div class="wrap">
<header>
<div class="kicker">2026 캡스톤 디자인 · 결과 보고서</div>
<h1>물리 기반 잔차 Gaussian Process를 이용한<br>이종 PMSM 간 전류제어 Gain 전이</h1>
<p class="en">Physics-Informed Residual GP for Transferring Current-Control Gains Across PMSMs</p>
<div class="by">수학과 노경희 · 2026년 11월 30일</div>
</header>

<section class="abs">
<h2>초록</h2>
<p>영구자석 동기모터(PMSM)의 전류제어 PI Gain은 모터의 저항, 인덕턴스, 자속에 따라 최적값이 달라지므로, 새 모터가 들어올 때마다 시험을 반복하며 다시 튜닝해야 한다. 다른 모터의 최적 Gain을 그대로 옮겨 쓰면 전류 추종 오차가 최적 대비 중앙값 {MOT['copy_regret_median']:.0f}% 커진다. 본 연구는 기존 모터에서 얻은 시험 데이터를 신규 모터로 전이해 튜닝 실험 횟수를 줄이는 방법을 제안한다. 먼저 d·q축 전류 방정식을 무차원화하여 제어 Gain을 보정률 4개로, 모터와 운전조건을 무차원 수 6개로 표현하는 물리 모델을 구성한다. 다음으로 물리 모델이 설명하지 못하는 로그 오차, 즉 잔차를 Gain과 무차원 수를 입력으로 하는 Gaussian Process(GP)로 학습하고, 신규 모터에서는 소수의 실험으로 그 모터 고유의 오차를 추가로 보정한다. 공개 PMSM 6종에 명판 오차, 자기 포화, 데드타임, 센서 잡음을 넣은 "실제 모터" 18대에 대해 모터 계열 단위 교차검증을 수행했다. 그 결과 신규 모터 실험 없이도 손실 {al.loc[P, 0]:.0f}%의 Gain을 제시했고, 손실 10% 이내에 도달하는 데 필요한 실험 수를 무작위 탐색 기준 {ca['gp_only']}회에서 {ca['transfer']}회로, 순차 베이지안 최적화 기준 {cb['gp_only']}회에서 {cb['transfer']}회로 줄였다. 또한 GP가 데이터로부터 중요하다고 학습한 변수(역기전력 비중, 전압 여유)는 무차원 방정식에서 예상한 오차 원인과 일치했다.</p>
<p class="kw"><b>주제어</b>: PMSM, 전류제어, PI Gain 튜닝, 전이 학습, Gaussian Process, 무차원화, 베이지안 최적화</p>
</section>
<ol class="toc"><li><a href="#s1">연구 동기</a></li><li><a href="#s2">연구 질문과 문제 정의</a></li><li><a href="#s3">데이터와 실험 설정</a></li><li><a href="#s4">방법</a></li><li><a href="#s5">결과</a></li><li><a href="#s6">논의</a></li><li><a href="#s7">결론: 기여와 한계</a></li><li><a href="#ref">참고문헌 · 부록</a></li></ol>

<h2 id="s1">1. 연구 동기</h2>
<h3>1.1 신규 모터마다 반복되는 캘리브레이션</h3>
<p>본 연구는 현대자동차 모터제어 과제에서 최적 전류제어를 위한 캘리브레이션 변수(CAL)를 도출하는 업무에서 출발했다. 전류제어기의 성능은 d·q축 PI Gain에 크게 좌우되며, 적절한 Gain은 모터의 저항 R, 인덕턴스 L, 자속 ψ에 따라 달라진다. 따라서 새 모터가 들어오면 Gain 후보마다 시뮬레이션이나 시험을 반복해 최적값을 찾고, 그 결과로 CAL을 확정한다({F('proc')}). 문제는 다음 신규 모터가 들어왔을 때 이 과정이 처음부터 다시 반복된다는 점이다. 이전 모터에서 수집한 시험 데이터는 그 모터에만 쓰이고 버려지며, 모터 종류가 늘어날수록 시간과 비용이 누적된다. 기존 모터에서 학습한 목적함수를 신규 모터에 재사용할 수 있다면 이 반복을 줄일 수 있다.</p>
{FIG('proc')}

<h3>1.2 최적 Gain의 정의</h3>
<p>Gain의 좋고 나쁨은 전류 지령을 계단 형태로 바꿨을 때 실제 전류가 지령을 얼마나 잘 따라가는지로 평가한다. 시뮬레이션은 22 ms 동안 수행하며, d축 지령을 2 ms에 −0.3·Imax로, q축 지령을 12 ms에 +0.5·Imax로 바꾼다. 디지털 제어기의 1샘플 계산 지연을 포함하며 제어주기는 Ts = {Ts*1e6:.0f} µs이다. 2 ms 이후 구간에서 전류 추종 오차의 시간 평균을 축별로 구하고, 두 축 중 나쁜 쪽을 오차 F로 정의한다. 시뮬레이션이 발산하면 F = 1(100%)로 둔다.</p>
{EQ(1, "IAE_d = (1/T) ∫ |i*_d − i_d| dt / I_max,   IAE_q 동일\nF = max(IAE_d, IAE_q)")}
<p>{F('opt')}(a)는 BLY171D에서 비례 Gain만 바꿨을 때의 q축 응답이다. 비례 Gain이 너무 작으면 전류가 느리게 따라가 F = {stp['too small']['F_pct']:.1f}%이고, 너무 크면 1샘플 지연 때문에 출렁여 F = {stp['too large']['F_pct']:.1f}%이다. 그 사이에서 F가 가장 작은 지점(F = {stp['optimum']['F_pct']:.1f}%)이 최적 Gain이다. {F('opt')}(b)는 6종 모터 모두에서 비례 Gain을 훑은 결과로, 가로축을 보정률 Kp·Ts/L로 바꾸면 모든 모터가 비슷한 위치에서 최저점을 가진다. 이 관찰은 2.2절의 무차원 변수 설계로 이어진다.</p>
{FIG('opt')}
<p>각 모터와 운전조건마다 기준이 되는 최적 오차 F<sub>ref</sub>는 Gain 200점(라틴 하이퍼큐브 표본), 규칙 기반 Gain, 물리 모델의 최적점을 모두 시험한 뒤 가장 좋은 점에서 Powell 국소 탐색을 150회 더 수행해 얻은 최솟값이다. 어떤 방법이 고른 Gain의 품질은 F<sub>ref</sub> 대비 상대 손실로 평가한다.</p>
{EQ(2, "손실 [%] = 100 × ( F(고른 Gain) / F_ref − 1 )")}

<h3>1.3 모터 물성과 최적 Gain</h3>
<p>PI 전류제어기({F('pi')})의 고전적 설계식은 Kp = ωc·L, Ki = ωc·R이다. 여기서 ωc는 원하는 전류제어 대역폭이다. 즉 최적 비례 Gain은 인덕턴스를, 최적 적분 Gain은 저항을 따라 움직인다. 본 연구에서 사용한 6종 모터에서도 이 관계가 그대로 나타나, log Kp*와 log L의 상관계수는 {MOT['corr_logL_logKp']:.2f}, log Ki*와 log R의 상관계수는 {MOT['corr_logR_logKi']:.2f}였다. 이 밖에도 자속 ψ, 전압 여유, 샘플링 주기 Ts가 최적 Gain에 영향을 준다.</p>
{FIG('pi')}

<h3>1.4 다른 모터의 Gain을 빌려 쓸 때의 실패</h3>
<p>모터마다 목적함수 지형이 다르므로 최적점의 위치도 다르다({F('land')}). 6종 모터 사이에서 최적 Kp는 최대 {MOT['Kp_ratio']:.0f}배, 최적 Ki는 최대 {MOT['Ki_ratio']:.0f}배 차이가 난다. 한 모터의 최적 Gain을 다른 모터에 그대로 적용하면 30개 조합에서 손실의 중앙값이 {MOT['copy_regret_median']:.0f}%였고, {MOT['copy_share_gt50']:.0f}%의 조합에서 손실이 50%를 넘었다(최악 {MOT['copy_regret_max']:,.0f}%). 따라서 Gain 값 자체를 옮기는 방식은 쓸 수 없으며, 모터 물성의 차이를 반영해 목적함수를 옮기는 방법이 필요하다.</p>
{FIG('land')}

<h2 id="s2">2. 연구 질문과 문제 정의</h2>
<p>본 연구가 답하려는 질문은 다음 두 가지이다.</p>
<ol class="rq"><li>기존 모터에서 학습한 목적함수를 신규 모터로 전이할 수 있는가?</li><li>전이를 통해 신규 모터에서 필요한 시험 횟수를 얼마나 줄일 수 있는가?</li></ol>
<p>목적함수 전이의 개념은 {F('concept')}와 같다. 기존 모터에서 Gain x, 모터 물성 θ, 목적함수 값 J를 수집해 대리 모델 Ĵ(x; θ)를 학습한다. 신규 모터가 들어오면 그 물성 θ′만 넣어 목적함수를 예측하고, 적은 수의 시험으로 최적 Gain x*를 찾는다.</p>
{FIG('concept')}
<h3>2.1 최적화 문제</h3>
{EQ(3, "x*(θ) = argmin_x  J(x ; θ),     J(x ; θ) = max(IAE_d, IAE_q) / I_max\nθ = (R, L_d, L_q, ψ, T_s, …)   (전압 여유 포함 모터 물성과 운전조건)")}
<h3>2.2 무차원 변수: Gain 4개와 모터·운전조건 6개</h3>
<p>모터마다 전류, 전압, 시간의 크기가 수십~수백 배 다르므로 원래 단위의 Gain과 물성을 그대로 비교하면 전이가 어렵다. 이를 해결하기 위해 전류를 Imax로, 시간을 Ts로, 전압을 Lq·Imax/Ts로 나누어 d·q축 전류 방정식을 무차원화했다. 그러면 방정식에 남는 변수는 {T('var')}의 10개뿐이다. Gain은 비례·적분 보정률 4개(d, q축 각각)로, 모터와 운전조건은 무차원 수 s₁…s₆로 표현된다.</p>
{TB("var", "무차원 변수의 정의", ["구분", "변수", "정의", "물리적 의미"], var_rows)}
<p>여기서 보정률 κ는 운전조건에 의해 정해지는 값이 아니라, 우리가 선택하는 Gain을 모터 크기로 나눈 것이다. Kp = κp·L/Ts로 언제든 원래 단위로 되돌릴 수 있으므로 정보의 손실이 없다. 모터와 운전조건(즉 s)이 결정하는 것은 최적 보정률 κ*(s)의 위치이다. 보정률 좌표의 이점은 {T('kopt')}에서 확인할 수 있다. 6종 모터의 최적 비례 Gain은 원래 단위로 {r_raw:.1f}배 차이가 나지만, 보정률로 바꾸면 {r_k:.1f}배 차이로 줄어든다. 즉 모든 모터가 한 샘플에 오차의 {100*G.kpq.min():.0f}–{100*G.kpq.max():.0f}%를 고치는 Gain을 최적으로 가진다. 남은 차이는 s₁…s₆가 설명한다(부록 {F('T1')}).</p>
{TB("kopt", "모터별 최적 비례 Gain: 원래 단위와 보정률 비교", ["모터", "Lq", "최적 Kp [V/A]", "최적 κp"], krows, "실제 모터 3대 × 운전조건 9가지의 중앙값.")}

<h2 id="s3">3. 데이터와 실험 설정</h2>
<h3>3.1 공개 PMSM 6종</h3>
<p>물성이 크게 다른 공개 PMSM 6종을 사용했다({T('motor')}). 고정자 저항은 {rs_lo:.3f}–{rs_hi:.2f} Ω, 최대 전류는 {im_lo:.2f}–{im_hi:.0f} A 범위로, 소형 드론급 모터부터 차량 구동용 모터까지 포함한다. 모터 1–2는 Ld = Lq인 표면부착형, 모터 3–6은 Ld ≠ Lq인 매입형이다. 파라미터는 제조사 자료, 공개 코드, 논문과 보고서에서 가져왔다.</p>
{TB("motor", "실험에 사용한 PMSM 6종의 명판값", ["", "모터", "극쌍 p", "Rs [Ω]", "Ld [mH]", "Lq [mH]", "ψ [Wb]", "Imax [A]", "Udc [V]", "정격 [rpm]"], mrows,
   "출처: (1) Anaheim BLY171D, MathWorks mcb.getPMSMParameters (2) TI MotorWare user.h, Anaheim L010976 (3) Zezula et al., arXiv 2504.12193, 2607.29195 (4) Y. Miao, McMaster Univ. 박사논문, 2018 (5) ORNL/TM-2004/247, ORNL/TM-2010/253 (6) gym-electric-motor 기본 PMSM.")}
<h3>3.2 운전조건</h3>
<p>운전조건은 회전속도 3단계와 DC 링크 전압 3단계를 조합한 9가지이다({T('cond')}). 속도는 각 모터 정격 속도의 0.2, 0.5, 0.9배, 전압은 정격 DC 링크 전압의 0.8, 1.0, 1.2배이다. 같은 모터라도 운전조건이 바뀌면 s₄(속도), s₅(속도와 전압), s₆(전압)가 바뀌므로, 모델 입장에서는 서로 다른 문제가 된다. s₁–s₃는 모터 고유값이다.</p>
{TB("cond", "운전조건 (속도 × DC 링크 전압)", ["속도", "0.8 U", "1.0 U", "1.2 U"], cond_rows)}
<h3>3.3 명판값과 다른 "실제 모터"</h3>
<p>실제 모터는 명판값과 정확히 같지 않으며, 물리 모델이 담지 않는 비이상성을 가진다. 이를 반영하기 위해 모터마다 불일치 세트 3개를 무작위로 뽑아 실제 모터 18대(6종 × 3세트)를 만들었다({T('mis')}). 물리 모델은 명판값만 알고, 모든 평가는 이 실제 모터 시뮬레이터에서 수행한다. 따라서 물리 모델과 실제 모터의 차이가 곧 본 연구에서 학습해야 할 잔차이다.</p>
{TB("mis", "실제 모터에 넣은 불일치 요인 (물리 모델에는 없음)", ["요인", "범위"], mis_rows)}
<h3>3.4 데이터 규모와 평가 방식</h3>
<p>실제 모터 18대와 운전조건 9가지를 조합한 162 경우마다 Gain 200점을 시험해 총 {N_LHS:,}개의 시험 데이터를 만들었다. 평가는 모터 계열 단위로 하나씩 빼는 교차검증(leave-one-family-out)으로 수행했다. 한 모터 계열(실제 모터 3대)을 신규 모터로 두고 학습에서 완전히 제외한 뒤, 나머지 5종 × 3대 × 9조건에서 경우마다 Gain 10점을 뽑은 {NIT:,}점으로 모델을 학습한다. 그리고 제외한 모터의 27 경우에서 신규 모터 실험 횟수 n을 0, 5, 10, 20, 50회로 바꿔 가며 성능을 잰다. 이를 6개 계열에 대해 돌아가며 반복하고, 실험점 선택의 무작위성을 고려해 시드 5회를 반복한다. 보고하는 손실은 162 경우 × 5회 = 810개의 중앙값이다.</p>

<h2 id="s4">4. 방법</h2>
<h3>4.1 전체 구조</h3>
<p>제안 방법의 질문은 "물리 모델이 놓치는 성능 차이를 모터 간 전이 학습으로 보정하여 신규 모터의 튜닝 비용을 줄일 수 있는가"이다. 전체 구조는 {F('frame')}와 같다. 기존 모터 A–E의 시험 데이터와 명판값, 운전조건으로 물리 기반 모델과 전이 가능한 잔차 GP를 구성한다. 이 모델만으로 신규 모터에서 시험 없이 Gain을 제시하는 것이 Zero-shot 최적화이고, 신규 모터 D에서 소수의 시험을 수행해 모델을 보정하는 것이 Few-shot 적응이다. 전이 GP를 베이지안 최적화에 활용하는 틀은 Tighineanu 등<sup>[1]</sup>을 따랐고, 여기에 물리 모델과 무차원 변수를 결합했다.</p>
{FIG('frame')}

<h3>4.2 물리 모델 Φ</h3>
<p>무차원화한 d·q축 이산시간 전류 방정식은 다음과 같다. 여기서 ĩ는 Imax로 나눈 전류, ũ는 정규화한 전압 지령이며, 전압 지령은 인버터 한계 s₆로 제한된다. 이 방정식을 보정률 κ의 PI 제어기로 시뮬레이션하면 명판값과 운전속도만으로 오차 Φ(κ; s)를 계산할 수 있다. κ와 s가 같으면 크기가 다른 두 모터도 같은 Φ를 가진다.</p>
{EQ(4, "ĩ_d[k+1] = (1 − s₁)·ĩ_d[k] + s₃·( ũ_d + s₄·ĩ_q )\nĩ_q[k+1] = (1 − s₂)·ĩ_q[k] + ũ_q − (s₄/s₃)·ĩ_d − s₅·s₆\nũ = κp·e + κi·Σe,   |ũ| ≤ s₆      ⇒   F = Φ(κ ; s)")}

<h3>4.3 물리 모델과 잔차 GP의 결합</h3>
<p>GP가 목적함수 전체를 처음부터 배우지 않도록, 물리 모델이 설명하는 부분은 Φ에 맡기고 GP는 물리 모델이 놓친 부분만 배운다({F('struct')}). 잔차 r은 실제 오차와 물리 모델 오차의 로그 차이로 정의하며, 최종 예측은 두 항의 합이다.</p>
{FIG('struct')}
{EQ(5, "r = log₁₀ F_real − log₁₀ Φ(κ ; s)\nlog₁₀ F̂ = log₁₀ Φ(κ ; s) + g(κ, s),     F̂ = Φ · 10^g")}
<p>잔차를 로그로 정의한 이유는 세 가지이다. 첫째, 물리 모델의 오차는 더해지는 형태가 아니라 곱해지는 형태이다. 전체 {LG['n']:,}개 시험점을 Φ의 크기에 따라 5등분하면, 선형 차이 F − Φ의 표준편차는 Φ가 클수록 {LG['sd_lin_by_phi_quintile'][0]:.3f}에서 {LG['sd_lin_by_phi_quintile'][4]:.3f}로 약 {LG['sd_lin_by_phi_quintile'][4]/LG['sd_lin_by_phi_quintile'][0]:.0f}배 커지지만, 로그 비의 표준편차는 {min(LG['sd_log_by_phi_quintile']):.2f}–{max(LG['sd_log_by_phi_quintile']):.2f}로 거의 일정하다({T('log')}). 일정한 분산은 GP의 정상성 가정과 맞는다. 둘째, F는 {LG['F_min']:.3f}에서 {LG['F_max']:.1f}까지 약 {LG['F_range']:.0f}배 범위에 걸쳐 있어 분포가 크게 치우쳐 있다(왜도 {LG['skew_F']:.2f}). 로그를 취하면 왜도가 {LG['skew_logF']:.2f}로 대칭에 가까워진다. 셋째, 예측 F̂ = Φ·10^g는 항상 양수이고, 로그 차이는 상대 차이이므로 상대 손실로 정의한 평가 지표와 척도가 같다.</p>
{TB("log", "Φ 크기 구간별 오차의 흩어짐: 선형 차이와 로그 비", ["Φ 크기 (5분위)", "sd(F − Φ)", "sd(log₁₀ F/Φ)"], logrows)}

<h3>4.4 잔차 GP에 Gain을 입력으로 넣는 이유</h3>
<p>잔차를 모터·운전조건마다 하나의 상수로 보정하면 Φ 곡선이 위아래로 평행 이동할 뿐이므로, 보정 후에도 최소점의 위치는 Φ와 같다. 최적 Gain을 바로잡으려면 잔차가 Gain에 따라 달라지는 모양까지 예측해야 한다. {F('T4c')}(a)는 학습에서 제외한 GEM-IPM #3에서 q축 적분 보정률을 바꿔 가며 본 예이다. 물리 모델은 적분 Gain을 바꿔도 오차가 거의 그대로라고 보는데, 이는 포화·데드타임·명판 오차와 같은 지속적인 외란이 모델에 없어 적분 동작이 필요 없다고 판단하기 때문이다. 실제 모터는 적분 Gain이 작으면 오차가 크다. 이 경우의 정확한 평균 잔차로 상수 보정을 해도 손실은 {GWY['sweep_loss']['const']:.0f}%로 그대로이지만, Gain을 입력으로 받는 g(κ, s)는 손실을 {GWY['sweep_loss']['phig']:.0f}%로 줄였다.</p>
{FIG('T4c')}
<p>이 효과는 한 예시에 국한되지 않는다. 162 경우 전체에서 실험 0회일 때의 손실은 상수 보정 {GWY['decision_N0']['G0']:.1f}%에서 Gain을 입력으로 넣으면 {GWY['decision_N0']['GK']:.1f}–{GWY['decision_N0']['GKS']:.1f}%로 줄었다({F('T4c')}(b)). 162 경우가 모두 같은 Gain 200점을 시험했으므로 잔차의 분산을 경우와 Gain으로 분해할 수 있는데, 상수 보정으로 고칠 수 있는 경우 간 차이는 {100*GWY['v_case']:.0f}%에 그치고, Gain 위치가 {100*GWY['v_gain']:.0f}%, Gain과 경우의 상호작용이 {100*GWY['v_int']:.0f}%를 차지했다({F('T4c')}(c)). Gain 위치의 효과는 순열 검정에서 무작위로 섞은 경우의 최대치({100*RG['null_max']:.1f}%)를 크게 넘었고, 경우를 반씩 나눠 구한 Gain 점별 평균 잔차의 상관이 {RG['split_half_corr']:.2f}로 재현성이 높았다(부록 {F('T4b')}). 상호작용이 크다는 것은 잔차가 Gain과 모터·조건에 함께 의존한다는 뜻이므로, 잔차 GP의 입력에는 κ와 s가 모두 필요하다.</p>
<p>{F('ex')}는 같은 예시에서 세 단계를 나란히 보인 것이다. (a) 명판값만으로 계산한 물리 모델은 적분 Gain의 효과를 놓친다. (b) 다른 모터의 데이터로만 학습한 잔차 GP는 신규 모터 시험 없이도 잔차의 모양을 예측한다. (c) 둘을 합친 예측은 실제 모터와의 오차를 0.171에서 0.092로 줄였고, 예측 최소점(★)이 실제 최소점과 같은 위치에 놓였다.</p>
{FIG('ex')}

<h3>4.5 잔차 GP의 커널과 학습</h3>
<p>GP의 커널은 두 입력점의 잔차가 얼마나 닮았을지에 대한 가정이다. 본 연구에서는 Gain 차이와 s 차이를 합친 거리 d에 대한 Matern 5/2 커널에 관측 잡음 항을 더해 사용했다. 각 입력 차원마다 길이척도 ℓ을 따로 두는 ARD(automatic relevance determination) 구조이며, ℓ은 "이 차원에서 이만큼 떨어지면 더 이상 닮지 않는다"는 거리를 뜻한다. 입력 10개는 표준화했고, d축과 q축 오차에 대해 GP를 각각 학습한다.</p>
{EQ(6, "k_g((κ,s), (κ′,s′)) = σ_f² · Matern₅/₂(d) + σ_n² · 𝟙[같은 점]\nd² = Σⱼ (κⱼ − κ′ⱼ)² / ℓⱼ²  +  Σₘ (sₘ − s′ₘ)² / ℓₘ²")}
<p>하이퍼파라미터 θ = (σ_f, ℓ₁…ℓ₁₀, σ_n)은 기존 모터 N = {NIT:,}점의 잔차 r에 대한 주변우도를 최대화해 정한다. K는 학습점 사이의 커널 행렬, r̄는 잔차의 평균이다.</p>
{EQ(7, "log p(r | θ) = −½ (r − r̄)ᵀ (K + σ_n² I)⁻¹ (r − r̄) − ½ log|K + σ_n² I| − (N/2) log 2π")}
<p>신규 모터의 무차원 수 s*와 Gain κ*에서의 사후 평균과 분산은 식 (8)과 같다. 평균은 두 항으로 나뉜다. 첫째 항 r̄는 모든 기존 모터에 공통인 보정이고, 둘째 항은 학습점마다 가중치 wᵢ를 주어 그 점의 잔차가 평균에서 벗어난 만큼을 빌려 오는 보정이다. 가중치는 커널을 통해 정해지므로, (κ, s)가 신규 모터와 가까운 기존 모터일수록 많이 반영된다. 반대로 가까운 기존 점이 없으면 k*가 0에 가까워져 평균은 r̄로 돌아가고 분산 σ_g²는 사전 분산까지 커진다.</p>
{EQ(8, "x* = (κ*, s*),   k* = [ k_g(x*, xᵢ) ]ᵢ ,   w = (K + σ_n² I)⁻¹ k*\nμ_g(x*) = r̄ + k*ᵀ (K + σ_n² I)⁻¹ (r − r̄) = r̄ + Σᵢ wᵢ (rᵢ − r̄)\nσ_g²(x*) = k_g(x*, x*) − k*ᵀ (K + σ_n² I)⁻¹ k*")}
<p>학습된 길이척도는 어떤 무차원 수가 잔차를 결정하는지 알려 준다({T('ls')}). 입력이 표준화되어 있으므로 ℓ이 1 근처이면 1 표준편차만 달라도 잔차가 달라지는 중요한 변수이고, 수백 이상이면 사실상 무시되는 변수이다. 12개 GP(6개 계열 × d·q축)의 중앙값을 보면 s₅(역기전력 비중)와 s₆(전압 여유)의 길이척도가 짧고, s₂와 s₄는 매우 길다. 무차원 방정식에 불일치 요인을 넣으면 데드타임에 의한 오차는 2·dtr·s₆, 명판 자속 오차에 의한 오차는 eψ·s₅·s₆에 비례하는 항으로 나타난다. GP가 데이터만으로 고른 중요 변수가 물리적으로 예상한 잔차 원인과 일치한 것이다.</p>
{TB("ls", "학습된 길이척도 ℓ (무차원 수 부분)", ["무차원 수", "ℓ 중앙값", "25–75% 범위", "해석"], lsrows, "6개 계열 × d·q축 = 12개 GP. 입력은 표준화했다.")}

<h3>4.6 신규 모터 Few-shot 적응과 실험점 선정</h3>
<p>공유 잔차 GP g는 기존 모터들의 공통 경향을 담지만, 신규 모터 고유의 불일치(예: 그 모터만의 명판 오차)는 담지 못한다. 신규 모터에서 n회 시험을 수행하면, 각 시험점에서 물리 모델과 공유 GP로도 설명되지 않는 남은 오차 eⱼ를 계산하고, 이를 Gain κ만 입력으로 하는 두 번째 GP δ로 학습한다(관측 잡음 0.001, 상수 평균 포함).</p>
{EQ(9, "eⱼ = log Fⱼ − log Φ(κⱼ ; s*) − μ_g(κⱼ, s*),     δ(κ) ~ GP(c, k_δ)   →   μ_δ, σ_δ")}
<p>최종 예측은 세 항의 합이며, d·q축 예측 중 큰 쪽을 오차 예측으로 쓴다. 다음 시험점은 예측에서 불확실성의 두 배를 뺀 값(lower confidence bound)이 가장 낮은 Gain으로 고르고, 최종 추천 Gain은 예측 평균이 가장 낮은 Gain으로 고른다. 최소화는 무작위 후보 2,000개에서 수행한다. 이 순차 선정 방식(순차 BO)은 예측이 좋은 곳과 아직 불확실한 곳을 함께 고려한다.</p>
{EQ(10, "log F̂(κ) = log Φ(κ ; s*) + μ_g(κ, s*) + μ_δ(κ),     F̂ = max(F̂_d, F̂_q)")}
{EQ(11, "κ_(n+1) = argmin_κ [ log F̂(κ) − 2 σ_δ(κ) ]    (다음 시험)\nκ̂ = argmin_κ log F̂(κ)                         (최종 Gain)")}

<h2 id="s5">5. 결과</h2>
<h3>5.1 신규 모터에 대한 Zero-shot 예측</h3>
<p>신규 모터에서 시험을 한 번도 하지 않은 상태에서 잔차 GP가 무엇을 근거로 예측하는지 확인하기 위해, Prius 2004를 학습에서 제외하고 0.5n·1.0U 조건에서 q축 GP를 분석했다({F('zs')}). GP는 s가 가장 가까운 {gwf[0][0]}(s 거리 {GW['fam_s_dist'][gwf[0][0]]:.1f})에 가중치의 {100*gwf[0][1]:.0f}%를, 그다음으로 가까운 {gwf[1][0]}({GW['fam_s_dist'][gwf[1][0]]:.1f})에 {100*gwf[1][1]:.0f}%를 주었고, s 거리가 4 이상인 나머지 세 모터에는 합쳐 {far3:.0f}%만 주었다({T('gw')}). 별도의 규칙 없이 커널이 비슷한 모터를 골라낸 것이다.</p>
{FIG('zs')}
{TB("gw", "Prius 2004에 대한 기존 모터별 GP 가중치", ["기존 모터", "s 거리", "가중치 비율"], gwrows, "s 거리: 표준화한 s₁…s₆의 유클리드 거리(그 모터 경우들의 중앙값). 가중치 비율: 모터별 |wᵢ| 합의 비율.")}
<p>Prius의 실제 최적 Gain 위치에서 식 (8)의 평균을 두 항으로 나누면 {T('dec')}와 같다. 모든 기존 모터의 평균 잔차 {GW['rbar']:+.3f}는 물리 모델이 실제 오차를 평균 {10**GW['rbar']:.2f}배 과소평가한다는 뜻이다. 그런데 Prius와 비슷한 모터들은 평균보다 덜 과소평가하므로 빌린 보정이 {GW['borrowed']:+.3f}가 되었고, 최종 예측은 {GW['mu_at_opt']:+.3f}(×{10**GW['mu_at_opt']:.2f})였다. 같은 점의 실제 잔차 +0.066과 비교하면, 공통 보정만 쓸 때의 차이 0.088이 빌린 보정을 더해 0.030으로 줄었다. 또한 q축 비례 보정률을 18점 바꿔 가며 실제 모터와 비교한 예측 오차는 물리 모델만 쓸 때 {GW['rmse_phi']:.3f}에서 잔차 GP를 더하면 {GW['rmse_phig']:.3f}로 줄었다. 예측의 표준편차는 평균 {GW['sd_mean']:.2f}로 실제 오차보다 넓었고 18점 모두 ±2σ 안에 들어, 불확실성을 보수적으로 추정했다.</p>
{TB("dec", "Prius 2004의 최적 Gain에서 잔차 예측의 분해 (q축, log₁₀)", ["항", "값", "배수"], dec_rows)}

<h3>5.2 비슷한 모터는 잔차도 닮는다</h3>
<p>5.1절의 가중치가 의미 있으려면 s가 비슷한 모터끼리 실제로 잔차가 닮아야 한다. 이를 확인하기 위해 모터 6종 각각을 신규 모터로 두고, 그 모터의 각 경우와 다른 모터 경우 사이의 잔차 패턴 상관을 s 거리에 따라 그렸다({F('sim')}). 6종 모두 s 거리가 멀어질수록 상관이 떨어졌으며, 거리와 상관 사이의 순위 상관은 {T5M.rank_corr.min():.2f}에서 {T5M.rank_corr.max():.2f} 사이였다. 전체 13,041쌍으로 보면 s가 가까운 쌍의 잔차 상관은 {t5['corr_near']:.2f}, 먼 쌍은 {t5['corr_far']:.2f}였다. 이 관계가 잔차 GP의 커널에 s를 넣는 근거이며, 모터 식별자 대신 s를 입력으로 쓰기 때문에 학습에 없던 모터에도 적용할 수 있다.</p>
{FIG('sim')}
{TB("t5m", "모터별 잔차 유사성과 잔차 예측 오차", ["신규 모터", "가장 가까운 모터", "s 거리", "거리–상관 순위상관", "잔차 = 0", "다른 모터 평균", "공유 GP", "평균 대비"], t5rows, "가운데 세 열은 신규 모터의 잔차 예측 RMSE(log₁₀). 마지막 열은 다른 모터 평균 대비 공유 GP의 개선율.")}

<h3>5.3 공유 잔차 GP가 예측 오차를 낮춘다</h3>
<p>{F('rerr')}와 {T('t5m')}은 모터별 잔차 예측 오차를 세 방식으로 비교한다. 잔차를 0으로 두는 것(물리 모델만)보다 다른 모터의 평균 잔차를 더하는 것이 낫고, s를 쓴 공유 GP는 6종 중 {gbetter}종에서 단순 평균보다 더 나았다. 가까운 모터가 있을수록 이득이 컸는데, GEM-IPM과 s 거리가 {pr.nearest_dist:.1f}인 Prius 2004는 평균 대비 {pr.gain_g_vs_mean_pct:.0f}% 개선되었다. 반면 Estun 400W는 차이가 없었다({es.gain_g_vs_mean_pct:+.0f}%).</p>
{FIG('rerr')}
<p>162 경우 전체에서 구성요소를 하나씩 더하며 신규 모터의 목적함수 예측 오차를 보면 {T('lad')}와 같다(부록 {F('T3')}). 물리 모델만 쓸 때 {t3['rmse']['Φ only']:.3f}였던 예측 오차가 공유 잔차 GP를 더하면 {t3['rmse']['Φ + g']:.3f}, 신규 모터 시험 10회로 δ까지 더하면 {t3['rmse']['Φ + g + δ (10 runs)']:.3f}로 줄었다. Gain 후보의 좋고 나쁨 순서를 맞히는 정도(Spearman 순위 상관)도 {t3['rho']['Φ only']:.3f}에서 {t3['rho']['Φ + g + δ (10 runs)']:.3f}로 높아졌다.</p>
{TB("lad", "구성요소별 신규 모터 예측 성능 (162 경우)", ["모델", "예측 오차 RMSE (log₁₀ F)", "순위 상관"], ladrows)}

<h3>5.4 물리 모델이 첫 시험부터 손실을 낮춘다</h3>
<p>각 구성요소가 최종 Gain의 품질에 얼마나 기여하는지 보기 위해, 모든 방법에 같은 무작위 시험점을 주고 손실을 비교했다({F('abl')}, {T('abl')}). 물리 모델이 없는 방법들(GP만, 물리 없는 전이 GP, Multi-task GP)은 시험 0회에서 Gain을 고를 근거가 없으므로 0회 결과가 없다. 전이 없이 GP만 쓰면 시험 5회에서 손실 {al.loc['S0', 5]:.0f}%이고 50회가 되어야 {al.loc['S0', 50]:.0f}%에 이른다. 반면 물리 모델과 잔차 GP를 쓰면 시험 0회에서 이미 {al.loc[P, 0]:.0f}%이다. 물리 모델만 써도 0회 손실이 {EX['phi_median']:.0f}%이므로, 초기 성능의 대부분은 물리 모델에서 나온다.</p>
{FIG('abl')}
{TB("abl", "방법별 손실(중앙값)과 시험 0회 예측 오차", ["방법", "0회", "5회", "10회", "20회", "50회", "예측 오차 (0회)"], abrows, "열은 신규 모터 시험 횟수. —는 시험 0회에서 Gain을 고를 수 없음을 뜻한다.")}
<p>잔차를 빌려 오는 방식의 비교({F('abl')}(b))에서는, 잔차 GP에 s를 넣은 경우가 모든 시험 횟수에서 예측이 가장 정확했다. s를 뺀 g(κ)보다 예측 오차가 작은 경우의 비율은 시험 횟수에 따라 {kwr.min():.0f}–{kwr.max():.0f}%였다. 최종 손실은 시험 5회에서 {al.loc[P, 5]:.0f}%로 g(κ)의 {al.loc['GK', 5]:.0f}%보다 낮았으나, 시험 0회에서는 차이가 없었다. 시험이 50회처럼 많아지면 물리 모델이 없는 Multi-task GP({al.loc['S2', 50]:.0f}%)가 가장 낮은 손실을 보였다. 데이터가 충분하면 물리 모델의 구조적 편향보다 데이터 적합이 유리해지는 것으로 해석된다.</p>

<h3>5.5 시험점 선정 방식</h3>
<p>같은 모델이라도 어디를 시험하느냐에 따라 결과가 달라진다({F('Q2')}, {T('q2')}). 무작위로 시험하면 손실이 약 {q2m.loc['S4-RND', 10]:.0f}%에서 더 줄지 않았고, 모델 최적점 주변만 시험하면 측정한 점 중 가장 좋은 점은 좋아졌지만 모델이 추천하는 Gain은 개선이 작았다. 순차 BO는 시험 10회에 {q2m.loc['S4-BO', 10]:.1f}%, 20회에 {q2m.loc['S4-BO', 20]:.1f}%로 가장 낮았다. 이는 모델의 최적점이 이미 실제 최적점과 가깝기 때문이다(로그 거리 {t7['dist_phig']:.1f} decade, 무작위 점은 {t7['dist_rand']:.1f} decade). 전이 없이 GP만으로 순차 BO를 하면 시험 5회에 {q2m.loc['S0-BO', 5]:.0f}%로 출발이 크게 늦었다.</p>
{FIG('Q2')}
{TB("q2", "시험점 선정 방식별 손실(중앙값)", ["시험점 선정", "5회", "10회", "20회", "손실 ≤5% 비율 (10회)"], q2rows)}

<h3>5.6 필요한 시험 횟수: 20–50회에서 5회로</h3>
<p>두 번째 연구 질문에 답하기 위해, 같은 시험점 선정 방식을 쓰는 조건에서 전이가 없는 경우와 있는 경우의 손실 곡선을 비교했다({F('cost')}). 손실 10%를 목표로 할 때, 무작위 시험점 기준으로 전이 없는 GP는 {ca['gp_only']}회가 필요했지만 제안 방법은 {ca['transfer']}회면 충분했다({sav(ca['gp_only'], ca['transfer'])} 절감). 순차 BO 기준으로는 {cb['gp_only']}회에서 {cb['transfer']}회로 줄었다({sav(cb['gp_only'], cb['transfer'])} 절감). 또한 제안 방법은 시험 없이 명판값만으로도 손실 {al.loc[P, 0]:.0f}%의 Gain을 바로 제시한다({T('cost')}). 시험 횟수는 0, 5, 10, 20, 50회에서만 측정했으므로 "5회"는 "5회 이하", 전이 없는 순차 BO의 "20회"는 "10회 초과 20회 이하"로 읽어야 한다.</p>
{FIG('cost')}
{TB("cost", "손실 10% 이내 도달에 필요한 신규 모터 시험 횟수", ["비교 (같은 시험점 선정 방식)", "전이 없음 (GP만)", "전이 (물리 + 잔차 GP)", "절감"], cost_rows)}

<h2 id="s6">6. 논의</h2>
<p><b>전이의 효과는 초기 시험 구간에 집중된다.</b> 시험 20회에 이르면 전이 없는 순차 BO도 손실 {q2m.loc['S0-BO', 20]:.1f}%로 제안 방법({q2m.loc['S4-BO', 20]:.1f}%)을 따라온다. 즉 제안 방법의 가치는 최종 성능의 상한을 높이는 데 있기보다, 처음 몇 번의 시험을 어디서 해야 하는지 알려 주어 같은 성능에 훨씬 빨리 도달하게 하는 데 있다. 실제 현장에서 모터 시험 한 번의 비용이 크다는 점을 고려하면, 이 구간의 절감이 실질적인 의미를 가진다.</p>
<p><b>s가 가깝다고 항상 잔차 상관이 높은 것은 아니다.</b> {F('sim')}에서 거리와 상관의 관계는 뚜렷한 경향이지만 단조적이지는 않다. 같은 s 거리에서도 상관이 넓게 흩어지는 이유는, 상대 모터가 가진 불일치 세트(명판 오차, 포화, 데드타임)가 서로 다르기 때문이다. 같은 모터 계열 안에서도 불일치 세트에 따라 잔차가 달라지며, 이는 s만으로 설명되지 않는 부분이다. GP는 s 하나의 거리가 아니라 학습된 길이척도로 가중한 (κ, s) 거리를 사용하고, 닮은 점이 부족한 곳에서는 불확실성을 크게 추정해 순차 BO가 더 탐색하도록 한다. 한편 Estun 400W는 s가 먼 모터와도 상관이 크게 떨어지지 않아(가장 먼 10%에서도 {es.corr_far10:.2f}) s로 가중하는 이득이 작았다. s 가중의 효과는 신규 모터와 가까운 기존 모터가 있는지, 그리고 거리에 따라 잔차가 얼마나 달라지는지에 달려 있다.</p>
<p><b>불확실성 추정은 보수적이다.</b> Prius 예시에서 예측 표준편차의 평균({GW['sd_mean']:.2f})은 실제 예측 오차({GW['rmse_phig']:.3f})의 약 {GW['sd_mean']/GW['rmse_phig']:.0f}배였다. 실제 값이 모두 신뢰구간 안에 든다는 점에서는 안전하지만, 순차 BO가 필요 이상으로 탐색하게 만들 수 있다. 신규 모터 시험이 쌓이면 δ가 이 불확실성을 줄인다.</p>
<p><b>데이터로 학습한 결과가 물리와 일치한다.</b> 길이척도가 짧게 학습된 s₅와 s₆은 무차원 방정식에서 데드타임과 자속 오차가 나타나는 항이다. 이는 제안 모델이 단순한 블랙박스 회귀가 아니라 물리적으로 해석 가능한 전이를 수행하고 있음을 보여 준다.</p>
<p><b>신규 모터 고유 오차 δ의 원인은 아직 단서 수준이다.</b> 실제 모터 18대에서 δ의 크기는 명판 자속 오차의 크기와 순위 상관 {t6['spearman_abs_ePsi']:.2f}를 보였다(부록 {F('T6')}). 그러나 표본이 18대뿐이고 다른 요인과 함께 변하므로 인과를 주장하기는 어렵다. 불일치 요인을 하나씩 켜는 통제 실험으로 원인을 확인할 필요가 있다.</p>

<h2 id="s7">7. 결론: 기여와 한계</h2>
<p>본 연구는 서로 다른 PMSM 사이에서 전류제어 PI Gain의 목적함수를 전이하는 물리 기반 잔차 GP를 제안하고, 시뮬레이션으로 그 효과를 확인했다. 연구 질문에 대한 답은 다음과 같다. 첫째, 기존 모터에서 학습한 목적함수는 무차원 변수와 잔차 GP를 통해 신규 모터로 전이할 수 있으며, 시험 없이도 손실 {al.loc[P, 0]:.0f}%의 Gain을 제시한다. 둘째, 손실 10% 이내에 도달하는 데 필요한 신규 모터 시험을 무작위 탐색 기준 {sav(ca['gp_only'], ca['transfer'])}, 순차 BO 기준 {sav(cb['gp_only'], cb['transfer'])} 줄였다.</p>
<p>본 연구의 기여는 네 가지이다. (1) 전류제어 문제를 Gain 보정률 4개와 모터·운전조건 무차원 수 6개로 정리하여, 최대 전류가 {im_lo:.1f} A에서 {im_hi:.0f} A까지 다른 모터들을 같은 좌표에 놓았다. 이로써 모터 간 최적 비례 Gain의 차이가 {r_raw:.0f}배에서 {r_k:.1f}배로 줄었다. (2) 목적함수 전체가 아니라 물리 모델의 로그 잔차만 GP로 학습하고, 커널에 무차원 수를 넣어 비슷한 모터에서 자동으로 더 많이 빌려 오는 전이 구조를 만들었다. (3) 모터 계열 단위 교차검증으로 신규 모터 시험 횟수의 절감 효과를 정량화했다. (4) GP가 학습한 중요 변수가 물리적으로 예상한 오차 원인과 일치함을 보여 결과의 해석 가능성을 확보했다.</p>
<p>한계도 분명하다. 첫째, 검증은 모두 시뮬레이션에서 이루어졌다. "실제 모터"는 명판 오차, 포화, 데드타임, 잡음을 넣은 시뮬레이터이며, 실제 하드웨어에서의 검증은 수행하지 않았다. 둘째, 손실 5%라는 더 엄격한 목표에는 시험 20회까지 어느 방법도 도달하지 못했다(순차 BO 20회 {q2m.loc['S4-BO', 20]:.1f}%). 셋째, 모터가 6종뿐이어서 기존 모터 모두와 s가 먼 신규 모터에서는 전이 이득이 작을 수 있다. 넷째, 목적함수로 계단 응답의 추종 오차만 사용했으며, 오버슈트, 전압 포화, 소음과 같은 실무 제약은 다루지 않았다.</p>
<p>향후에는 불일치 요인을 하나씩 켜는 통제 실험으로 신규 모터 고유 오차의 원인을 확인하고, 원인이 특정 물리 파라미터로 모이면 그 파라미터를 시험 데이터로 추정하는 구조로 확장할 계획이다. 또한 측정한 최고점과 모델의 예측 최소점 가운데 최종 Gain을 고르는 규칙을 정리하고, 실제 모터 시험 데이터로 방법을 검증하고자 한다.</p>

<h2 id="ref">참고문헌</h2>
<ol class="ref">
<li>P. Tighineanu et al., "Transfer Learning with Gaussian Processes for Bayesian Optimization," <i>Proc. AISTATS</i>, PMLR vol. 151, pp. 6152–6181, 2022.</li>
<li>C. E. Rasmussen, C. K. I. Williams, <i>Gaussian Processes for Machine Learning</i>, MIT Press, 2006.</li>
<li>A. Brosch et al., <i>IEEE Trans. Power Electronics</i>, 2020; S. Hanke et al., <i>Proc. IEMDC</i>, 2019 (gym-electric-motor).</li>
<li>Y. Miao, PhD thesis, McMaster University, 2018.</li>
<li>Oak Ridge National Laboratory, ORNL/TM-2004/247; ORNL/TM-2010/253.</li>
<li>Zezula et al., arXiv:2504.12193; arXiv:2607.29195.</li>
<li>Anaheim Automation BLY171D·L010976 데이터시트; MathWorks mcb.getPMSMParameters; TI MotorWare user.h.</li>
</ol>

<h2 id="ap">부록 A. 보충 그림</h2>
{FIG('T1')}
{FIG('T4b')}
{FIG('T3')}
{FIG('T6')}
<h2>부록 B. 비례 보정률에 따른 전류 응답</h2>
{FIG('A19')}
{FIG('A20')}
</div>
"""
open(os.path.join(REP, "index.html"), "w").write(H)
print("ok", len(H))
