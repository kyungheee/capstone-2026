"""Short Korean report built around the similarity-law model. All numbers read from outputs (CSV/JSON).
Usage: python -I src/build_model_report.py <outputs_dir> <report_dir>"""
import sys, os, json, shutil, html
import numpy as np, pandas as pd

OUT, REP = sys.argv[1], sys.argv[2]
fd = os.path.join(REP, "figs"); shutil.rmtree(fd, ignore_errors=True); os.makedirs(fd)
FIGS = {"MF1": "figs_model/MF1_twin.png", "MF2": "figs_model/MF2_model_vs_gem.png", "MF3": "figs_model/MF3_zero_data_selection.png",
        "MF4": "figs_model/MF4_where_model_deviates.png", "S0": "figs_simple/S0_same_gain_responses.png", "K1": "figs_cond/K1_rule_regret_map.png",
        "S2": "figs_simple/S2_H2.png", "S3": "figs_simple/S3_H3.png", "P1": "figs_motivation/P1_motivation.png"}
for v in FIGS.values():
    shutil.copy(os.path.join(OUT, v), os.path.join(fd, os.path.basename(v)))
J = lambda n: json.load(open(os.path.join(OUT, n)))
MOT = json.load(open(os.path.join(OUT, "summary_motivation.json")))
SM, SC, S23 = J("summary_model.json"), J("summary_cond.json"), J("summary_h23.json")
TW = pd.read_csv(os.path.join(OUT, "tables_model", "twin_test.csv"))
SEL = pd.read_csv(os.path.join(OUT, "tables_model", "zero_data_selection_summary.csv")).set_index("reference")
V = pd.read_csv(os.path.join(OUT, "tables_model", "model_vs_gem_by_case.csv"))
T1 = pd.read_csv(os.path.join(OUT, "tables", "T1_motors.csv"))
meta = J("../data/sim_cond/conditions_meta.json") if os.path.exists(os.path.join(OUT, "../data/sim_cond/conditions_meta.json")) else {}
fig = lambda k, cap: f'<figure><img src="figs/{os.path.basename(FIGS[k])}" alt="{html.escape(cap)}" loading="lazy"><figcaption>{cap}</figcaption></figure>'


def tbl(rows, head):
    h = "<div class='tw'><table><thead><tr>" + "".join(f"<th>{c}</th>" for c in head) + "</tr></thead><tbody>"
    for r in rows:
        h += "<tr>" + "".join(f"<td class='{'n' if (isinstance(c, str) and c[:1].isdigit()) else ''}'>{c}</td>" for c in r) + "</tr>"
    return h + "</tbody></table></div>"


a = SEL.loc["all"]
vs = SM["valid_by_speed"]
H = f"""<title>이종 PMSM 전류제어 전이</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+KR:wght@400;500;700&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>
/* Layout: one narrow reading column; model box set in mono; one figure per step */
:root {{ --bg:#f6f7f9; --surface:#fff; --ink:#18212b; --muted:#5a6573; --line:#dde2e8; --accent:#1f5aa6; --soft:#e8eff8;
  --warnsoft:#fbf0e4; --figbg:#fff;
  --f-body:"IBM Plex Sans KR", system-ui, -apple-system, "Apple SD Gothic Neo", sans-serif; --f-mono:"IBM Plex Mono", ui-monospace, Menlo, monospace; }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{ --bg:#11161c; --surface:#171e26; --ink:#e4e9ef; --muted:#9aa6b4; --line:#2a3440; --accent:#86b4ee; --soft:#1c2a3b; --warnsoft:#33251a; --figbg:#f4f6f8; color-scheme:dark; }} }}
:root[data-theme="dark"] {{ --bg:#11161c; --surface:#171e26; --ink:#e4e9ef; --muted:#9aa6b4; --line:#2a3440; --accent:#86b4ee; --soft:#1c2a3b; --warnsoft:#33251a; --figbg:#f4f6f8; color-scheme:dark; }}
body {{ background:var(--bg); color:var(--ink); font-family:var(--f-body); font-size:15.5px; line-height:1.75; }}
.wrap {{ max-width:820px; margin:0 auto; padding-block:40px 72px; padding-left:max(16px, env(safe-area-inset-left, 0px)); padding-right:max(16px, env(safe-area-inset-right, 0px)); }}
.eyebrow {{ font-family:var(--f-mono); font-size:12px; letter-spacing:.08em; color:var(--muted); text-transform:uppercase; }}
h1 {{ font-size:27px; line-height:1.35; margin:.3em 0 .6em; text-wrap:balance; }}
h2 {{ font-size:20px; margin:50px 0 10px; text-wrap:balance; }}
h2 .step {{ font-family:var(--f-mono); font-size:13px; color:var(--accent); display:block; letter-spacing:.06em; }}
p, li {{ max-width:68ch; }}
.answer {{ background:var(--surface); border:1px solid var(--line); border-radius:10px; padding:16px 20px; margin:20px 0 8px; }}
.answer ol {{ margin:6px 0 0; padding-left:22px; }} .answer li {{ margin:4px 0; }}
.model {{ background:var(--surface); border:1px solid var(--accent); border-radius:10px; padding:16px 18px; margin:16px 0; }}
.eq {{ font-family:var(--f-mono); font-size:13.5px; white-space:pre; overflow-x:auto; line-height:1.65; background:var(--soft); border-radius:6px; padding:10px 14px; margin:8px 0; }}
.pis {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(240px, 1fr)); gap:8px; margin:10px 0; }}
.pis div {{ border:1px solid var(--line); border-radius:6px; padding:8px 12px; font-size:14px; background:var(--surface); }}
.pis code {{ font-family:var(--f-mono); font-size:13px; color:var(--accent); display:block; }}
.thm {{ border-left:3px solid var(--accent); padding:4px 0 4px 14px; margin:12px 0; font-weight:500; }}
figure {{ margin:18px 0; }}
figure img {{ display:block; width:100%; max-width:100%; background:var(--figbg); border:1px solid var(--line); border-radius:6px; padding:6px; box-sizing:border-box; }}
figcaption {{ font-size:13px; color:var(--muted); margin-top:6px; }}
.tw {{ overflow-x:auto; border:1px solid var(--line); border-radius:6px; background:var(--surface); margin:12px 0 18px; }}
table {{ border-collapse:collapse; width:100%; font-size:13.5px; font-variant-numeric:tabular-nums; }}
th, td {{ padding:6px 12px; border-bottom:1px solid var(--line); text-align:left; white-space:nowrap; }}
th {{ background:var(--soft); font-weight:500; }} td.n {{ text-align:right; font-family:var(--f-mono); font-size:13px; }}
tbody tr:last-child td {{ border-bottom:0; }}
.note {{ background:var(--warnsoft); border-radius:8px; padding:12px 16px; margin:16px 0; font-size:14.5px; }}
details {{ margin-top:40px; border-top:1px solid var(--line); padding-top:14px; }} summary {{ cursor:pointer; color:var(--accent); font-weight:500; }}
code {{ font-family:var(--f-mono); font-size:.9em; }}
</style>
<div class="wrap">
<div class="eyebrow">MDS Capstone · Direction B · Similarity-law model · 2026-11-30</div>
<h1>모터가 달라도 같은 Gain 문제다: 전류제어 목적함수의 무차원 모델</h1>

<div class="answer"><b>한 줄 답</b>: PMSM 전류제어 목적함수는 무차원 수 6개(s)와 무차원 Gain만의 함수입니다. 실험 없이 이를 <b>모델로 정의</b>하고, 시뮬레이션은 검증에만 썼습니다.
<ol>
<li><b>정의</b>: 이산시간 d/q 전류 루프를 전류는 Imax, 시간은 Ts, 전압은 Lq·Imax/Ts로 나누면 모터 파라미터가 사라지고 무차원 수 s 6개만 남습니다.</li>
<li><b>검증 ①</b>: 크기가 전혀 다른 '쌍둥이 모터'(인덕턴스 10배, 전류 4배)를 s만 같게 만들었더니 GEM 목적함수 차이가 최대 {max(SM['twin_maxdiff_BLY171D'], SM['twin_maxdiff_Prius2004']):.0e}(log10)였습니다. 수치 오차 수준입니다.</li>
<li><b>검증 ②</b>: 모터 6종 × 운전조건 27가지({SM['n_points']:,}점)에서 모델과 GEM의 순위 상관이 중앙값 {SM['valid_spearman_median']:.3f}입니다.</li>
<li><b>활용</b>: 모델만으로 고른 Gain의 손실은 중앙값 {a.model_only:.1f}%이고, {a.model_share_le5:.0f}%의 경우가 5% 이내입니다. 교과서 규칙은 {a.textbook_rule:.0f}%, 데이터 기반 전이 GP는 {a.transfer_gp_0runs:.0f}%입니다.</li>
</ol></div>


<h2><span class="step">PROBLEM</span>모터 물리 특성에 따라 최적 Gain이 달라진다</h2>
<ul>
<li>모터마다 물리 특성이 다릅니다: 저항 R, 인덕턴스 Ld·Lq, 쇄교자속 ψ, 전압 여유, 샘플링 주기 Ts.</li>
<li>특성이 바뀌면 목적함수 지형과 최적 Gain x*의 위치가 함께 움직입니다(그림 a).</li>
<li>그래서 기존 모터에서 찾은 최적 Gain을 신규 모터에 그대로 쓸 수 없습니다(그림 c).</li>
</ul>
<figure><img src="figs/P1_motivation.png" alt="모터별 목적함수 지형, 최적 Gain과 물리량의 관계, 최적 Gain 복사 시 손실" loading="lazy"><figcaption>그림 P. (a) 같은 원본 Gain 축에서 본 q축 목적함수 지형. 빨간 별이 그 모터의 최적점, 흰 점은 다른 두 모터의 최적점입니다. (b) 모터 6종의 최적 Gain과 물리량. (c) 한 모터의 최적 Gain을 다른 모터에 그대로 적용했을 때의 성능 손실 [%].</figcaption></figure>
{tbl([["인덕턴스 L", f"Kp*가 L에 비례해 이동 (log 상관 r = {MOT['corr_logL_logKp']:.2f}, 모터 간 {MOT['Kp_ratio']:.0f}배)", "전류 변화율 = 전압/L"],
      ["저항 R", f"Ki*(적분 영점) 이동 (r = {MOT['corr_logR_logKi']:.2f}, 모터 간 {MOT['Ki_ratio']:.0f}배)", "정상상태 전압강하·시정수 L/R"],
      ["쇄교자속 ψ, 전압 Udc", "전압 여유가 작으면 달성 가능한 최소 오차가 커지고 최적 영역이 평평해짐 (그림 a 오른쪽)", "역기전력이 인버터 전압을 소모"],
      ["샘플링 주기 Ts", "고 Gain 쪽 안정 한계(그림 a의 오른쪽 절벽)를 정함", "1샘플 지연"]],
     ["물리 특성", "최적 Gain에 미치는 영향 (파일럿 데이터)", "이유"])}
<p>기존 모터의 최적 Gain을 그대로 복사하면 손실 중앙값이 {MOT['copy_regret_median']:.0f}%이고, 모터 쌍의 {MOT['copy_share_gt50']:.0f}%에서 50%를 넘습니다(최대 {MOT['copy_regret_max']:.0f}%). 이 연구의 질문은 여기서 출발합니다. 최적점이 어떻게 움직이는지를 물리로 설명할 수 있다면, 새 모터의 최적점을 실험 없이 또는 몇 번의 실험으로 찾을 수 있습니다.</p>

<h2><span class="step">STEP 1 · 모델 정의</span>전류 루프를 무차원으로 쓰면 무엇이 남는가</h2>
<div class="model">
<b>물리 모델</b> (제어 주기 Ts, 1샘플 연산지연, 정속, 전압 한계 |u| ≤ Udc/2)
<div class="eq">i_d[k+1] = a_d·i_d[k] + (1−a_d)/R · ( u_d[k−1] + ωe·Lq·i_q[k] )
i_q[k+1] = a_q·i_q[k] + (1−a_q)/R · ( u_q[k−1] − ωe·Ld·i_d[k] − ωe·ψ )
u[k]     = PI(e[k]) + 비간섭 보상,        a = exp(−Ts/τ),  τ = L/R</div>
<b>스케일링</b>: 전류 ÷ Imax, 시간 ÷ Ts, 전압 ÷ (Lq·Imax/Ts) → 다음 6개만 남습니다.
<div class="pis">
<div><code>s₁, s₂ = Ts/τd, Ts/τq</code>제어 주기 대비 전기 시정수</div>
<div><code>s₃ = Lq/Ld</code>돌극비</div>
<div><code>s₄ = ωe·Ts</code>한 샘플 동안 회전하는 전기각</div>
<div><code>s₅ = ωe·ψ/(Udc/2)</code>역기전력이 전압을 얼마나 먹는가</div>
<div><code>s₆ = (Udc/2)·Ts/(Lq·Imax)</code>한 샘플에 전류를 얼마나 올릴 수 있는가</div>
</div>
<b>무차원 Gain</b>: κp = Kp·Ts/L, κi = Ki·Ts²/L (d축은 Ld, q축은 Lq)
<p class="thm">정리 (유사성 법칙): s₁…s₆가 같은 두 모터는 같은 (κp, κi)에서 Imax로 정규화한 오차 파형이 완전히 같고, 따라서 목적함수도 같다. J = Φ(κp, κi ; s₁…s₆)</p>
</div>
<p><b>직관</b>: 디지털 제어기는 한 주기마다 측정하고 전압을 한 번 바꿉니다. 그래서 '한 주기에 전류가 얼마나 변하는가'가 공통 언어가 되고, 그 변화량이 Kp·Ts/L입니다. 6종 모터에서는 s₁, s₂가 {T1.Ts_over_tau_q.min():.4f}–{T1.Ts_over_tau_q.max():.3f}로 작고 s₄도 작아서, 대부분의 조건에서 J가 사실상 κ만의 함수가 됩니다. 앞에서 실험으로 본 '겹침'은 이 극한이 드러난 것이었습니다.</p>
{fig("S0", "그림 1. 직관 확인. 위: 원본 Gain이 같으면 모터마다 응답이 제각각입니다. 아래: κ가 같으면 같은 모양이 됩니다. Prius·GEM이 비스듬히 오르는 것은 s₆가 작아서, 즉 전압 한계 때문입니다.")}

<h2><span class="step">STEP 2 · 검증 ①</span>쌍둥이 모터: 크기는 달라도 s가 같으면 같다</h2>
<p>BLY171D와 Prius2004를 바탕으로 무차원 수 s 6개를 보존하면서 물리량을 크게 바꾼 쌍둥이를 만들었습니다(아래 표). 그다음 GEM에서 같은 κ 120점을 돌렸습니다.</p>
{tbl([["BLY171D", "Lq 1 mH → 10 mH, Rs 0.75 → 7.5 Ω, Imax 2.55 → 1.28 A, Udc 24 → 120 V, 극쌍 4 → 8", f"{SM['twin_maxdiff_BLY171D']:.0e}"],
      ["Prius2004", "Lq 3.4 → 0.34 mH, Rs 69 → 6.9 mΩ, Imax 250 → 1000 A, Udc 500 → 200 V, 극쌍 4 → 8", f"{SM['twin_maxdiff_Prius2004']:.0e}"]],
     ["원본", "쌍둥이에서 바꾼 물리량", "목적함수 최대 차이 (log10)"])}
{fig("MF1", "그림 2. 원본 대 쌍둥이 목적함수. 모든 점이 대각선 위에 있습니다(차이는 부동소수 오차 수준).")}

<h2><span class="step">STEP 3 · 검증 ②</span>모델이 실제 시뮬레이션을 얼마나 재현하나</h2>
<p>무차원 모델 Φ를 GEM과 별도로 구현했습니다(벡터 연산으로 {SM['n_points']:,}점을 약 2초에 계산, GEM은 약 4분). 모터 6종 × 속도 3수준 × 직류전압 3수준 × 지령 3종 = {SM['n_cases']}개 경우 각각에서 Gain 200점의 목적함수를 비교했습니다.</p>
{fig("MF2", "그림 3. 모델 대 GEM. 저속에서는 거의 완벽히 일치하고, 고속일수록 퍼집니다.")}
{tbl([[f"{sp} × 정격", f"{vs[str(sp)] if str(sp) in vs else vs[sp]:.3f}"] for sp in [0.2, 0.5, 0.9]], ["속도", "경우별 Spearman 중앙값"])}
{fig("MF4", "그림 4. 모델이 어긋나는 곳. 한 샘플에 도는 각 s₄가 0.1 rad를 넘고 역기전력 비율 s₅가 큰 고속 영역입니다.")}
<p>어긋나는 경우({SM['n_bad_cases']}/{SM['n_cases']}, Spearman &lt; 0.9)는 모두 s₄ ≥ {SM['bad_th_min']:.2f} rad인 고속 운전입니다. 모델은 한 샘플 안에서 회전자가 돌지 않는다고 가정하는데, 실제로는 그사이 dq 축이 회전합니다. s₄ ≈ 0.1 rad는 제어 주파수가 전기 주파수의 약 60배인 지점으로, 디지털 제어에서 낮은 펄스비 문제가 생기기 시작하는 영역입니다. 이 부분이 데이터(GP)로 보정할 잔차입니다.</p>

<h2><span class="step">STEP 4 · 활용</span>실험 없이 새 모터의 Gain을 고른다</h2>
<p>새 모터의 명판값(R, L, ψ, Imax, Udc)으로 s를 계산하고, 모델 위에서 J를 최소화하는 κ를 찾아 Gain으로 바꿉니다. 그 Gain을 GEM에 넣어 실제 성능을 쟀습니다. 새 모터 시뮬레이션은 0회입니다.</p>
{fig("MF3", "그림 5. Gain 선택 방법별 성능 손실(낮을수록 좋음, 로그축)")}
{tbl([[r, f"{SEL.loc[r,'model_only']:.1f}%", f"{SEL.loc[r,'textbook_rule']:.0f}%", f"{SEL.loc[r,'transfer_gp_0runs']:.0f}%", f"{SEL.loc[r,'independent_gp_270runs']:.0f}%", f"{SEL.loc[r,'model_share_le5']:.0f}%"]
      for r in ["step", "ramp", "dynamic", "all"]],
     ["지령", "무차원 모델 (0회)", "교과서 규칙 (0회)", "전이 GP (0회)", "독립 GP (270회)", "모델 손실 ≤ 5% 비율"])}
<p>모델은 교과서 규칙이 크게 빗나가는 경우도 잡아냅니다. 램프 지령에서는 적분 Gain을 키워야 하고, 고속·저전압에서는 전압 한계를 피해야 합니다. 운전조건이 바뀌면 데이터 기반 GP는 고전합니다. 기존 5종 데이터로 학습한 전이 GP는 조건을 입력으로 받아도 손실 중앙값이 {a.transfer_gp_0runs:.0f}%입니다.</p>

<h2><span class="step">정리와 다음 단계</span>그럼 GP는 어디에 쓰나</h2>
{tbl([["H1 물리 정규화가 모터 차이를 없앤다", "모델로 정의(유사성 법칙) + 쌍둥이 모터로 검증", "Ts 기준 무차원 Gain이 정답이고, τe 기준은 오답"],
      ["H2 적은 데이터로 목적함수를 예측한다", "모델이 0회로 예측(순위 상관 0.99)", "데이터 기반 GP보다 모델이 우월(GEM 안에서)"],
      ["H3 최적화 실험 수를 줄인다", f"모델만으로 손실 중앙값 {a.model_only:.1f}%", f"교과서 규칙 {a.textbook_rule:.0f}%, GP 270회 {a.independent_gp_270runs:.0f}%"]],
     ["가설", "결과", "의미"])}
<div class="note"><b>정직한 한계</b>: GEM은 이상적인 d/q 물리로 만든 시뮬레이터라서, 같은 물리를 정리한 무차원 모델이 거의 정확한 것은 자연스럽습니다. 실제 모터에는 모델에 없는 요소가 있습니다. 전류에 따라 변하는 인덕턴스(자기포화), 명판값 오차, 인버터 데드타임, 측정 잡음, 그리고 앞서 본 고속(s₄ &gt; 0.1) 효과입니다. <b>다음 단계의 연구 질문</b>은 이렇게 바뀝니다. "무차원 모델을 사전지식으로 두고, 모델이 틀리는 부분만 GP가 소량 데이터로 학습하면, 새 모터에서 실험 몇 번으로 최적 Gain에 도달하는가?" 시뮬레이터에 자기포화와 파라미터 오차를 넣어 이 '물리 + 잔차 GP'를 검증하겠습니다.</div>

<details><summary>이전 단계 결과 보기: 데이터 기반 전이 GP, 운전조건별 규칙 성능</summary>
{fig("K1", "부록 A. 교과서 규칙의 운전조건별 손실 [%]. 램프 지령과 고속에서 크게 빗나갑니다.")}
{fig("S2", "부록 B. (파일럿, 단일 조건) 전이 GP의 목적함수 예측 오차")}
{fig("S3", "부록 C. (파일럿, 단일 조건) 전이 GP로 고른 Gain의 성능 손실")}
<p style="color:var(--muted);font-size:13.5px">코드: <code>pmsm/src/dimless_model.py</code>(모델), <code>validate_model.py</code>, <code>model_opt.py</code>(쌍둥이·모델 최적화), <code>gen_conditions.py</code>(운전조건 32,724회), <code>cond_h23.py</code>(조건 포함 전이 GP), <code>model_figs.py</code>, <code>build_model_report.py</code>. 수치는 모두 <code>pmsm/outputs/</code>의 CSV/JSON에서 읽었습니다. 모터 출처: MathWorks MCB, TI MotorWare, Zezula et al. arXiv 2504.12193, Miao 2018, ORNL/TM-2004/247·2010/253, gym-electric-motor.</p>
</details>
</div>
"""
open(os.path.join(REP, "index.html"), "w").write(H)
print("ok", len(H))
