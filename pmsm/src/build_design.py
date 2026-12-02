"""Research-design page (Korean). Evidence numbers are read from outputs/*.json and CSVs.
Usage: python -I src/build_design.py <outputs_dir> <design_dir>"""
import sys, os, json
import pandas as pd

OUT, DST = sys.argv[1], sys.argv[2]
os.makedirs(os.path.join(DST, "figs"), exist_ok=True)
import shutil; shutil.copy(os.path.join(OUT, "figs_motivation", "P1_motivation.png"), os.path.join(DST, "figs", "P1_motivation.png"))
J = lambda n: json.load(open(os.path.join(OUT, n)))
MOT = json.load(open(os.path.join(OUT, "summary_motivation.json")))
SM, S23 = J("summary_model.json"), J("summary_h23.json")
SEL = pd.read_csv(os.path.join(OUT, "tables_model", "zero_data_selection_summary.csv")).set_index("reference").loc["all"]
twin = max(SM["twin_maxdiff_BLY171D"], SM["twin_maxdiff_Prius2004"])


def tbl(rows, head, cls=""):
    h = f"<div class='tw'><table class='{cls}'><thead><tr>" + "".join(f"<th>{c}</th>" for c in head) + "</tr></thead><tbody>"
    for r in rows:
        h += "<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>"
    return h + "</tbody></table></div>"


SVG = """
<svg viewBox="0 0 860 330" role="img" aria-label="연구 프레임워크: 기존 모터 데이터에서 유사성 법칙과 전이 GP를 거쳐 신규 모터 few-shot 보정과 최적화로 이어지는 흐름">
 <defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="var(--ink2)"/></marker></defs>
 <g font-family="var(--f-body)" font-size="13">
  <g>
   <rect x="10" y="40" width="150" height="38" rx="6" fill="var(--surface)" stroke="var(--line)"/><text x="85" y="64" text-anchor="middle" fill="var(--ink)">Motor A … E</text>
   <rect x="10" y="88" width="150" height="38" rx="6" fill="var(--surface)" stroke="var(--line)"/><text x="85" y="112" text-anchor="middle" fill="var(--ink)">기존 실험 데이터 𝒟ₛ</text>
   <rect x="10" y="136" width="150" height="38" rx="6" fill="var(--surface)" stroke="var(--line)"/><text x="85" y="160" text-anchor="middle" fill="var(--ink)">명판값 θ, 운전조건 c</text>
  </g>
  <rect x="200" y="30" width="190" height="150" rx="8" fill="var(--soft)" stroke="var(--accent)"/>
  <text x="295" y="56" text-anchor="middle" font-weight="700" fill="var(--accent)">⓪ 유사성 법칙</text>
  <text x="295" y="80" text-anchor="middle" fill="var(--ink)">x → κ = (Kp·Ts/L, Ki·Ts²/L)</text>
  <text x="295" y="102" text-anchor="middle" fill="var(--ink)">(θ, c) → s₁…s₆</text>
  <text x="295" y="124" text-anchor="middle" fill="var(--ink)">물리 사전모델 Φ(κ; s)</text>
  <text x="295" y="160" text-anchor="middle" fill="var(--ink2)" font-size="12">공통 좌표 + 사전지식</text>
  <rect x="430" y="30" width="200" height="150" rx="8" fill="var(--surface)" stroke="var(--ink2)"/>
  <text x="530" y="56" text-anchor="middle" font-weight="700" fill="var(--ink)">① Transferable GP</text>
  <text x="530" y="82" text-anchor="middle" fill="var(--ink)">F̂(κ, s) = Φ + g(κ, s)</text>
  <text x="530" y="106" text-anchor="middle" fill="var(--ink2)" font-size="12">모터 간 공통 구조</text>
  <text x="530" y="140" text-anchor="middle" fill="var(--ink)">Zero-shot  f̂_D⁽⁰⁾</text>
  <rect x="670" y="30" width="180" height="150" rx="8" fill="var(--surface)" stroke="var(--ink2)"/>
  <text x="760" y="56" text-anchor="middle" font-weight="700" fill="var(--ink)">② Few-shot 보정</text>
  <text x="760" y="82" text-anchor="middle" fill="var(--ink)">f̂_D⁽ⁿ⁾ = f̂_D⁽⁰⁾ + δ̂_D</text>
  <text x="760" y="106" text-anchor="middle" fill="var(--ink2)" font-size="12">n = 5, 10, 20 실험</text>
  <text x="760" y="140" text-anchor="middle" fill="var(--ink2)" font-size="12">모델 최적점 주변 + 위험 조건</text>
  <rect x="430" y="230" width="200" height="70" rx="8" fill="var(--surface)" stroke="var(--ink2)"/>
  <text x="530" y="258" text-anchor="middle" font-weight="700" fill="var(--ink)">③ Control Optimization</text>
  <text x="530" y="282" text-anchor="middle" fill="var(--ink)">x*_D = argmin f̂_D⁽ⁿ⁾(x)</text>
  <rect x="670" y="230" width="180" height="70" rx="8" fill="var(--soft)" stroke="var(--accent)"/>
  <text x="760" y="258" text-anchor="middle" font-weight="700" fill="var(--accent)">평가</text>
  <text x="760" y="282" text-anchor="middle" fill="var(--ink)">Regret · N@5% · 비용 절감</text>
  <path d="M160 107 L196 107" stroke="var(--ink2)" stroke-width="1.6" fill="none" marker-end="url(#ar)"/>
  <path d="M390 105 L426 105" stroke="var(--ink2)" stroke-width="1.6" fill="none" marker-end="url(#ar)"/>
  <path d="M630 105 L666 105" stroke="var(--ink2)" stroke-width="1.6" fill="none" marker-end="url(#ar)"/>
  <path d="M760 180 L760 205 L530 205 L530 226" stroke="var(--ink2)" stroke-width="1.6" fill="none" marker-end="url(#ar)"/>
  <path d="M630 265 L666 265" stroke="var(--ink2)" stroke-width="1.6" fill="none" marker-end="url(#ar)"/>
  <rect x="10" y="230" width="380" height="70" rx="8" fill="var(--warnsoft)" stroke="var(--warn)"/>
  <text x="200" y="256" text-anchor="middle" font-weight="700" fill="var(--warn)">신규 Motor D (진짜 플랜트)</text>
  <text x="200" y="280" text-anchor="middle" fill="var(--ink)">자기포화 · 명판 오차 · 데드타임 · 잡음 · 고속</text>
  <path d="M390 265 L426 265" stroke="var(--warn)" stroke-width="1.6" stroke-dasharray="4 3" fill="none" marker-end="url(#ar)"/>
  <text x="408" y="252" text-anchor="middle" fill="var(--warn)" font-size="11">실험</text>
 </g>
</svg>"""

H = f"""<title>PMSM 전이 최적화 연구 설계</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+KR:wght@400;500;700&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>
/* Layout: single reading column with one framework diagram; tables carry the design decisions */
:root {{ --bg:#f5f7f8; --surface:#fff; --ink:#17222c; --ink2:#5a6673; --line:#dbe1e6; --accent:#1f5aa6; --soft:#e7eef8; --warn:#a5520c; --warnsoft:#fbf0e4; --good:#2a7d5f; --goodsoft:#e5f3ed;
  --f-body:"IBM Plex Sans KR", system-ui, -apple-system, "Apple SD Gothic Neo", sans-serif; --f-mono:"IBM Plex Mono", ui-monospace, Menlo, monospace; }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{ --bg:#10161c; --surface:#172029; --ink:#e3e9ef; --ink2:#9ba8b5; --line:#2a3541; --accent:#86b4ee; --soft:#1b2a3b; --warn:#f0a35e; --warnsoft:#33251a; --good:#6fcfa5; --goodsoft:#15291f; color-scheme:dark; }} }}
:root[data-theme="dark"] {{ --bg:#10161c; --surface:#172029; --ink:#e3e9ef; --ink2:#9ba8b5; --line:#2a3541; --accent:#86b4ee; --soft:#1b2a3b; --warn:#f0a35e; --warnsoft:#33251a; --good:#6fcfa5; --goodsoft:#15291f; color-scheme:dark; }}
body {{ background:var(--bg); color:var(--ink); font-family:var(--f-body); font-size:15.5px; line-height:1.75; }}
.wrap {{ max-width:880px; margin:0 auto; padding-block:40px 80px; padding-left:max(16px, env(safe-area-inset-left, 0px)); padding-right:max(16px, env(safe-area-inset-right, 0px)); }}
.eyebrow {{ font-family:var(--f-mono); font-size:12px; letter-spacing:.08em; color:var(--ink2); text-transform:uppercase; }}
h1 {{ font-size:26px; line-height:1.4; margin:.3em 0 .2em; text-wrap:balance; }}
.en {{ color:var(--ink2); font-size:15px; margin:0 0 18px; }}
h2 {{ font-size:20px; margin:48px 0 10px; text-wrap:balance; }}
h2 small {{ display:block; font-family:var(--f-mono); font-size:12.5px; color:var(--accent); letter-spacing:.06em; font-weight:500; }}
h3 {{ font-size:16px; margin:24px 0 6px; }}
p, li {{ max-width:70ch; }}
.id {{ background:var(--surface); border:1px solid var(--accent); border-radius:10px; padding:14px 18px; margin:16px 0; }}
.diagram {{ overflow-x:auto; background:var(--surface); border:1px solid var(--line); border-radius:8px; padding:10px; margin:14px 0; }}
.diagram svg {{ display:block; min-width:640px; width:100%; height:auto; }}
figure {{ margin:16px 0; }} figure img {{ display:block; width:100%; max-width:100%; background:#fff; border:1px solid var(--line); border-radius:6px; padding:6px; box-sizing:border-box; }} figcaption {{ font-size:13px; color:var(--ink2); margin-top:6px; }}
.tw {{ overflow-x:auto; border:1px solid var(--line); border-radius:6px; background:var(--surface); margin:12px 0 18px; }}
table {{ border-collapse:collapse; width:100%; font-size:13.5px; }}
th, td {{ padding:7px 12px; border-bottom:1px solid var(--line); text-align:left; vertical-align:top; }}
th {{ background:var(--soft); font-weight:500; white-space:nowrap; }}
tbody tr:last-child td {{ border-bottom:0; }}
td code, p code, li code {{ font-family:var(--f-mono); font-size:12.5px; }}
.eq {{ font-family:var(--f-mono); font-size:13.5px; white-space:pre; overflow-x:auto; background:var(--surface); border:1px solid var(--line); border-radius:6px; padding:10px 14px; margin:8px 0; line-height:1.65; }}
.pill {{ display:inline-block; font-family:var(--f-mono); font-size:11.5px; border-radius:99px; padding:0 8px; white-space:nowrap; }}
.p-done {{ background:var(--goodsoft); color:var(--good); }} .p-next {{ background:var(--soft); color:var(--accent); }} .p-prop {{ background:var(--warnsoft); color:var(--warn); }}
.note {{ background:var(--warnsoft); border-radius:8px; padding:12px 16px; margin:14px 0; font-size:14.5px; }}
.rec {{ border-left:3px solid var(--accent); padding:2px 0 2px 14px; margin:12px 0; }}
ol.steps li {{ margin:4px 0; }}
</style>
<div class="wrap">
<div class="eyebrow">MDS Capstone · Research design · v1 · 2026-11-30</div>
<h1>물리 기반 전이 Gaussian Process와 Few-shot Adaptation을 활용한 이종 PMSM의 제어변수 최적화</h1>
<p class="en">Data-Efficient PMSM Current-Control Optimization via Similarity-Law-Informed Transferable Gaussian Processes and Few-Shot Adaptation</p>

<div class="id"><b>연구의 정체성</b>: 데이터 효율적 최적화입니다. 목적함수 일반화(①)는 수단이고, 목표는 <b>신규 모터에서 실험 몇 번으로 최적 PI Gain에 도달하는가</b>입니다. 일반화와 적응을 분리해, 기존 모터에서 배운 공통 구조와 신규 모터의 차이를 따로 다룹니다.</div>


<h2><small>PROBLEM</small>모터 물리 특성에 따라 최적 Gain이 달라진다</h2>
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

<h2><small>FRAMEWORK</small>전체 구조</h2>
<div class="diagram">{SVG}</div>
<p>⓪은 이미 확보한 결과입니다. Gain을 κ로, 모터·운전조건을 무차원 수 s 6개로 바꾸면 이상적인 물리에서는 목적함수가 모터와 무관해집니다. ①은 s를 입력으로 받아 모터 간 공통 구조를 학습하고, ②는 신규 모터의 실제 플랜트가 이상 물리와 다른 부분(δ_D)을 소량 실험으로 보정합니다. ③은 보정된 목적함수에서 Gain을 고릅니다.</p>

<h2><small>WHY</small>왜 '모델이 틀리는 플랜트'에서 검증해야 하나</h2>
<p>지금까지의 결과(이상적인 GEM 시뮬레이터)는 이렇습니다.</p>
{tbl([["쌍둥이 모터 (s 동일, 물리량 10배 차이)", f"목적함수 최대 차이 {twin:.0e} (log10)", "유사성 법칙이 정확히 성립"],
      ["무차원 모델 Φ 대 GEM, 6종 × 27조건", f"순위 상관 중앙값 {SM['valid_spearman_median']:.3f}", f"고속(s₄ ≥ {SM['bad_th_min']:.2f} rad)에서만 어긋남"],
      ["Φ만으로 Gain 선택 (실험 0회)", f"손실 중앙값 {SEL.model_only:.1f}%, 5% 이내 {SEL.model_share_le5:.0f}%", f"교과서 규칙 {SEL.textbook_rule:.0f}%, 독립 GP(270회) {SEL.independent_gp_270runs:.0f}%"]],
     ["실험", "결과", "의미"])}
<div class="note">GEM은 Φ와 같은 이상적인 물리로 만들어졌기 때문에, GEM 안에서는 few-shot이 할 일이 거의 없습니다. 따라서 ②의 가치를 보이려면 <b>Φ가 모르는 요소가 있는 '진짜 플랜트'</b>를 만들어야 합니다. 실제 모터 개발에서 calibration 실험이 필요한 이유도 같습니다. 명판값과 이상 모델이 실제 거동을 다 설명하지 못하기 때문입니다.</div>
{tbl([["자기포화", "Lq(iq) = Lq₀ / (1 + k_q·(iq/Imax)²), Ld도 같은 형태 (k = 0.2–0.6, 모터별)", "IPMSM은 정격 전류에서 Lq가 크게 감소 (Prius 2004 FEA 플럭스맵, Miao 2018)", "κ와 s₆의 실효값이 전류에 따라 변함"],
      ["명판값 오차", "엔지니어가 아는 R, L, ψ에 ±20% 오차 → Φ는 틀린 s로 계산", "제조 편차, 온도에 따른 R 변화", "Φ의 최적점이 체계적으로 빗나감"],
      ["인버터 데드타임", "전압 오차 ΔU = Udc·t_d·f_sw·sign(i), t_d = 1–3 µs", "실제 인버터의 비선형성", "저전류에서 오차 증가"],
      ["측정 잡음", "전류 센서 잡음 σ = 0.5% Imax", "ADC 양자화와 센서 잡음", "고 Gain에서 잡음 증폭"],
      ["고속 효과", "s₄ = ωe·Ts > 0.1 rad (이미 GEM에 있음)", "낮은 펄스비", "Φ가 무시한 샘플 내 회전"]],
     ["불일치 요소", "구현", "근거", "Φ에 미치는 영향"])}
<p class="rec">구현: GEM PMSM 클래스를 상속해 전류 의존 인덕턴스를 넣고, 제어기 쪽에 데드타임 전압과 측정 잡음을 넣습니다. 모터마다 불일치 강도를 무작위로 정해 "같은 명판, 다른 실제 모터"를 만듭니다.</p>

<h2><small>Q1</small>Transferable GP Surrogate 학습 구조</h2>
<h3>입력과 출력</h3>
{tbl([["x", "log κ = log (Kp·Ts/L, Ki·Ts²/L)", "축별 2개. 유사성 법칙이 정한 공통 좌표"],
      ["θ (모터)", "log Ts/τd, log Ts/τq, Lq/Ld", "명판값으로 계산 (오차 포함)"],
      ["c (운전조건)", "s₄ = ωe·Ts, s₅ = ωe·ψ/(Udc/2), s₆ = (Udc/2)·Ts/(Lq·Imax), 지령 종류", "s₅와 s₆는 모터와 조건이 섞인 무차원 수"],
      ["y", "GP-d: log IAE_d, GP-q: log IAE_q", "d/q 분리 (Sobol: 반대 축 영향 ≤ 0.03). 최종 목적함수 F = max(IAE_d, IAE_q)"]],
     ["기호", "정의", "비고"])}
<h3>비교할 전이 구조</h3>
{tbl([["S0 Independent GP", "f_D ~ GP(0, k_x)", "불가", "기준선: 신규 모터 데이터만 사용"],
      ["S1 Mean Function Transfer", "f_D = m(κ, s) + δ_D(κ),  δ_D ~ GP(0, k_δ)", "가능", "m = 소스 GP 평균(S1a) 또는 Φ(S1b)"],
      ["S2 Multi-task GP (ICM)", "k((κ,t),(κ′,t′)) = B[t,t′]·k_x(κ,κ′)", "불가", "B의 신규 모터 행을 few-shot으로 추정"],
      ["S3 Hierarchical GP", "소스 GP 사후평균 → 타깃 GP 사전평균 (Tighineanu et al., AISTATS 2022)", "가능", "파일럿에서 구현한 방식"],
      ["S4 Physics Task-Kernel GP (제안)", "평균 = Φ(κ; s),  k = k_x(κ,κ′)·k_s(s,s′) + 1[t=t′]·k_δ(κ,κ′)", "가능", "s 거리로 모터 유사도를 연속 정의 → 처음 보는 모터에도 일반화"]],
     ["구조", "식", "Zero-shot", "역할"])}
<p>각 구조를 <b>좌표 3종(원본 Gain / τe 정규화 / Ts 정규화 κ)</b>과 교차해 비교합니다. 이렇게 해서 '물리 정규화 전후 전이 성능 차이'를 직접 보입니다. 단, S4는 κ와 s를 전제로 하므로 Ts 정규화에서만 정의됩니다.</p>
<h3>학습 절차</h3>
<ol class="steps">
<li>소스 모터 5종 × 운전조건 데이터를 모읍니다. 3천 점이 넘으면 sparse GP(inducing point 500개)를 씁니다.</li>
<li>공통 부분 g와 s 커널의 하이퍼파라미터를 주변우도로 학습하고, 모델 선택은 모터 하나씩 빼는 교차검증으로 합니다.</li>
<li>신규 모터: 명판값으로 s를 계산해 zero-shot f̂_D⁽⁰⁾를 만듭니다.</li>
<li>few-shot n점으로 δ_D를 보정합니다. 소스에서 정한 하이퍼파라미터는 고정하고 δ의 진폭과 길이척도 2개만 맞춥니다. n = 5에서도 안정적입니다.</li>
</ol>

<h2><small>Q2</small>Few-shot 실험점 선정 기준</h2>
<p>파일럿에서 무작위 few-shot 점은 GP가 고르는 최적점을 거의 바꾸지 못했습니다. 최적화에 필요한 것은 전체 함수가 아니라 <b>최적점 근처의 정확도</b>입니다. 그래서 선정 기준을 세 가지로 둡니다.</p>
{tbl([["① 유용성", "zero-shot 최적점 x₀ 주변 (±0.3 decade in κ)", "regret은 최적점 근처 오차로 정해짐"],
      ["② 안전성", "f̂_D⁽⁰⁾가 발산·큰 진동을 예측하는 Gain 제외", "실제 시험대에서 과전류·소손 방지"],
      ["③ 정보성", "Φ의 신뢰도가 낮은 조건 우선 (s₄ 큼, s₅ → 1, s₆ 작음)", "모델이 틀리는 곳에 실험을 씀"]],
     ["기준", "구현", "이유"])}
{tbl([["R  무작위", "κ 상자에서 무작위", "기준선"],
      ["L  LHS", "κ 상자에서 공간 채움", "일반적인 실험계획"],
      ["P  모델 최적점 중심 (권장)", "n/2: x₀ 주변 LHS, n/2: 안전 영역 전체 LHS", "①+②"],
      ["PC 모델 중심 + 위험 조건", "P와 같고, 운전조건은 Φ 신뢰도가 낮은 순으로 배정", "①+②+③"],
      ["(선택) 순차 vs 일괄", "한 점씩 갱신(BO형) 대 한 번에 n점", "시험대 세션 운영 방식 반영"]],
     ["전략", "방법", "비고"])}
<p class="rec">권장: <b>PC 전략</b>입니다. 시험대에서는 실험을 한 세션에 몰아서 하는 경우가 많으므로 일괄 방식을 기본으로 하고, 순차 방식은 추가 비교로만 둡니다. 복잡한 획득함수는 연구 범위에서 제외합니다.</p>

<h2><small>EVALUATION</small>실험 설계와 평가 지표</h2>
{tbl([["모터", "문헌 6종 (57 W 서보 ~ Prius 2004) + 모터별 불일치 강도 무작위 3세트 → 18개 '실제 모터'"],
      ["운전조건", "속도 {{0.2, 0.5, 0.9}} × 정격, Udc {{0.8, 1.0, 1.2}} × 공칭, 지령 {{step, ramp, dynamic}}"],
      ["검증", "Leave-One-Motor-Out (명판이 같은 쌍둥이는 학습과 평가에 함께 넣지 않음)"],
      ["few-shot", "n ∈ {{0, 5, 10, 20, 50, 100}}, 반복 10회"],
      ["최적화", "모든 구조에 같은 최적화기와 같은 예산 (후보 4,000점 + 국소 탐색)"],
      ["기준해", "진짜 플랜트에서 충분히 탐색한 고품질 해 (전역 최적이라고 주장하지 않음)"]],
     ["항목", "설정"])}
{tbl([["예측", "log 목적함수 RMSE, Spearman", "H2"],
      ["의사결정", "Regret = F(x̂)/F(x_ref) − 1", "H3"],
      ["데이터 효율", "<b>N@5%</b> = 중앙값 regret ≤ 5%에 도달하는 최소 n", "H3"],
      ["비용 절감", "1 − N@5%(제안) / N@5%(Independent GP)", "H3 (예: 100회 → 20회면 80%)"],
      ["안전", "발산·과전류 실험 비율", "H4"]],
     ["지표", "정의", "가설"])}
{tbl([["Rule", "교과서 규칙 Kp = L/(3Ts), Ki = Kp·R/L", "0"],
      ["Φ-only", "무차원 모델만 (명판값 사용)", "0"],
      ["Copy", "기존 모터의 최적 Gain을 κ 좌표로 복사", "0"],
      ["S0 ~ S4", "위 전이 구조 + few-shot", "0 ~ 100"]],
     ["비교군", "방법", "신규 모터 실험 수"])}

<h2><small>Q3</small>연구 가설과 Novelty</h2>
{tbl([["H1 유사성 법칙", "전류제어 목적함수는 s₁…s₆와 κ만의 함수다", "쌍둥이 모터에서 목적함수 일치, 6종 × 27조건에서 Φ–실측 순위 상관 ≥ 0.95", "<span class='pill p-done'>검증 완료 (이상 플랜트)</span>"],
      ["H2 전이", "s를 입력으로 쓰는 S4는 S2·S3보다 zero/few-shot 예측 오차가 작다", "n ≤ 10에서 RMSE가 S2·S3보다 유의하게 작음 (반복 10회 Wilcoxon)", "<span class='pill p-next'>다음 단계</span>"],
      ["H3 Few-shot 적응", "불일치 플랜트에서 제안 방법은 적은 실험으로 regret 5%에 도달한다", "N@5%(S4+PC) ≤ 10, N@5%(S0) ≥ 50 → 비용 절감 ≥ 80%", "<span class='pill p-next'>다음 단계</span>"],
      ["H4 실험점 선정", "모델 기반 선정(PC)이 무작위·LHS보다 regret을 빨리 줄이고 위험 실험이 적다", "같은 n에서 regret 중앙값과 발산 비율 비교", "<span class='pill p-next'>다음 단계</span>"]],
     ["가설", "내용", "판정 기준", "상태"])}
{tbl([["Physics-based Normalization", "디지털 전류제어 목적함수의 <b>이산시간 유사성 법칙</b>(무차원 수 s 6개). 전이 좌표를 실험이 아닌 식으로 정의하고 쌍둥이 모터로 증명", "선행 연구는 per-unit이나 연속시간(τe) 무차원화. 고정 Ts 디지털 제어에서는 τe 기준이 틀린 좌표임을 보임"],
      ["Transferable GP", "Φ를 평균으로, s를 task kernel로 쓰는 전이 GP → 처음 보는 모터에도 zero-shot", "MTGP는 새 task에 데이터가 필요하고, 기존 HGP는 task 간 거리 정보가 없음"],
      ["Few-shot Adaptation", "모델 신뢰도 지도(s₄, s₅, s₆)에 따른 실험점 배치", "일반 few-shot은 무작위나 공간 채움 기반"],
      ["Control Optimization", "regret과 실험 수 중심의 의사결정 평가, 비용 절감률 제시", "대리모델 RMSE 중심 평가와 구분"]],
     ["방법론", "기여", "선행 연구와의 차이"])}
<div class="note">전이 GP와 few-shot 자체는 기존 방법입니다. 차별성은 ① 유사성 법칙으로 정한 좌표와 s 커널, ② 모델 신뢰도에 기반한 실험 배치, ③ 불일치 플랜트에서의 실험 비용 절감 실증에서 나와야 합니다. 데이터 절감 효과는 아직 검증 전인 가설입니다.</div>

<h2><small>PLAN</small>진행 순서</h2>
{tbl([["1", "불일치 플랜트 구현 (자기포화, 명판 오차, 데드타임, 잡음)", "Φ가 틀리는 정도를 무차원 수별로 정량화"],
      ["2", "데이터 생성: 18개 실제 모터 × 27조건 × LHS 200점", "약 9.7만 회 (8코어 약 15분 예상)"],
      ["3", "S0~S4 × 좌표 3종 구현, LOMO zero-shot 평가", "H2"],
      ["4", "few-shot n × 전략 R/L/P/PC, 최적화와 재시뮬레이션", "H3, H4"],
      ["5", "결과 정리: N@5%, 비용 절감률, 모델 신뢰도 지도", "보고서·발표"]],
     ["순서", "작업", "산출물"])}
</div>
"""
open(os.path.join(DST, "index.html"), "w").write(H)
print("ok", len(H))
