"""Short Korean report (core flow only). All numbers are read from CSV/JSON outputs.
Usage: python -I src/build_brief.py <outputs_dir> <report_dir>"""
import sys, os, json, shutil, html
import numpy as np, pandas as pd

OUT, REP = sys.argv[1], sys.argv[2]
fd = os.path.join(REP, "figs"); shutil.rmtree(fd, ignore_errors=True); os.makedirs(fd)
FIGS = {"S0": "figs_simple/S0_same_gain_responses.png", "C1": "figs_core/C1_collapse.png", "S2": "figs_simple/S2_H2.png",
        "S3": "figs_simple/S3_H3.png", "C2": "figs_core/C2_contours.png", "F15": "figs/F15_nonideal_groups.png", "H3T": "figs/H3_regret_by_target.png"}
for k, v in FIGS.items():
    shutil.copy(os.path.join(OUT, v), os.path.join(fd, os.path.basename(v)))
R = lambda p: pd.read_csv(os.path.join(OUT, p))
T1 = R("tables/T1_motors.csv"); SIM = R("tables_core/similarity_summary.csv").set_index("space")
H2 = R("tables/H2_summary.csv"); H3 = R("tables/H3_summary.csv"); BS = R("tables/H3_baselines_summary.csv").set_index("method")
BT = R("tables/H3_baselines_by_target.csv").set_index("method"); S0 = R("tables_simple/S0_responses.csv")
S = json.load(open(os.path.join(OUT, "summary.json"))) | json.load(open(os.path.join(OUT, "summary_h23.json")))
h2 = H2.pivot(index="model", columns="N", values="rmse_logF_mean"); h3 = H3.pivot(index="model", columns="N", values="median")
h3s = H3.pivot(index="model", columns="N", values="share_le10")
RAW, TAU, TS = "Raw gains", "τe-normalised (L/R)", "Ts-normalised (Ts/L)"
fig = lambda k, cap: f'<figure><img src="figs/{os.path.basename(FIGS[k])}" alt="{html.escape(cap)}" loading="lazy"><figcaption>{cap}</figcaption></figure>'


def tbl(rows, head):
    h = "<div class='tw'><table><thead><tr>" + "".join(f"<th>{c}</th>" for c in head) + "</tr></thead><tbody>"
    for r in rows:
        h += "<tr>" + "".join(f"<td class='{'n' if isinstance(c, (int, float, np.floating)) or (isinstance(c, str) and c[:1].isdigit()) else ''}'>{c}</td>" for c in r) + "</tr>"
    return h + "</tbody></table></div>"


s0 = S0.pivot(index="motor", columns="case", values="iae_q")
spread = lambda c: s0[c].max() / s0[c].min()
ind_match = next((n for n in [5, 10, 20, 50] if h3.loc["IND", n] <= h3.loc["TR-M5+Pi", 0]), None)
win_tgts = [t for t in BT.columns if True]
H = f"""<title>이종 PMSM 전류제어 전이</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+KR:wght@400;500;700&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>
/* Layout: one narrow reading column, one figure per finding; ink-blue accent on a cool neutral */
:root {{ --bg:#f6f7f9; --surface:#fff; --ink:#18212b; --muted:#5a6573; --line:#dde2e8; --accent:#1f5aa6; --soft:#e8eff8;
  --warn:#a5520c; --warnsoft:#fbf0e4; --figbg:#fff;
  --f-body:"IBM Plex Sans KR", system-ui, -apple-system, "Apple SD Gothic Neo", sans-serif; --f-mono:"IBM Plex Mono", ui-monospace, Menlo, monospace; }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{ --bg:#11161c; --surface:#171e26; --ink:#e4e9ef; --muted:#9aa6b4; --line:#2a3440; --accent:#86b4ee; --soft:#1c2a3b; --warn:#f0a35e; --warnsoft:#33251a; --figbg:#f4f6f8; color-scheme:dark; }} }}
:root[data-theme="dark"] {{ --bg:#11161c; --surface:#171e26; --ink:#e4e9ef; --muted:#9aa6b4; --line:#2a3440; --accent:#86b4ee; --soft:#1c2a3b; --warn:#f0a35e; --warnsoft:#33251a; --figbg:#f4f6f8; color-scheme:dark; }}
body {{ background:var(--bg); color:var(--ink); font-family:var(--f-body); font-size:15.5px; line-height:1.75; }}
.wrap {{ max-width:820px; margin:0 auto; padding-block:40px 72px; padding-left:max(16px, env(safe-area-inset-left, 0px)); padding-right:max(16px, env(safe-area-inset-right, 0px)); }}
.eyebrow {{ font-family:var(--f-mono); font-size:12px; letter-spacing:.08em; color:var(--muted); text-transform:uppercase; }}
h1 {{ font-size:27px; line-height:1.35; margin:.3em 0 .6em; text-wrap:balance; }}
h2 {{ font-size:20px; margin:52px 0 10px; text-wrap:balance; }}
h2 .step {{ font-family:var(--f-mono); font-size:13px; color:var(--accent); display:block; letter-spacing:.06em; }}
p, li {{ max-width:68ch; }}
.answer {{ background:var(--surface); border:1px solid var(--line); border-radius:10px; padding:16px 20px; margin:20px 0 8px; }}
.answer ol {{ margin:6px 0 0; padding-left:22px; }} .answer li {{ margin:4px 0; }}
.names {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(220px, 1fr)); gap:10px; margin:14px 0; }}
.names div {{ background:var(--surface); border:1px solid var(--line); border-radius:8px; padding:10px 14px; font-size:14px; }}
.names b {{ display:block; }} .names code {{ font-family:var(--f-mono); font-size:12.5px; color:var(--muted); }}
.names .hl {{ border-color:var(--accent); background:var(--soft); }}
figure {{ margin:18px 0; }}
figure img {{ display:block; width:100%; max-width:100%; background:var(--figbg); border:1px solid var(--line); border-radius:6px; padding:6px; box-sizing:border-box; }}
figcaption {{ font-size:13px; color:var(--muted); margin-top:6px; }}
.tw {{ overflow-x:auto; border:1px solid var(--line); border-radius:6px; background:var(--surface); margin:12px 0 18px; }}
table {{ border-collapse:collapse; width:100%; font-size:13.5px; font-variant-numeric:tabular-nums; }}
th, td {{ padding:6px 12px; border-bottom:1px solid var(--line); text-align:left; white-space:nowrap; }}
th {{ background:var(--soft); font-weight:500; }} td.n {{ text-align:right; font-family:var(--f-mono); font-size:13px; }}
tbody tr:last-child td {{ border-bottom:0; }}
.note {{ background:var(--warnsoft); border-radius:8px; padding:12px 16px; margin:16px 0; font-size:14.5px; }}
.take {{ border-left:3px solid var(--accent); padding:2px 0 2px 14px; margin:14px 0; font-weight:500; }}
details {{ margin-top:40px; border-top:1px solid var(--line); padding-top:14px; }} summary {{ cursor:pointer; color:var(--accent); font-weight:500; }}
code {{ font-family:var(--f-mono); font-size:.9em; }}
</style>
<div class="wrap">
<div class="eyebrow">MDS Capstone · Direction B · GEM simulation · 2026-11-30</div>
<h1>새 모터의 전류제어 PI Gain을 기존 모터 데이터로 바로 찾을 수 있을까</h1>

<div class="answer"><b>한 줄 답</b>: 됩니다. 다만 Gain을 <b>샘플링 주기(Ts) 기준으로 정규화</b>해야 합니다.
<ol>
<li><b>정규화 (H1)</b>: Ts 기준으로 바꾸면 크기가 다른 모터 6종의 목적함수가 거의 겹칩니다. 처음 제안한 모터 시정수(τe) 기준은 오히려 더 어긋났습니다.</li>
<li><b>예측 (H2)</b>: 새 모터 실험이 0회여도 목적함수를 꽤 정확히 예측합니다. 새 모터 데이터만으로 학습한 GP는 실험이 {S['H2_ind_N_to_match_prop0']}회 쌓여야 이 정확도를 넘습니다.</li>
<li><b>최적화 (H3)</b>: 새 모터 실험 없이 고른 Gain의 성능 손실이 중앙값 {h3.loc['TR-M5+Pi', 0]:.0f}%입니다. 새 모터 데이터만 쓰는 GP는 {(str(ind_match)+'회 실험이 필요합니다') if ind_match else '50회 실험으로도 이 수준에 못 미칩니다(' + format(h3.loc['IND', 50], '.0f') + '%)'}. 다만 교과서 설계 규칙도 {BS.loc['B2-tech-opt', 'median']:.0f}%로 비슷하게 강합니다.</li>
</ol></div>

<h2><span class="step">STEP 0 · 실험 구성</span>모터 6종, PI Gain 4개, 목적함수 하나</h2>
<p>문헌에서 실제 모터 6종을 가져왔습니다. 57 W 서보(BLY171D)부터 Prius 2004 구동모터까지이고, 전기 시정수 τe = L/R이 {T1.tau_q_ms.min():.1f}–{T1.tau_q_ms.max():.0f} ms로 약 {T1.tau_q_ms.max()/T1.tau_q_ms.min():.0f}배 차이 납니다. 시뮬레이터 GEM에 PI 전류제어기를 붙여 d/q축 Gain 4개(Kp_d, Ki_d, Kp_q, Ki_q)를 바꿔 가며 계단 지령 추종을 평가했습니다. 제어 주기는 Ts = 100 µs로 고정했고, 실제 제어기처럼 1샘플 지연과 전압 한계를 넣었습니다.</p>
<p><b>목적함수 IAE</b>는 지령과 실제 전류의 차이 |e|를 시간 평균하고 최대전류로 나눈 값입니다. 0.01이면 평균적으로 Imax의 1%만큼 어긋났다는 뜻이고, 작을수록 좋습니다. 최종 목적함수는 두 축 중 나쁜 쪽인 max(IAE_d, IAE_q)입니다. Peak 오차는 계단이 바뀌는 순간 어떤 Gain이든 같아서 쓰지 않았습니다.</p>

<h2><span class="step">STEP 1 · 정규화 (H1)</span>Gain을 어떤 기준으로 나누면 모터 차이가 사라지나</h2>
<div class="names">
<div><b>원본 Gain</b><code>Kp, Ki 그대로</code></div>
<div><b>τe 정규화 (처음 제안안)</b><code>Kp/R, Ki·L/R²</code>연속시간 식에서 유도</div>
<div class="hl"><b>Ts 정규화 (이번에 찾음)</b><code>Kp·Ts/L, Ki·Ts²/L</code>디지털 제어 식에서 유도</div>
</div>
{fig("S0", "그림 1. 같은 Gain을 모터 6종에 넣었을 때의 q축 계단 응답. 위: 원본 Gain이 같으면 어떤 모터는 튀고 어떤 모터는 느립니다. 아래: Ts 정규화 Gain이 같으면 응답 모양이 거의 같습니다. 남은 차이(Prius·GEM이 비스듬히 오르는 것)는 인버터 전압 한계 때문입니다.")}
{fig("C1", "그림 2. Gain 200개 × 모터 6종의 목적함수. 점 하나가 시뮬레이션 1회이고 색은 모터입니다. Ts 정규화 축(오른쪽)에서 모터별 곡선이 가장 잘 겹칩니다.")}
{tbl([["원본 Gain", f"{SIM.loc[RAW,'spearman_mean']:.2f}", f"{SIM.loc[RAW,'best_Kp_ratio']:.1f}배", f"{SIM.loc[RAW,'regret_median']:.0f}%"],
      ["τe 정규화", f"{SIM.loc[TAU,'spearman_mean']:.2f}", f"{SIM.loc[TAU,'best_Kp_ratio']:.0f}배", f"{SIM.loc[TAU,'regret_median']:.0f}%"],
      ["<b>Ts 정규화</b>", f"<b>{SIM.loc[TS,'spearman_mean']:.2f}</b>", f"<b>{SIM.loc[TS,'best_Kp_ratio']:.1f}배</b>", f"<b>{SIM.loc[TS,'regret_median']:.0f}%</b>"]],
     ["기준", "모터 간 목적함수 유사도 (Spearman, 1이 최대)", "모터별 최적 Kp 차이 (최대/최소)", "다른 모터의 최적 Gain을 그대로 쓸 때 손실 (중앙값)"])}
<p class="take">왜 τe가 아니라 Ts인가: 디지털 제어기는 측정, 계산, 인가에 한 주기가 걸립니다. 그래서 얼마나 빨리 반응할 수 있는지를 모터 시정수가 아니라 제어 주기가 정합니다. Kp를 L/Ts로 나누면 모터 크기와 상관없이 같은 반응 속도가 됩니다.</p>
<div class="note">정규화로도 지워지지 않는 차이가 둘 있습니다. ① <b>전압 여유</b>: 큰 모터는 인버터 전압이 모자라 전류를 빨리 못 올립니다(그림 1 아래의 보라·회색 선). ② <b>최적 적분 Gain 비율</b>: τe/Ts가 클수록 달라집니다. 다음 단계의 전이 GP는 이 두 가지를 '모터 특성' 입력으로 받아 학습합니다.</div>

<h2><span class="step">STEP 2 · 예측 (H2)</span>새 모터 실험 없이 목적함수를 예측할 수 있나</h2>
<p>모터 하나를 '새 모터'로 빼고 나머지 5종 데이터로 학습했습니다. 이 과정을 6종 모두에 돌려 가며 반복합니다(Leave-One-Motor-Out). 새 모터 시뮬레이션은 0/5/10/20/50회만 허용하고, 무작위로 10번 반복했습니다.</p>
<ul>
<li><b>독립 GP</b>: 새 모터 데이터만으로 학습</li>
<li><b>전이 GP (원본 Gain)</b>: 기존 모터 데이터를 Gain 그대로 사용</li>
<li><b>전이 GP (Ts 정규화, 제안)</b>: Ts 정규화 Gain에 모터 특성 3개(Ts/τd, Ts/τq, 전압 여유)를 입력으로 추가. 기존 모터로 공통 모델 g를 학습하고, 새 모터 데이터로 보정항 h를 더합니다.</li>
</ul>
{fig("S2", "그림 3. 새 모터에서의 목적함수 예측 오차(낮을수록 좋음)")}
{tbl([[n, (f"{h2.loc['IND', n]:.3f}" if pd.notna(h2.loc['IND', n]) else "—"), f"{h2.loc['TR-raw', n]:.3f}", f"<b>{h2.loc['TR-M5+Pi', n]:.3f}</b>"] for n in [0, 5, 10, 20, 50]],
     ["새 모터 실험 수", "독립 GP", "전이 GP (원본 Gain)", "전이 GP (Ts 정규화)"])}
<p class="take">제안 방법은 새 모터 실험 0회일 때 이미 독립 GP의 20회 수준보다 좋고({h2.loc['TR-M5+Pi', 0]:.3f} vs {h2.loc['IND', 20]:.3f}), 50회까지 계속 앞섭니다. 정규화 없이 전이하면({h2.loc['TR-raw', 0]:.3f}) 오히려 독립 GP 5회보다도 나쁩니다.</p>

<h2><span class="step">STEP 3 · 최적화 (H3)</span>그 예측으로 고른 Gain은 실제로 좋은가</h2>
<p>각 모델이 예측한 최적 Gain을 새 모터 시뮬레이터에 다시 넣어 실제 목적함수를 쟀습니다. <b>성능 손실</b>은 충분히 탐색해 찾은 기준해보다 몇 % 나쁜지입니다. 모든 모델이 같은 최적화 방식(후보 4,000개 중 예측 최소)을 씁니다.</p>
{fig("S3", "그림 4. 새 모터 실험 수에 따른 성능 손실(중앙값, 낮을수록 좋음). 가로 점선과 일점쇄선은 실험이 필요 없는 규칙 기반 방법입니다.")}
{tbl([["독립 GP", "—", f"{h3.loc['IND', 5]:.0f}%", f"{h3.loc['IND', 20]:.0f}%", f"{h3.loc['IND', 50]:.0f}%"],
      ["전이 GP (원본 Gain)", f"{h3.loc['TR-raw', 0]:.0f}%", f"{h3.loc['TR-raw', 5]:.0f}%", f"{h3.loc['TR-raw', 20]:.0f}%", f"{h3.loc['TR-raw', 50]:.0f}%"],
      ["<b>전이 GP (Ts 정규화)</b>", f"<b>{h3.loc['TR-M5+Pi', 0]:.0f}%</b>", f"<b>{h3.loc['TR-M5+Pi', 5]:.0f}%</b>", f"<b>{h3.loc['TR-M5+Pi', 20]:.0f}%</b>", f"<b>{h3.loc['TR-M5+Pi', 50]:.0f}%</b>"],
      ["기존 모터 최적 Gain 복사", f"{BS.loc['B1-raw', 'median']:.0f}%", "", "", ""],
      ["교과서 규칙 (Kp = L/3Ts, Ki = Kp·R/L)", f"{BS.loc['B2-tech-opt', 'median']:.0f}%", "", "", ""]],
     ["방법", "실험 0회", "5회", "20회", "50회"])}
<p class="take">제안 방법은 실험 없이도 손실 {h3.loc['TR-M5+Pi', 0]:.0f}%입니다. 새 모터 데이터만 쓰는 GP는 50회 실험 뒤에도 {h3.loc['IND', 50]:.0f}%라서, 데이터 기반 방법과 비교하면 H3는 지지됩니다. 데이터가 20회 이상 쌓이면 손실이 {h3.loc['TR-M5+Pi', 20]:.0f}% → {h3.loc['TR-M5+Pi', 50]:.0f}%로 더 줄어듭니다.</p>
<div class="note"><b>비교 기준으로 꼭 봐야 할 점</b>: 교과서 규칙(디지털 지연을 고려한 기술적 최적 설계)도 손실 {BS.loc['B2-tech-opt', 'median']:.0f}%로 강합니다. 이 규칙 역시 Kp를 L/Ts에 비례시키는, 사실상 Ts 정규화입니다. 모터별로 보면 둘의 강점이 갈립니다. 규칙은 작은 서보 모터에서 강하고(BLY171D {BT.loc['B2-tech-opt','BLY171D']:.0f}%), 제안 방법은 규칙이 크게 빗나가는 모터에서 강합니다(규칙: CEITEC {BT.loc['B2-tech-opt','CEITEC']:.0f}%, McMaster {BT.loc['B2-tech-opt','McMaster12kW']:.0f}%). 다음 단계에서는 <b>규칙을 출발점으로 두고 전이 GP로 보정</b>하는 결합안을 시험하고, 규칙이 더 자주 틀리는 조건(속도·전압 변화, 파라미터 오차)으로 실험을 넓히겠습니다.</div>

<h2><span class="step">정리</span>지금까지의 흐름</h2>
{tbl([["H1", "물리 정규화가 모터 차이를 줄인다", "τe 기준은 기각, Ts 기준은 지지"],
      ["H2", "전이 GP가 적은 데이터로 예측한다", f"지지: 실험 0회 예측이 독립 GP 20회보다 정확({h2.loc['TR-M5+Pi', 0]:.3f} vs {h2.loc['IND', 20]:.3f})"],
      ["H3", "전이로 최적화 실험 수를 줄인다", f"지지(데이터 기반 방법 대비). 교과서 규칙과는 비슷한 수준"]],
     ["가설", "내용", "결과"])}
<p><b>다음 단계</b>: ① 운전 조건 확장(속도·직류전압·지령 종류) ② 규칙 + 전이 GP 결합 ③ 파라미터 오차와 측정 잡음 ④ 모터 추가.</p>

<details><summary>자세히 보기: 등고선, 남는 차이, 모터별 결과</summary>
{fig("C2", "부록 A. q축 Gain 2차원 단면의 목적함수 등고선(빨간 별 = 최적). 행: 원본 / τe 정규화 / Ts 정규화")}
{fig("F15", "부록 B. 정규화로 지워지지 않는 차이. 좌: 전압 여유가 작을수록 최소 오차가 커짐. 우: τe/Ts가 클수록 최적 적분 비율이 커짐")}
{fig("H3T", "부록 C. 모터별 성능 손실 [%] (반복 10회 중앙값)")}
<p class="muted" style="color:var(--muted);font-size:13.5px">재현: <code>pmsm/src/</code>의 generate.py → eda.py → h23_data.py → h23_models.py → h23_eda.py → core_figs.py → simple_figs.py → build_brief.py. 수치는 모두 <code>pmsm/outputs/</code>의 CSV/JSON에서 읽었습니다. 모터 출처: MathWorks MCB(BLY171D), TI MotorWare(Estun), Zezula et al. arXiv 2504.12193(CEITEC), Miao 2018 박사논문(McMaster), ORNL/TM-2004/247·2010/253(Prius), gym-electric-motor 기본값. 전이 GP는 Tighineanu et al., AISTATS 2022의 계층형 방식을 따랐습니다.</p>
</details>
</div>
"""
open(os.path.join(REP, "index.html"), "w").write(H)
print("ok", len(H))
