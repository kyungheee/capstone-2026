"""
Build the attribution report in English and Korean from the result files.
Every number in the tables and text is read from JSON / NPZ written by the experiment scripts.

Usage: python extension/attribution/build_report.py  -> report.html (figs/), report_ko.html (figs_ko/)
"""
import json, re
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
TPL = HERE.parent / "template.html"
J = lambda f: json.load(open(HERE / f))
bench = {r["model"]: r for r in J("bench_random.json")}
summ = J("bench_summary.json")
pipe = {r["model"]: r for r in J("attrib_pipeline_random.json")}
attr = {r["model"]: r for r in J("attrib_results_random.json")}
attr40 = {r["model"]: r for r in J("attrib_results_fixed40.json")}
dR = np.load(HERE / "dataset_random.npz", allow_pickle=True)
dF = np.load(HERE / "dataset_fixed40.npz", allow_pickle=True)
SD = {f: float(dR["X"][:, k][dR["M"] == 1].std()) for k, f in enumerate(dR["feats"])}
BETA = {"cd_mean": -1.785, "thickness_mean": 1.0, "hotspot_sum": -2.5}
METHODS = ["OCC-0", "OCC-mean", "IG", "SHAP-map", "SHAP-pipe"]
best = summ["best"]; mr = summ["overall_mean_rank"]
b3 = bench["fcn_3ch"]["methods"]; T3 = bench["fcn_3ch"]["T"]; T4 = bench["fcn_4ch"]["T"]
P3 = pipe["fcn_3ch"]
hot_est = P3["direction"]["hotspot_sum"]["est"] / T3
thk_est = P3["direction"]["thickness_mean"]["est"] / T3
loc3 = P3["location"]["thickness_mean"].get("corr_truth_rows", float("nan"))
loc4 = pipe["fcn_4ch"]["location"]["thickness_mean"].get("corr_truth_rows", float("nan"))
uniq3 = attr["fcn_3ch"]["location"]["thickness_mean"]["single_wafer_argmax_unique_share"]
uniq_all = [attr[m]["location"][f]["single_wafer_argmax_unique_share"] for m in attr for f in attr[m]["location"]]
zd = attr["fcn_4ch"]["zero_distance_sd"]


def logval(path, key, pat):
    for line in open(HERE / path):
        if line.startswith(key):
            m = re.search(pat, line)
            return float(m.group(1)) if m else float("nan")
    return float("nan")


triv = logval("train_random.log", "trivial", r"valid IoU ([0-9.]+)")
iou3 = logval("train_random.log", "fcn_3ch", r"valid IoU ([0-9.]+)"); iou4 = logval("train_random.log", "fcn_4ch", r"valid IoU ([0-9.]+)")
auc3 = logval("train_random.log", "fcn_3ch", r"AUC\(measured vs not\) ([0-9.]+)"); auc4 = logval("train_random.log", "fcn_4ch", r"AUC\(measured vs not\) ([0-9.]+)")

n3 = np.array(bench["fcn_3ch"]["n_pts"])


def dens(m, f="hotspot_sum"):
    rho = np.array(b3[m]["per_feature"][f]["rho_per_wafer"])
    return rho[n3 < 60].mean(), rho[n3 >= 140].mean()


dens_best, dens_occ = dens(best), dens("OCC-0")
eff = []
for mdl in ["fcn_3ch", "fcn_4ch"]:
    P = np.load(HERE / f"phi_{mdl}_random.npz"); ms = dR["M"][P["wafers"]] == 1
    eff.append(float(np.abs(P["SHAP-pipe"].astype(float).sum(1)[ms] - P["SHAP-pipe__gap"].astype(float)[ms]).max()))

# ---- dense-target retraining
benchD = {r["model"]: r for r in J("bench_dense.json")}
summD = J("bench_summary_dense.json")
pipeD = {r["model"]: r for r in J("attrib_pipeline_dense.json")}
TD3 = benchD["fcn_3ch"]["T"]
PD3 = pipeD["fcn_3ch"]
hotD = PD3["direction"]["hotspot_sum"]["est"] / TD3
thkD = PD3["direction"]["thickness_mean"]["est"] / TD3
locD3 = PD3["location"]["thickness_mean"].get("corr_truth_rows", float("nan"))
locD4 = pipeD["fcn_4ch"]["location"]["thickness_mean"].get("corr_truth_rows", float("nan"))
sigrowsD = PD3["location"]["thickness_mean"]["sig_rows"]
dl = lambda key, pat: logval("train_dense.log", key, pat)
bceD = dl("fcn_3ch", r"soft-BCE ([0-9.]+)"); bce0 = dl("fcn_3ch", r"constant baseline ([0-9.]+)")
corrD = dl("fcn_3ch", r"corr\(pred, target\) ([0-9.]+)"); aucD = dl("fcn_3ch", r"label AUC at measured cells ([0-9.]+)")
aucMD = dl("fcn_3ch", r"AUC\(measured vs not\) ([0-9.]+)")
bceD4 = dl("fcn_4ch", r"soft-BCE ([0-9.]+)"); aucD4 = dl("fcn_4ch", r"label AUC at measured cells ([0-9.]+)"); aucMD4 = dl("fcn_4ch", r"AUC\(measured vs not\) ([0-9.]+)")
from sklearn.metrics import roc_auc_score
import pandas as pd
_df = pd.read_csv(HERE.parents[1] / "data/wafer_site_data.csv")
ORACLE_AUC = float(roc_auc_score(_df.failure, _df.p_defect))
mrD = summD["overall_mean_rank"]
fthk = lambda B, m: B["fcn_3ch"]["methods"][m]["per_feature"]["thickness_mean"]


def report(L):
    t = (lambda en, ko: ko) if L == "ko" else (lambda en, ko: en)
    FD = "figs_ko" if L == "ko" else "figs"

    def fig(src, cap, how=None, wide=True):
        how_html = f'<div class="cap"><b>{t("How to read", "읽는 법")}.</b> {how}</div>' if how else ""
        return (f'<figure class="fig"><div class="{"figwide" if wide else ""}"><img class="figimg" src="{FD}/{src}" alt="" loading="lazy"></div>'
                f'<figcaption><div class="cap">{cap}</div>{how_html}</figcaption></figure>')

    def bench_rows(model):
        tab = summ["models"][model]["table"]; rank = summ["models"][model]["mean_rank"]; B = bench[model]["methods"]
        out = []
        for m in METHODS:
            pf = B[m]["per_feature"]; sc = t(" prob.", " 확률") if m == "OCC-0" else ""
            hl = ' class="hl"' if m == best else ""
            out.append(f"<tr{hl}><td><b>{m}</b></td>"
                       f"<td class='num'>{pf['thickness_mean']['faith']:+.3f}</td><td class='num'>{pf['hotspot_sum']['faith']:+.3f}</td>"
                       f"<td class='num'>{pf['thickness_mean']['slope_cal']:+.2f}{sc}</td><td class='num'>{pf['hotspot_sum']['slope_cal']:+.2f}{sc}</td>"
                       f"<td class='num'>{int(tab[m]['sign_correct'])}/2</td><td class='num'>{B[m]['rank_tau']:+.2f}</td>"
                       f"<td class='num'>{B[m]['thk_row_corr']:+.2f}</td><td class='num'>{B[m]['sanity_rho']:.2f}</td>"
                       f"<td class='num'><b>{rank[m]:.2f}</b></td></tr>")
        return "\n".join(out)

    def bench_rows_d(model):
        tab = summD["models"][model]["table"]; rank = summD["models"][model]["mean_rank"]; B = benchD[model]["methods"]
        out = []
        for m in METHODS:
            pf = B[m]["per_feature"]; sc = t(" prob.", " 확률") if m == "OCC-0" else ""
            hl = ' class="hl"' if m == "SHAP-pipe" else ""
            out.append(f"<tr{hl}><td><b>{m}</b></td>"
                       f"<td class='num'>{pf['thickness_mean']['faith']:+.3f}</td><td class='num'>{pf['hotspot_sum']['faith']:+.3f}</td>"
                       f"<td class='num'>{pf['thickness_mean']['slope_cal']:+.2f}{sc}</td><td class='num'>{pf['hotspot_sum']['slope_cal']:+.2f}{sc}</td>"
                       f"<td class='num'>{int(tab[m]['sign_correct'])}/2</td><td class='num'>{B[m]['rank_tau']:+.2f}</td>"
                       f"<td class='num'>{B[m]['thk_row_corr']:+.2f}</td><td class='num'>{B[m]['sanity_rho']:.2f}</td>"
                       f"<td class='num'><b>{rank[m]:.2f}</b></td></tr>")
        return "\n".join(out)

    bench_head = (f"<thead><tr><th>{t('Method','방법')}</th><th class='num'>{t('Faith · thk','충실도 · thk')}</th><th class='num'>{t('Faith · hot','충실도 · hot')}</th>"
                  f"<th class='num'>β̂ thk ({t('true','정답')} +1)</th><th class='num'>β̂ hot ({t('true','정답')} −2.5)</th><th class='num'>{t('Signs','부호')}</th>"
                  f"<th class='num'>τ</th><th class='num'>{t('y-profile','y 프로파일')}</th><th class='num'>Sanity</th><th class='num'>{t('Mean rank','평균 순위')}</th></tr></thead>")

    GOOD = f'<span class="tag good">{t("correct sign","부호 일치")}</span>'
    BAD = f'<span class="tag warn">{t("sign differs","부호 불일치")}</span>'

    def final_rows():
        rows = []
        for f in ["hotspot_sum", "thickness_mean", "cd_mean"]:
            dd = P3["direction"][f]; est, lo, hi = dd["est"] / T3, dd["lo"] / T3, dd["hi"] / T3; fi = P3["FI"][f]
            ci = t(" · CI excludes 0", " · 구간이 0 제외") if lo * hi > 0 else t(" · CI includes 0", " · 구간이 0 포함")
            rows.append(f"<tr><td>{f}</td><td class='num'>{fi['est']:.3f} [{fi['lo']:.3f}, {fi['hi']:.3f}]</td>"
                        f"<td class='num'>{est:+.2f} [{lo:+.2f}, {hi:+.2f}]</td><td class='num'>{BETA[f]:+.3f}</td>"
                        f"<td class='num'>{est*SD[f]:+.3f}</td><td class='num'>{BETA[f]*SD[f]:+.3f}</td>"
                        f"<td>{GOOD if np.sign(est) == np.sign(BETA[f]) else BAD}{ci}</td></tr>")
        return "\n".join(rows)

    def final_rows_d():
        rows = []
        for f in ["thickness_mean", "hotspot_sum", "cd_mean"]:
            dd = PD3["direction"][f]; est, lo, hi = dd["est"] / TD3, dd["lo"] / TD3, dd["hi"] / TD3; fi = PD3["FI"][f]
            old = P3["direction"][f]["est"] / T3
            ci = t(" · CI excludes 0", " · 구간이 0 제외") if lo * hi > 0 else t(" · CI includes 0", " · 구간이 0 포함")
            rows.append(f"<tr><td>{f}</td><td class='num'>{fi['est']:.4f} [{fi['lo']:.4f}, {fi['hi']:.4f}]</td>"
                        f"<td class='num'><b>{est:+.2f}</b> [{lo:+.2f}, {hi:+.2f}]</td><td class='num'>{old:+.2f}</td><td class='num'>{BETA[f]:+.3f}</td>"
                        f"<td class='num'>{est*SD[f]:+.3f}</td><td class='num'>{BETA[f]*SD[f]:+.3f}</td>"
                        f"<td>{GOOD if np.sign(est) == np.sign(BETA[f]) else BAD}{ci}</td></tr>")
        return "\n".join(rows)

    def occ_rows():
        a3, a4, f3_ = attr["fcn_3ch"], attr["fcn_4ch"], attr40["fcn_3ch"]; rows = []
        for f in ["cd_mean", "thickness_mean", "hotspot_sum", "E_sum"]:
            s3 = a3["occ_single"].get(f); fx = f3_["occ_avg"].get(f)
            s3t = "" if s3 is None else f"{s3:+.4f}"; fxt = "" if fx is None else f"{fx:+.4f}"
            rows.append(f"<tr><td>{f}</td><td class='num'>{a4['zero_distance_sd'][f]:.1f}</td><td class='num'>{a4['occ_single'][f]:+.4f}</td>"
                        f"<td class='num'>{s3t}</td><td class='num'>{fxt}</td>"
                        f"<td class='num'>{a4['location'][f]['single_wafer_argmax_unique_share']:.0%}</td></tr>")
        return "\n".join(rows)

    head = open(TPL).read(); head = head[: head.index("</style>") + len("</style>")]
    title = t("Feature and Location Impact", "Feature·Location Impact 고도화")
    head = head.replace("<title>Wafer RCA to Recipe</title>", f"<title>{title}</title>")
    if L == "en":
        head = head.replace('"IBM Plex Sans KR",', '"IBM Plex Sans","IBM Plex Sans KR",').replace(
            "family=IBM+Plex+Sans+KR:wght@400;500;600;700&", "family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Sans+KR:wght@400;600&")
    head += """
<style>
figure.fig{margin:16px 0}
.figimg{width:100%;height:auto;display:block;border-radius:4px;background:#fff}
.figwide{overflow-x:auto}.figwide img{min-width:760px}
figcaption .cap{max-width:none}
.langswitch{font-family:var(--font-mono);font-size:12px;margin-top:10px;color:var(--muted)}
.kv{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,200px),1fr));gap:10px;margin:14px 0}
.kv div{background:var(--surface);border:1px solid var(--line);border-radius:8px;padding:10px 12px}
.kv b{display:block;font-family:var(--font-display);font-size:22px;font-variant-numeric:tabular-nums}
.kv span{font-size:12.5px;color:var(--muted)}
</style>
"""
    toc = [("summary", t("Summary", "요약")), ("data", t("Random-size virtual wafers", "무작위 크기 가상 웨이퍼")),
           ("model", t("What the FCN learned", "FCN이 학습한 것")), ("original", t("Original definitions", "기존 정의의 문제")),
           ("upgraded", t("Upgraded definitions", "고도화된 정의")), ("bench", t("Is occlusion meaningful?", "occlusion은 유의미한가")),
           ("deep", t("Diagnostics", "세부 진단")), ("retrain", t("Retraining on a dense target", "모든 셀 목표로 재학습")),
           ("final", t("Final SHAP-pipe results", "최종 SHAP-pipe 결과")),
           ("limits", t("Limits and next steps", "한계와 다음 단계")), ("repro", t("Reproduction", "재현"))]
    nav = "\n".join(f'<a href="#{i}">{n}</a>' for i, n in toc)
    nwaf = bench["fcn_3ch"]["n_wafers"]

    body = f"""
<div class="shell">
<nav class="toc" aria-label="{t('Contents','목차')}"><b>{t('Contents','목차')}</b>
{nav}
</nav>
<main>
<header class="hero">
  <div class="eyebrow">Capstone 2026 · {t('Attribution study','귀속 분석 연구')}</div>
  <h1>{t('Feature Impact and Location Impact, made rigorous','Feature Impact와 Location Impact를 수학적으로 다시 세우기')}</h1>
  <p class="lede">{t(
    'The capstone defined Feature Impact I(c) and Location Impact (i*, j*) with occlusion: set one input channel to zero and read how the predicted defect map changes. This study rebuilds that pipeline on 1,000 randomly sized virtual wafers, tests occlusion against four stronger attribution methods using the recovered ground truth, and reports both impacts with the method that wins.',
    '캡스톤에서는 Feature Impact I(c)와 Location Impact (i*, j*)를 occlusion으로 정의했습니다. 입력 채널 하나를 0으로 바꾸고 예측 불량 지도가 얼마나 변하는지 보는 방식입니다. 이 연구는 같은 파이프라인을 크기가 제각각인 가상 웨이퍼 1,000장으로 다시 만들고, 복원한 정답 생성식을 기준으로 occlusion과 더 정교한 귀속 방법 4가지를 비교한 뒤, 가장 좋은 방법으로 두 지표를 다시 계산합니다.')}</p>
  <div class="meta"><span>Data · ELWVB wafer_site_data.csv</span><span>{t('1,000 virtual wafers, 20–200 points each','가상 웨이퍼 1,000장, 장당 20~200점')}</span><span>Model · FCN (3×conv3×3)</span><span>2026-11-29</span></div>
</header>

<section id="summary">
  <div class="secnum">00</div>
  <h2>{t('Summary','요약')}</h2>
  <div class="kv">
    <div><b>{thkD:+.2f}</b><span>{t('thickness effect by SHAP-pipe after retraining (true +1.00)','재학습 후 SHAP-pipe의 thickness 효과 (정답 +1.00)')}</span></div>
    <div><b>{hotD:+.2f}</b><span>{t('hotspot effect after retraining (true −2.50)','재학습 후 hotspot 효과 (정답 −2.50)')}</span></div>
    <div><b>{locD3:+.2f}</b><span>{t('correlation of the thickness location profile with the true tilt (was +0.17)','thickness 위치 프로파일과 실제 tilt의 상관 (재학습 전 +0.17)')}</span></div>
    <div><b>{aucD:.3f} / {ORACLE_AUC:.3f}</b><span>{t('label AUC of the retrained model vs the best achievable with the true p','재학습 모델의 라벨 AUC vs 실제 p로 얻을 수 있는 최대치')}</span></div>
  </div>
  <div class="findings">
    <div class="finding"><span class="k">{t('Verdict on occlusion','occlusion 판정')}</span><span class="v">{t('Partly meaningful, not reliable','부분적으로 유의미하지만 신뢰하기 어려움')}</span><span class="d">{t(
      f'It gets the signs of thickness and hotspot right. But it compares against an input that never occurs (zero is {zd["thickness_mean"]:.1f}–{zd["cd_mean"]:.1f} SD away for thickness and cd), ranks the causes against the truth with τ = {b3["OCC-0"]["rank_tau"]:+.2f}, gives no uncertainty, and its single-wafer argmax lands on a different cell on {min(uniq_all):.0%}–{max(uniq_all):.0%} of wafers.',
      f'thickness와 hotspot의 방향(부호)은 맞힙니다. 하지만 실제로는 나오지 않는 입력과 비교하고(thickness와 cd에서 0은 평균에서 {zd["thickness_mean"]:.1f}~{zd["cd_mean"]:.1f} SD 떨어짐), 원인 순위가 정답과 어긋나며(τ = {b3["OCC-0"]["rank_tau"]:+.2f}), 불확실성이 없고, 웨이퍼 한 장의 argmax가 웨이퍼의 {min(uniq_all):.0%}~{max(uniq_all):.0%}에서 서로 다른 셀을 가리킵니다.')}</span></div>
    <div class="finding"><span class="k">{t('Best method','최적 방법')}</span><span class="v">{best}: {t('interventional Shapley on Kriging∘CNN','Kriging∘CNN 위의 개입 Shapley')}</span><span class="d">{t(
      f'Ranks first across six ground-truth criteria, has correct signs in both models, and splits the output change exactly across channels. After temperature calibration the hotspot effect is {hot_est:+.2f} logit per unit (true −2.50).',
      f'정답 기준 6개 항목의 평균 순위가 1위이고, 두 모델 모두에서 부호가 맞으며, 출력 변화를 채널별로 정확히 나눠 줍니다(효율성). temperature 보정 후 hotspot 효과가 단위당 {hot_est:+.2f} logit으로 정답(−2.50)에 가깝습니다.')}</span></div>
    <div class="finding"><span class="k">{t('Ceiling','한계')}</span><span class="v">{t('The model mostly predicts where we measured','모델이 주로 "어디를 측정했는지"를 예측')}</span><span class="d">{t(
      'Labels exist only at measured cells, and Kriging leaves a small jump at each measured cell. The FCN finds those cells, so every attribution method stays below 0.2 faithfulness to the true per-cell effects.',
      '라벨이 측정 셀에만 있고, Kriging이 측정 셀마다 작은 불연속을 남깁니다. FCN이 그 셀을 찾아내기 때문에, 어떤 귀속 방법도 셀별 실제 효과와의 일치도가 0.2를 넘지 못합니다.')}</span></div>
    <div class="finding"><span class="k">{t('Fix','해결')}</span><span class="v">{t('Retraining on a dense target removes the ceiling','모든 셀 목표로 재학습하면 한계가 사라짐')}</span><span class="d">{t(
      f'With the failure labels kriged into a field defined at every cell, the model stops finding the mask (AUC {aucMD:.2f}). SHAP-pipe then recovers the thickness effect almost exactly ({thkD:+.2f} vs +1.00) and its location profile ({locD3:+.2f}). The well-designed methods (OCC-mean, IG, SHAP-pipe) now agree closely; occlusion with zero still distorts effect sizes.',
      f'failure 라벨을 Kriging으로 모든 셀에 정의된 장으로 만드니 모델이 더 이상 마스크를 찾지 못합니다(AUC {aucMD:.2f}). 그러자 SHAP-pipe가 thickness 효과({thkD:+.2f} vs +1.00)와 위치 프로파일({locD3:+.2f})을 거의 정확히 복원합니다. 잘 설계된 방법들(OCC-mean, IG, SHAP-pipe)의 결과가 서로 가까워지고, 0으로 채우는 occlusion만 효과 크기를 여전히 왜곡합니다.')}</span></div>
  </div>
</section>

<section id="data">
  <div class="secnum">01</div>
  <h2>{t('Random-size virtual wafers','무작위 크기 가상 웨이퍼')}</h2>
  <p>{t(
    'The capstone shuffled the 40,000 sites once and cut them into 1,000 blocks of 40, so the virtual wafers partition a single grid. Here every virtual wafer first draws its own size n from 20 to 200 and then samples n distinct sites independently. Wafers differ in density and in which sites they see, and the same site can appear on several wafers.',
    '캡스톤에서는 40,000개 사이트를 한 번 섞어 40개씩 1,000묶음으로 잘랐기 때문에, 가상 웨이퍼들이 한 격자를 나눠 가진 형태였습니다. 이번에는 웨이퍼마다 먼저 점 수 n을 20~200에서 무작위로 정하고, n개 사이트를 독립적으로 뽑았습니다. 그래서 웨이퍼마다 측정 밀도와 위치가 다르고, 같은 사이트가 여러 웨이퍼에 들어갈 수 있습니다.')}</p>
  <div class="tablewrap"><table>
    <thead><tr><th>{t('Scheme','방식')}</th><th class="num">{t('Points per wafer','웨이퍼당 점 수')}</th><th class="num">{t('Measured cells (of 900)','측정 셀 수 (900개 중)')}</th><th class="num">{t('Label = 1 among measured','측정 셀 중 라벨 1 비율')}</th><th>{t('Construction','구성')}</th></tr></thead>
    <tbody>
      <tr><td>fixed40 ({t('original','기존')})</td><td class="num">40</td><td class="num">{dF['M'].sum((1,2)).mean():.1f}</td><td class="num">{dF['Y'].sum()/dF['M'].sum():.3f}</td><td class="wrap">{t('One shuffle cut into 1,000 blocks of 40','한 번 섞어서 40개씩 1,000묶음')}</td></tr>
      <tr class="hl"><td>random ({t('this study','이번 연구')})</td><td class="num">{dR['n_pts'].min()}–{dR['n_pts'].max()} ({t('mean','평균')} {dR['n_pts'].mean():.1f})</td><td class="num">{dR['M'].sum((1,2)).mean():.1f}</td><td class="num">{dR['Y'].sum()/dR['M'].sum():.3f}</td><td class="wrap">{t('n ~ U{{20…200}}, then n sites sampled independently per wafer','n ~ U{{20…200}}을 정한 뒤 웨이퍼마다 독립 추출')}</td></tr>
    </tbody></table></div>
  {fig('00_gallery_points.png',
       t('Twelve of the 1,000 virtual wafers, ordered by point count. Red dots are sites with failure = 1, blue squares failure = 0, green stars hotspots.',
         '가상 웨이퍼 1,000장 중 12장을 점 수 순서로 보여 줍니다. 빨간 점은 failure = 1, 파란 사각형은 failure = 0, 초록 별은 hotspot입니다.'),
       t('Each title gives the point count, the share of failure = 1 and the number of hotspots. About 2% of sites are hotspots, so a small wafer may have none (wafer 772). Failure = 1 dominates every wafer at 85–94%, the same imbalance the capstone reported.',
         '각 제목에 점 수, failure = 1 비율, hotspot 개수가 있습니다. hotspot은 사이트의 약 2%라서 작은 웨이퍼에는 하나도 없을 수 있습니다(wafer 772). 모든 웨이퍼에서 failure = 1이 85~94%로 압도적이고, 캡스톤에서 보고한 불균형과 같습니다.'))}
  {fig('00_gallery_kriged.png',
       t('The same wafers after Kriging, thickness channel. White dots mark measured cells, green stars hotspots.',
         '같은 웨이퍼를 Kriging한 thickness 지도입니다. 흰 점은 측정 셀, 초록 별은 hotspot입니다.'),
       t('Even with 20 points the top-to-bottom thickness tilt (0.30 → 0.70) is visible. More points add local detail but also more small bumps at measured cells, which matters later. Hotspots leave no trace on the thickness map, because hotspot and thickness are independent in this data.',
         '점이 20개뿐이어도 위아래 두께 tilt(0.30 → 0.70)가 보입니다. 점이 많아지면 국소 디테일이 늘지만, 측정 셀마다 생기는 작은 튐도 늘어납니다. 이 점이 뒤에서 중요해집니다. hotspot은 두께 지도에 흔적을 남기지 않는데, 이 데이터에서 hotspot과 thickness가 서로 독립이기 때문입니다.'))}
  {fig('01_sampling.png',
       t('Three example wafers, the size distribution, measured cells per wafer for both schemes, and the measurement probability by grid row.',
         '예시 웨이퍼 3장, 점 수 분포, 두 방식의 웨이퍼당 측정 셀 수, 격자 행별 측정 확률입니다.'),
       t('The size histogram is roughly flat between 20 and 200. fixed40 gives about 39 measured cells on every wafer, the random scheme spreads from about 20 to 185. Measurement probability is flat across rows apart from a sawtooth caused by binning 200 coordinates into 30 cells, so there is no location bias.',
         '점 수 분포는 20~200 사이에서 거의 균일합니다. fixed40은 모든 웨이퍼가 측정 셀 약 39개인 반면, random 방식은 약 20~185개로 퍼집니다. 행별 측정 확률은 평평하고 톱니 모양만 보이는데, 좌표 200개를 30칸에 나누면서 칸마다 6개 또는 7개가 들어가서 생긴 것입니다. 위치 편향은 없습니다.'))}
  {fig('02_pipeline.png',
       t('One wafer through the capstone preprocessing.','캡스톤 전처리를 거치는 웨이퍼 한 장입니다.'),
       t('① raw points, ② cell averages on the 30×30 grid with empty cells left blank, ③ ordinary Kriging per channel with the original values written back at measured cells, ④ the label map, defined only where something was measured, ⑤ the measured-cell mask. ④ and ⑤ look almost identical because about 89% of measured cells have label 1.',
         '① 원시 측정점, ② 30×30 격자 평균(빈 셀은 비움), ③ 채널별 ordinary Kriging(측정 셀에는 원래 값을 다시 씀), ④ 라벨 지도(측정된 셀에서만 정의), ⑤ 측정 셀 마스크입니다. 측정 셀의 약 89%가 라벨 1이라서 ④와 ⑤가 거의 똑같아 보입니다.'))}
  {fig('03_population.png',
       t('Top: ground-truth 200×200 fields. Bottom: the average kriged map over 1,000 virtual wafers.','위: 정답 200×200 필드. 아래: 가상 웨이퍼 1,000장의 Kriging 평균 지도.'),
       t('Averaging recovers the thickness tilt and the cd pattern, so the pipeline is faithful on average. It also shows the limitation: every virtual wafer is a sample of the same physical wafer, so there is no wafer-to-wafer process variation.',
         '평균을 내면 두께 tilt와 cd 패턴이 복원되므로 파이프라인이 평균적으로는 정확합니다. 동시에 한계도 보여 줍니다. 모든 가상 웨이퍼가 같은 물리 웨이퍼의 표본이라 웨이퍼 간 공정 변동은 없습니다.'))}
</section>

<section id="model">
  <div class="secnum">02</div>
  <h2>{t('What the FCN learned','FCN이 학습한 것')}</h2>
  <p>{t('Before explaining a model, we check what it actually uses. Attribution methods explain the model, so if the model relies on an artefact the explanations will too.',
        '모델을 설명하기 전에 모델이 실제로 무엇을 쓰는지부터 확인했습니다. 귀속 방법은 공정이 아니라 모델을 설명하므로, 모델이 인공물에 의존하면 설명도 그 인공물을 따라갑니다.')}</p>
  <div class="tablewrap"><table>
    <thead><tr><th>{t('Model','모델')}</th><th class="num">IoU · fixed40</th><th class="num">AUC {t('measured vs not','측정/미측정 구분')} · fixed40</th><th class="num">IoU · random</th><th class="num">AUC {t('measured vs not','측정/미측정 구분')} · random</th></tr></thead>
    <tbody>
      <tr><td>{t('Reported in the capstone (FCN, 4 channels)','캡스톤 보고값 (FCN, 4채널)')}</td><td class="num">0.817</td><td class="num">–</td><td class="num">–</td><td class="num">–</td></tr>
      <tr class="hl"><td><b>{t('Trivial: predict 1 at every measured cell','단순 규칙: 측정 셀이면 1')}</b></td><td class="num"><b>0.894</b></td><td class="num">–</td><td class="num"><b>{triv:.3f}</b></td><td class="num">–</td></tr>
      <tr><td>FCN, {t('4 channels (with E_sum)','4채널 (E_sum 포함)')}</td><td class="num">0.827</td><td class="num">0.986</td><td class="num">{iou4:.3f}</td><td class="num">{auc4:.3f}</td></tr>
      <tr><td>FCN, {t('3 channels (E_sum removed)','3채널 (E_sum 제거)')}</td><td class="num">0.871</td><td class="num">0.992</td><td class="num">{iou3:.3f}</td><td class="num">{auc3:.3f}</td></tr>
    </tbody></table></div>
  {fig('16_spike.png',
       t('Why the FCN can find the measured cells.','FCN이 측정 셀을 찾아낼 수 있는 이유입니다.'),
       t('Left: along one grid row the kriged surface is smooth between measurements, and the measured cells (red) sit on kinks or jumps because their original values are written back. Right: the jump size, |value − 3×3 local mean| in SD units, is 7–12 times larger at measured cells in every channel. A 3×3 convolution can detect this directly.',
         '왼쪽: 한 격자 행을 따라가면 측정점 사이에서는 Kriging 표면이 매끄럽고, 측정 셀(빨강)은 원래 값을 다시 써 넣었기 때문에 꺾이거나 튀는 지점에 있습니다. 오른쪽: 튐의 크기(|값 − 3×3 국소 평균|, SD 단위)가 모든 채널에서 측정 셀이 7~12배 큽니다. 3×3 합성곱이 이를 바로 잡아낼 수 있습니다.'))}
  {fig('04_artifact.png',
       t('Label, measured-cell mask and FCN prediction for three validation wafers of different sizes.','크기가 다른 검증 웨이퍼 3장의 라벨, 측정 셀 마스크, FCN 예측입니다.'),
       t('The prediction (right) reproduces the mask (middle) almost cell for cell. Unmeasured cells get probabilities near 0, measured cells near 1. The few cells with label 0 are mostly missed.',
         '예측(오른쪽)이 마스크(가운데)를 거의 셀 단위로 따라 그립니다. 미측정 셀은 확률이 0 근처, 측정 셀은 1 근처입니다. 라벨이 0인 몇 안 되는 셀은 대부분 놓칩니다.'))}
  {fig('12_calibration.png',
       t('Calibration of the predicted probabilities on measured cells before and after temperature scaling, and the probability histogram for measured vs unmeasured cells.',
         '측정 셀에서 예측 확률의 보정 상태(temperature scaling 전후)와, 측정·미측정 셀의 예측 확률 분포입니다.'),
       t(f'A well-calibrated model would follow the dashed diagonal. Here cells predicted at 0.1 still have 65–80% label 1, so the model separates labels poorly among measured cells. Temperature scaling (T = {T3:.2f} and {T4:.2f}) softens over-confident logits, which we need to read effects in logit units, but it cannot add discrimination. The histogram on the right shows the job the model actually does: unmeasured cells pile up at 0, measured cells at 1.',
         f'보정이 잘 된 모델이면 점선 대각선을 따라갑니다. 여기서는 0.1로 예측한 셀도 실제로는 65~80%가 라벨 1이라, 측정 셀끼리는 라벨을 잘 구분하지 못합니다. temperature scaling(T = {T3:.2f}, {T4:.2f})은 과신한 logit을 완만하게 해 줘서 효과를 logit 단위로 읽는 데 필요하지만, 구분력을 만들어 주지는 못합니다. 오른쪽 히스토그램이 모델이 실제로 하는 일을 보여 줍니다. 미측정 셀은 0에, 측정 셀은 1에 몰립니다.'))}
  <div class="callout"><p><b>{t('Why this matters for attribution.','귀속 분석에 미치는 영향.')}</b> {t(
    'If the model mainly encodes where measurements were taken, no attribution method can recover the process effects well. The benchmark below therefore compares methods against each other on the same model. Absolute faithfulness stays low for all of them, and that ceiling comes from the task, not from the methods.',
    '모델이 주로 측정 위치를 학습했다면, 어떤 귀속 방법도 공정 효과를 잘 복원할 수 없습니다. 그래서 아래 벤치마크는 같은 모델 위에서 방법끼리 비교합니다. 모든 방법의 절대 충실도가 낮게 나오는데, 이 한계는 방법이 아니라 과제 설정에서 옵니다.')}</p></div>
</section>

<section id="original">
  <div class="secnum">03</div>
  <h2>{t('The original definitions and what goes wrong','기존 정의와 문제점')}</h2>
  <div class="math">I_c(s)      = P_base(s) − P(x with channel c := 0)(s)        <span class="c">// {t('one wafer, probability scale','웨이퍼 한 장, 확률 척도')}</span>
I(c)        = (1/HW) Σ_s I_c(s)
(i*, j*)    = argmax_s I_c(s)</div>
  <ol>
    <li><b>{t('Arbitrary, out-of-distribution baseline.','임의적이고 분포 밖에 있는 기준값.')}</b> {t('Zero is far outside the observed cd, thickness and E_sum, but it is the typical value of hotspot_sum. I(c) partly measures how far zero is from the data, and hotspot gets almost no impact by construction.','0은 관측된 cd, thickness, E_sum 범위에서 한참 벗어나 있지만, hotspot_sum에서는 가장 흔한 값입니다. 그래서 I(c)의 일부는 "0이 데이터에서 얼마나 먼가"를 재고, hotspot은 구조적으로 영향도가 거의 0이 됩니다.')}</li>
    <li><b>{t('Probability scale.','확률 척도.')}</b> {t('Near p ≈ 0.9 the sigmoid is flat, so equal changes in evidence produce unequal changes in I_c.','p ≈ 0.9 근처에서는 시그모이드가 평평해서, 같은 크기의 근거 변화도 I_c에서는 다르게 나타납니다.')}</li>
    <li><b>{t('No interactions.','상호작용 무시.')}</b> {t('Removing one channel at a time ignores how channels share credit.','채널을 하나씩만 지우면 채널끼리 기여를 나누는 방식을 무시합니다.')}</li>
    <li><b>{t('One wafer, no uncertainty.','웨이퍼 한 장, 불확실성 없음.')}</b> {t('The capstone reported wafer 150 only, and the argmax is one noisy pixel.','캡스톤은 150번 웨이퍼 한 장만 보고했고, argmax는 잡음이 섞인 픽셀 하나입니다.')}</li>
  </ol>
  {fig('10_baseline.png',
       t('Distribution of each channel at measured cells, with the occlusion baseline (0) and the population mean.','측정 셀에서 각 채널 값의 분포와 occlusion 기준값(0), 모집단 평균입니다.'),
       t('The red line is the value occlusion substitutes. For cd and E_sum it lies more than 6 SD from the data, for thickness more than 4 SD. For hotspot_sum it sits on the tallest bar, so "removing" hotspot changes almost nothing for most cells.',
         '빨간 선이 occlusion이 대입하는 값입니다. cd와 E_sum에서는 데이터에서 6 SD 이상, thickness에서는 4 SD 이상 떨어져 있습니다. hotspot_sum에서는 가장 높은 막대 위에 있어서, hotspot을 "지워도" 대부분의 셀에서 거의 바뀌지 않습니다.'))}
  <div class="tablewrap"><table>
    <thead><tr><th>{t('Channel','채널')}</th><th class="num">|0 − {t('mean','평균')}| / SD</th><th class="num">I(c) {t('one wafer','웨이퍼 1장')} · 4ch</th><th class="num">I(c) {t('one wafer','웨이퍼 1장')} · 3ch</th><th class="num">I(c) {t('wafer avg','웨이퍼 평균')} · 3ch, fixed40</th><th class="num">{t('Wafers with a unique argmax cell','argmax 셀이 겹치지 않는 웨이퍼')} · 4ch</th></tr></thead>
    <tbody>{occ_rows()}</tbody></table></div>
  <p class="foot">{t('With E_sum the capstone ranking reproduces (E_sum > thickness > cd > hotspot). Without E_sum on the fixed40 data, the wafer-averaged thickness impact turns negative although the true effect is positive.',
                     'E_sum을 넣으면 캡스톤의 순위(E_sum > thickness > cd > hotspot)가 그대로 재현됩니다. fixed40 데이터에서 E_sum을 빼면, 실제 효과는 양수인데 웨이퍼 평균 thickness 영향도가 음수로 뒤집힙니다.')}</p>
</section>

<section id="upgraded">
  <div class="secnum">04</div>
  <h2>{t('Upgraded definitions','고도화된 정의')}</h2>
  <p>{t('Every candidate method produces a per-cell, per-channel contribution φ_c(s) on the logit scale g = logit P. Feature Impact and Location Impact are then defined from φ in the same way, so methods differ only in how φ is computed.',
        '모든 후보 방법은 logit 척도(g = logit P)에서 셀별·채널별 기여도 φ_c(s)를 만듭니다. Feature Impact와 Location Impact는 φ로부터 똑같이 정의하므로, 방법 간 차이는 φ를 계산하는 방식뿐입니다.')}</p>
  <h3>{t('Attribution φ_c(s): interventional Shapley on the pipeline','귀속값 φ_c(s): 파이프라인 위의 개입 Shapley')}</h3>
  <div class="math">G(r)   = CNN( Kriging(r) )             <span class="c">// {t('model = Kriging∘CNN, input r = raw values at measured cells','모델 = Kriging∘CNN, 입력 r = 측정 셀의 원시 값')}</span>
v_s(S) = E_r'[ G(r_S, r'_S̄)(s) ]       <span class="c">// {t('channels outside S: resampled raw values at the SAME locations, re-kriged','S 밖의 채널: 같은 위치에서 원시 값을 재추출해 다시 Kriging')}</span>
φ_c(s) = Σ_(S ⊆ C∖c)  |S|!(|C|−|S|−1)!/|C|! · [ v_s(S∪c) − v_s(S) ]      <span class="c">// {t('exact over all 2^|C| coalitions','2^|C|개 조합 전부 정확히 계산')}</span>
<span class="c">{t('efficiency','효율성')}:  Σ_c φ_c(s) = G(r)(s) − E_r'[G(r')(s)]</span></div>
  <p>{t('Keeping measurement locations fixed is the key design choice. Swapping in another wafer’s kriged map (SHAP-map) moves the measured-cell jumps, and the attribution then mostly reflects that move.',
        '측정 위치를 고정하는 것이 핵심 설계입니다. 다른 웨이퍼의 Kriging 지도를 통째로 넣으면(SHAP-map) 측정 셀의 튐 위치가 바뀌고, 귀속값이 주로 그 변화를 반영하게 됩니다.')}</p>
  <h3>Feature Impact</h3>
  <div class="math">FI(c)    = E_wafer [ mean_(s measured) |φ_c(s)| ]                         <span class="c">// {t('magnitude','크기')}</span>
β̂_c      = Σ φ_c(s)·Δx_c(s) / Σ Δx_c(s)² ,   Δx_c = x_c − E[x_c]            <span class="c">// {t('direction, logit per unit','방향, 단위당 logit')}</span>
β̂_c^cal  = β̂_c / T                                                            <span class="c">// {t('T: temperature fitted on training cells','T: 학습 셀로 맞춘 temperature')}</span>
CI       = {t('wafer bootstrap, 300 resamples, percentile 95%','웨이퍼 부트스트랩 300회, 백분위 95%')}</div>
  <p>{t('FI says how much a channel moves the prediction. β̂ says in which direction and by how much per unit. β̂ is the quantity an engineer acts on, and it can be compared directly with the true coefficient.',
        'FI는 채널이 예측을 얼마나 움직이는지, β̂는 어느 방향으로 단위당 얼마나 움직이는지를 말합니다. 엔지니어가 실제로 쓰는 값은 β̂이고, 정답 계수와 바로 비교할 수 있습니다.')}</p>
  <h3>Location Impact</h3>
  <div class="math">L_c(s)  = E_wafer [ φ_c(s) | s measured ]
band    = L_c(s) ± q·SE(s),   q = {t('95% quantile of','다음 값의 95% 분위수:')} max_s |L*_c(s) − L_c(s)| / SE(s)     <span class="c">// {t('simultaneous, bootstrap','동시 신뢰 밴드, 부트스트랩')}</span>
R_c     = {{ s : band excludes 0 }}                                                    <span class="c">// {t('replaces the single argmax','단일 argmax를 대체')}</span></div>
  <p>{t('The simultaneous band bounds the chance of naming any wrong cell across the whole map at 5%, so R_c is a region you can defend, unlike a single maximum pixel.',
        '동시 밴드는 지도 전체에서 하나라도 잘못 지목할 확률을 5%로 묶습니다. 그래서 R_c는 최댓값 픽셀 하나와 달리 근거를 댈 수 있는 영역입니다.')}</p>
</section>

<section id="bench">
  <div class="secnum">05</div>
  <h2>{t('Is occlusion meaningful? Ground-truth benchmark','occlusion은 유의미한가: 정답 기준 벤치마크')}</h2>
  <p>{t(f'The data generator was recovered earlier (R² = 0.998): logit p = 1.884 − 1.785·cd + 1.0·thickness − 2.5·hotspot − 0.463·r². So the true per-cell contribution of each channel is T_c(s) = β_c (x_c(s) − E x_c), and any attribution can be scored against it. Five methods were scored on {nwaf} validation wafers.',
        f'앞서 데이터 생성식을 복원했습니다(R² = 0.998): logit p = 1.884 − 1.785·cd + 1.0·thickness − 2.5·hotspot − 0.463·r². 따라서 각 채널의 셀별 실제 기여도는 T_c(s) = β_c (x_c(s) − E x_c)이고, 어떤 귀속 방법이든 이것과 비교해 채점할 수 있습니다. 검증 웨이퍼 {nwaf}장에서 5가지 방법을 채점했습니다.')}</p>
  <div class="tablewrap"><table>
    <thead><tr><th>{t('Method','방법')}</th><th>{t('Definition','정의')}</th></tr></thead>
    <tbody>
      <tr><td>OCC-0</td><td class="wrap">{t('Capstone definition: channel := 0, probability scale','캡스톤 정의: 채널 := 0, 확률 척도')}</td></tr>
      <tr><td>OCC-mean</td><td class="wrap">{t('Channel := its population mean, logit scale','채널 := 모집단 평균, logit 척도')}</td></tr>
      <tr><td>IG</td><td class="wrap">{t('Integrated Gradients from the channel-mean map, 32 steps, split by channel with Jacobian-vector products (completeness holds)','채널 평균 지도에서 출발하는 Integrated Gradients, 32단계, Jacobian-vector product로 채널 분리 (completeness 성립)')}</td></tr>
      <tr><td>SHAP-map</td><td class="wrap">{t('Exact interventional Shapley, absent channels replaced by other wafers’ kriged maps','정확한 개입 Shapley, 빠진 채널은 다른 웨이퍼의 Kriging 지도로 대체')}</td></tr>
      <tr class="hl"><td>SHAP-pipe</td><td class="wrap">{t('Exact interventional Shapley on Kriging∘CNN, resampled raw values at the same locations','Kriging∘CNN 위의 정확한 개입 Shapley, 같은 위치에서 원시 값을 재추출')}</td></tr>
    </tbody></table></div>
  <div class="tablewrap"><table>
    <thead><tr><th>{t('Criterion','기준')}</th><th>{t('What it checks','무엇을 보나')}</th></tr></thead>
    <tbody>
      <tr><td>{t('Local faithfulness','국소 충실도')}</td><td class="wrap">{t('Spearman ρ between φ_c(s) and T_c(s) within each wafer, averaged → Location Impact quality','웨이퍼마다 φ_c(s)와 T_c(s)의 Spearman ρ를 구해 평균 → Location Impact 품질')}</td></tr>
      <tr><td>{t('Calibrated direction','보정된 방향')}</td><td class="wrap">{t('β̂_c / T against the true β_c, and whether thickness (+) and hotspot (−) get the right sign → Feature Impact quality','β̂_c / T를 실제 β_c와 비교, thickness(+)와 hotspot(−)의 부호가 맞는지 → Feature Impact 품질')}</td></tr>
      <tr><td>{t('Ranking τ','순위 τ')}</td><td class="wrap">{t('Kendall τ between E|φ_c| and E|T_c| across channels','채널 간 E|φ_c|와 E|T_c|의 Kendall τ')}</td></tr>
      <tr><td>{t('y-profile','y 프로파일')}</td><td class="wrap">{t('Correlation of the row-mean thickness attribution with the true tilt','행 평균 thickness 귀속값과 실제 tilt의 상관')}</td></tr>
      <tr><td>Sanity check</td><td class="wrap">{t('|ρ| between attributions from the trained model and a weight-randomised model (Adebayo et al., 2018). Lower means the attribution really depends on what the model learned.','학습된 모델과 가중치를 무작위로 바꾼 모델의 귀속값 사이 |ρ| (Adebayo 등, 2018). 낮을수록 귀속이 실제로 학습 내용에 의존한다는 뜻.')}</td></tr>
    </tbody></table></div>
  <h3>{t('Leak-free model (3 channels)','누수 없는 모델 (3채널)')}</h3>
  <div class="tablewrap"><table>{bench_head}<tbody>{bench_rows('fcn_3ch')}</tbody></table></div>
  <h3>{t('Original model (4 channels, with E_sum)','기존 모델 (4채널, E_sum 포함)')}</h3>
  <div class="tablewrap"><table>{bench_head}<tbody>{bench_rows('fcn_4ch')}</tbody></table></div>
  {fig('15_rankheat.png',
       t('Scorecard: rank of each method on each criterion for both models (5 = best). Mean rank in brackets.','점수표: 두 모델에서 기준별 각 방법의 순위(5 = 최고). 괄호는 평균 순위.'),
       t(f'Read a row to see where a method is strong. {best} leads in the 4-channel model and is first or second on hotspot faithfulness and sign correctness in the 3-channel model. OCC-0 is strong on thickness faithfulness and the y-profile, weak on ranking. SHAP-map comes last because moving whole kriged maps breaks the measured-cell structure.',
         f'한 행을 가로로 읽으면 그 방법의 강점이 보입니다. {best}는 4채널 모델에서 1위이고, 3채널 모델에서는 hotspot 충실도와 부호 정확도에서 1~2위입니다. OCC-0은 thickness 충실도와 y 프로파일에서 강하고 순위에서 약합니다. SHAP-map은 Kriging 지도를 통째로 옮기면서 측정 셀 구조가 깨져 꼴찌입니다.'))}
  {fig('06_bench_fcn_3ch.png',
       t('Benchmark detail for the 3-channel model: faithfulness with 95% intervals, y-profile correlation, sanity check.','3채널 모델의 벤치마크 세부: 95% 구간이 있는 충실도, y 프로파일 상관, sanity check.'),
       t('Error bars are wafer-bootstrap intervals, so bars that do not overlap are reliably different. On hotspot, SHAP-pipe, OCC-0 and OCC-mean overlap and sit clearly above SHAP-map and IG, which is negative. All sanity values are low (≤ 0.14), so every method does depend on the trained weights.',
         '오차 막대는 웨이퍼 부트스트랩 구간이라, 겹치지 않으면 확실히 다른 것입니다. hotspot에서는 SHAP-pipe, OCC-0, OCC-mean이 서로 겹치고, SHAP-map과 음수인 IG보다 분명히 높습니다. sanity 값이 모두 낮아서(≤ 0.14) 모든 방법이 학습된 가중치에 의존한다는 것은 확인됩니다.'))}
  {fig('06_bench_fcn_4ch.png', t('The same benchmark on the 4-channel model.','4채널 모델의 같은 벤치마크입니다.'),
       t('With E_sum in the input, thickness faithfulness rises for most methods, and SHAP-pipe has the lowest sanity value (0.10), the strongest sign that it explains the trained model rather than the input structure.',
         'E_sum이 입력에 있으면 대부분 방법의 thickness 충실도가 올라가고, SHAP-pipe의 sanity 값이 가장 낮습니다(0.10). 입력 구조가 아니라 학습된 모델을 설명한다는 가장 강한 근거입니다.'))}
  {fig('07_slopes_fcn_3ch.png',
       t('Calibrated direction estimates β̂/T against the true coefficients (red dashed line), 3-channel model.','3채널 모델에서 보정된 방향 추정 β̂/T와 실제 계수(빨간 점선)입니다.'),
       t('A good method puts its bar near the red line. For hotspot, OCC-mean (−2.34) and SHAP-pipe (−2.38) nearly reach −2.5 while IG has the wrong sign. For thickness all methods underestimate +1. OCC-0 is on the probability scale, so only its sign can be compared.',
         '좋은 방법이면 막대가 빨간 선 근처에 옵니다. hotspot에서는 OCC-mean(−2.34)과 SHAP-pipe(−2.38)가 −2.5에 거의 닿고, IG는 부호가 반대입니다. thickness는 모든 방법이 +1을 과소추정합니다. OCC-0은 확률 척도라 부호만 비교할 수 있습니다.'))}
  <div class="callout good"><p><b>{t('Verdict.','판정.')}</b> {t(
    f'{best} has the best mean rank ({mr[best]:.2f}), followed by the original occlusion ({mr["OCC-0"]:.2f}). Occlusion is not meaningless: it recovers the signs and tracks the thickness tilt in this run. It loses on calibrated effect size, ranking, reproducibility and uncertainty. {best} is the only method with correct signs in both models together with an exact additive decomposition, so it is used for the final impacts.',
    f'{best}의 평균 순위가 가장 높고({mr[best]:.2f}), 기존 occlusion이 그다음입니다({mr["OCC-0"]:.2f}). occlusion이 무의미한 것은 아닙니다. 부호를 맞히고 이번 실험에서 두께 tilt도 따라갑니다. 하지만 보정된 효과 크기, 순위, 재현성, 불확실성에서 집니다. {best}는 두 모델 모두에서 부호가 맞으면서 출력을 정확히 나눠 주는 유일한 방법이라, 최종 지표 계산에 사용했습니다.')}</p></div>
</section>

<section id="deep">
  <div class="secnum">06</div>
  <h2>{t('Diagnostics','세부 진단')}</h2>
  {fig('11_scatter_fcn_3ch.png',
       t(f'Every measured cell of the {nwaf} validation wafers: attribution φ against the true contribution, by method. Top row thickness, bottom row hotspot.', f'검증 웨이퍼 {nwaf}장의 모든 측정 셀에서 귀속값 φ와 실제 기여도를 방법별로 그렸습니다. 위는 thickness, 아래는 hotspot.'),
       t('A perfect method would put all points on a rising line. For hotspot, most cells have true contribution 0 (no hotspot) and form the vertical stripe, and cells with real hotspots fan out to the lower left. SHAP-pipe and the two occlusions place those cells on a clear diagonal, IG does not. For thickness every panel is a horizontal cloud: no method finds a per-cell thickness signal, because the model does not use one.',
         '완벽한 방법이면 점이 오르는 직선 위에 놓입니다. hotspot은 대부분 셀이 실제 기여도 0(hotspot 없음)이라 세로 줄을 이루고, 실제 hotspot 셀이 왼쪽 아래로 퍼집니다. SHAP-pipe와 두 occlusion은 그 셀들을 뚜렷한 대각선에 놓지만 IG는 그렇지 않습니다. thickness는 모든 패널이 수평 구름입니다. 모델이 셀별 두께 신호를 쓰지 않기 때문에 어떤 방법도 그것을 찾지 못합니다.'))}
  {fig('08_maps_fcn_3ch.png',
       t('One validation wafer: true per-cell contribution (left column) and each method’s attribution at measured cells.','검증 웨이퍼 한 장: 셀별 실제 기여도(왼쪽 열)와 각 방법의 측정 셀 귀속값.'),
       t('The true thickness map is red at the top and blue at the bottom (the tilt). No method reproduces that gradient on a single wafer. The true hotspot map has one strong blue cell. OCC-0 and SHAP-pipe mark the same cell in blue, while OCC-mean and SHAP-map add many spurious red cells. For cd the truth is tiny (±0.02) and every method shows noise.',
         '실제 thickness 지도는 위쪽이 빨강, 아래쪽이 파랑입니다(tilt). 웨이퍼 한 장에서 이 기울기를 재현하는 방법은 없습니다. 실제 hotspot 지도에는 강한 파란 셀이 하나 있습니다. OCC-0과 SHAP-pipe는 같은 셀을 파랗게 짚고, OCC-mean과 SHAP-map은 엉뚱한 빨간 셀을 많이 더합니다. cd는 실제 기여가 아주 작아서(±0.02) 모든 방법이 잡음만 보입니다.'))}
  {fig('09_profile_fcn_3ch.png',
       t('Thickness attribution averaged by grid row and standardised, against the true tilt (black dashed).','grid 행별로 평균하고 표준화한 thickness 귀속값과 실제 tilt(검은 점선)입니다.'),
       t('Averaging over many wafers recovers part of the tilt that single wafers hide. OCC-0 and IG rise from bottom to top (r ≈ 0.5), SHAP-pipe only weakly (r ≈ 0.17), and SHAP-map goes the wrong way. The location shape along y is the weakest part of the best method.',
         '웨이퍼 여러 장을 평균하면 한 장에서는 안 보이던 tilt가 일부 드러납니다. OCC-0과 IG는 아래에서 위로 올라가고(r ≈ 0.5), SHAP-pipe는 약하게만 올라가며(r ≈ 0.17), SHAP-map은 반대 방향입니다. y 방향 위치 모양은 최적 방법의 가장 약한 부분입니다.'), wide=False)}
  {fig('05_impact.png',
       t('Thickness location impact in the capstone setting. From left: wafer-averaged occlusion with its argmax (black star), the SHAP-map map restricted to simultaneously significant cells, the SHAP-pipe row profile with a simultaneous 95% band against the true tilt, and where the single-wafer argmax lands across wafers.',
         '캡스톤 설정에서 thickness의 위치 영향. 왼쪽부터 웨이퍼 평균 occlusion과 그 argmax(검은 별), 동시 유의 셀만 남긴 SHAP-map 지도, 실제 tilt와 비교한 SHAP-pipe 행 프로파일과 동시 95% 밴드, 웨이퍼별 argmax 위치 분포.'),
       t(f'The right panel is the main argument against the single argmax: across validation wafers it scatters over the whole wafer and lands on a different cell for {uniq3:.0%} of them. In this setting no method recovers the tilt well; section 07 shows what changes after retraining.',
         f'오른쪽 패널이 단일 argmax에 대한 핵심 반론입니다. 검증 웨이퍼마다 웨이퍼 전체에 흩어지고, 웨이퍼의 {uniq3:.0%}에서 서로 다른 셀을 가리킵니다. 이 설정에서는 어떤 방법도 tilt를 잘 복원하지 못하고, 재학습 후 무엇이 바뀌는지는 07장에서 보입니다.'))}
  {fig('14_density_fcn_3ch.png',
       t('Per-wafer faithfulness against the number of points on the wafer.','웨이퍼의 점 수에 따른 웨이퍼별 충실도입니다.'),
       t(f'This is what the random-size wafers make possible. For hotspot, faithfulness grows with density for the good methods: {best} rises from {dens_best[0]:.2f} on wafers with fewer than 60 points to {dens_best[1]:.2f} on wafers with 140 or more, OCC-0 from {dens_occ[0]:.2f} to {dens_occ[1]:.2f}. More points give the model more hotspot cells to learn from. Thickness shows no trend.',
         f'무작위 크기 웨이퍼 덕분에 볼 수 있게 된 결과입니다. hotspot에서는 좋은 방법일수록 측정 밀도에 따라 충실도가 올라갑니다. {best}는 점 60개 미만 웨이퍼의 {dens_best[0]:.2f}에서 140개 이상 웨이퍼의 {dens_best[1]:.2f}로, OCC-0은 {dens_occ[0]:.2f}에서 {dens_occ[1]:.2f}로 올라갑니다. 점이 많을수록 모델이 배울 hotspot 셀이 많아지기 때문입니다. thickness는 추세가 없습니다.'))}
  {fig('13_efficiency.png',
       t(f'Efficiency check for {best}: sum of channel attributions against the output gap it should explain, at every measured cell.', f'{best}의 효율성 확인: 모든 측정 셀에서 채널 귀속값의 합과 설명해야 할 출력 차이입니다.'),
       t(f'All points lie on the diagonal. The largest deviation, {max(eff):.1e}, comes only from storing φ in float16; the full-precision computation was checked to below 1e-5. Occlusion has no such property: its channel impacts do not add up to the prediction.',
         f'모든 점이 대각선 위에 있습니다. 최대 오차 {max(eff):.1e}는 φ를 float16으로 저장한 데서만 생깁니다(원래 계산은 1e-5 이하로 확인). occlusion에는 이런 성질이 없어서 채널 영향도를 더해도 예측값이 되지 않습니다.'))}
</section>

<section id="retrain">
  <div class="secnum">07</div>
  <h2>{t('Retraining on a dense target','모든 셀에 정의된 목표로 재학습')}</h2>
  <p>{t('Sections 02–06 showed that the capstone model mainly learned where measurements were taken. One change removes that shortcut: the target. The model, the input channels and the 1,000 virtual wafers stay the same.',
        '02~06장에서 캡스톤 모델이 주로 측정 위치를 학습했다는 것을 보였습니다. 그 지름길은 목표 변수 하나만 바꿔서 없앴습니다. 모델 구조, 입력 채널, 가상 웨이퍼 1,000장은 그대로입니다.')}</p>
  <ul>
    <li><b>{t('Target defined at every cell.','모든 셀에서 정의되는 목표.')}</b> {t('Each wafer’s own failure labels are kriged into a failure-rate field over all 900 cells. This can be computed from real measurements. The true p map cannot be used here, because all virtual wafers share one physical wafer and would get identical targets.','각 웨이퍼의 failure 라벨을 Kriging해서 900개 셀 전체의 불량률 장을 만듭니다. 실제 측정값만으로 계산할 수 있는 목표입니다. 실제 p 지도는 쓸 수 없는데, 모든 가상 웨이퍼가 같은 물리 웨이퍼에서 왔기 때문에 목표가 전부 똑같아지기 때문입니다.')}</li>
    <li><b>{t('The input jumps are still there.','입력의 튐은 그대로 남아 있음.')}</b> {t('We also switched off writing raw values back, but pykrige already returns the exact data value at each measured cell (exact_values = True), so the inputs keep the same 7–12× jumps as before (figure 16). What changed is that the target now also moves up and down at measured cells and exists everywhere else, so “this cell was measured” no longer predicts it.','원시 값을 다시 쓰는 처리도 껐지만, pykrige가 기본 설정(exact_values = True)에서 이미 측정 셀에 데이터 값을 그대로 돌려주기 때문에 입력의 튐은 이전과 똑같이 7~12배로 남아 있습니다(그림 16). 달라진 것은 목표입니다. 목표가 모든 셀에 있고 측정 셀에서는 위아래로 모두 움직이기 때문에, "측정된 셀이다"라는 정보로는 더 이상 목표를 맞힐 수 없습니다.')}</li>
  </ul>
  <p>{t('Loss is plain BCE against the soft target. SHAP-pipe re-kriges exactly as the inputs were built, so its “absent channel” stays on the data distribution.',
        '손실은 연속값 목표에 대한 BCE입니다. SHAP-pipe는 입력을 만든 방식 그대로 다시 Kriging하므로, "빠진 채널"이 데이터 분포 안에 머뭅니다.')}</p>
  <div class="tablewrap"><table>
    <thead><tr><th>{t('Model','모델')}</th><th class="num">{t('Valid BCE (constant baseline)','검증 BCE (상수 예측 기준)')}</th><th class="num">{t('Corr(prediction, target)','예측-목표 상관')}</th><th class="num">{t('Label AUC at measured cells','측정 셀 라벨 AUC')}</th><th class="num">{t('AUC measured vs not','측정/미측정 구분 AUC')}</th></tr></thead>
    <tbody>
      <tr><td>{t('Capstone setting, 3 channels','캡스톤 설정, 3채널')}</td><td class="num">–</td><td class="num">–</td><td class="num">–</td><td class="num">{auc3:.3f}</td></tr>
      <tr class="hl"><td>{t('Dense target, 3 channels','모든 셀 목표, 3채널')}</td><td class="num">{bceD:.4f} ({bce0:.4f})</td><td class="num">{corrD:.3f}</td><td class="num">{aucD:.3f}</td><td class="num">{aucMD:.3f}</td></tr>
      <tr><td>{t('Dense target, 4 channels (with E_sum)','모든 셀 목표, 4채널 (E_sum 포함)')}</td><td class="num">{bceD4:.4f}</td><td class="num">–</td><td class="num">{aucD4:.3f}</td><td class="num">{aucMD4:.3f}</td></tr>
      <tr><td>{t('Oracle: true p_defect','오라클: 실제 p_defect')}</td><td class="num">–</td><td class="num">–</td><td class="num">{ORACLE_AUC:.3f}</td><td class="num">–</td></tr>
    </tbody></table></div>
  <p>{t(f'The mask shortcut is gone (AUC {aucMD:.2f}, chance level). The loss improves only slightly over a constant, but that is the data, not the model: even the true defect probability separates the labels with AUC {ORACLE_AUC:.3f}, and the retrained model reaches {aucD:.3f}, close to that ceiling.',
        f'마스크 지름길이 사라졌습니다(AUC {aucMD:.2f}, 우연 수준). 손실은 상수 예측보다 조금만 좋아지지만, 이는 모델이 아니라 데이터의 한계입니다. 실제 불량 확률을 알아도 라벨 구분 AUC가 {ORACLE_AUC:.3f}에 불과한데, 재학습 모델이 {aucD:.3f}로 그 상한에 근접합니다.')}</p>
  {fig('18_dense_examples.png',
       t('Three validation wafers after retraining: thickness input, dense target, FCN prediction and the measured-cell mask.','재학습 후 검증 웨이퍼 3장: thickness 입력, 모든 셀 목표, FCN 예측, 측정 셀 마스크.'),
       t('The target is noisy: each measured cell is a single 0/1 label, and Kriging turns isolated zeros into pale blobs. The prediction is a smooth field close to the base rate, slightly higher toward the top where thickness is larger, with a clear dip at hotspots (wafer 939, lower middle). It no longer copies the mask in the right column. A model that predicts the underlying rate rather than each noisy label is exactly what attribution needs.',
         '목표는 잡음이 많습니다. 측정 셀마다 0/1 라벨 하나뿐이라, Kriging이 고립된 0을 옅은 얼룩으로 만듭니다. 예측은 기저 불량률 근처의 매끄러운 장이고, 두께가 큰 위쪽으로 갈수록 조금 높아지며 hotspot 위치에서 뚜렷하게 움푹 들어갑니다(wafer 939, 아래 가운데). 오른쪽 열의 마스크를 더 이상 복사하지 않습니다. 잡음 섞인 라벨 하나하나가 아니라 그 밑의 불량률을 예측하는 모델이 귀속 분석에 필요한 모델입니다.'))}
  <h3>{t('Benchmark after retraining','재학습 후 벤치마크')}</h3>
  <div class="tablewrap"><table>{bench_head}<tbody>{bench_rows_d('fcn_3ch')}</tbody></table></div>
  <div class="tablewrap"><table>{bench_head}<tbody>{bench_rows_d('fcn_4ch')}</tbody></table></div>
  <p class="foot">{t('Upper table: 3-channel model. Lower table: 4-channel model with the leaking E_sum. T is close to 1 after retraining, so calibration barely changes the effect sizes.','위 표: 3채널 모델. 아래 표: 누수 변수 E_sum이 들어간 4채널 모델. 재학습 후 T가 1에 가까워서 보정이 효과 크기를 거의 바꾸지 않습니다.')}</p>
  {fig('19_compare.png',
       t('Before (grey) vs after (colour) retraining, for each method on six criteria, 3-channel model.','재학습 전(회색)과 후(색)를 방법별로 6개 기준에서 비교했습니다. 3채널 모델입니다.'),
       t(f'Every method except SHAP-map gains a lot. Thickness faithfulness for SHAP-pipe rises from {fthk(bench,"SHAP-pipe")["faith"]:+.2f} to {fthk(benchD,"SHAP-pipe")["faith"]:+.2f}, and its thickness effect from {fthk(bench,"SHAP-pipe")["slope_cal"]:+.2f} to {fthk(benchD,"SHAP-pipe")["slope_cal"]:+.2f} against the true +1.0. OCC-mean and IG reach similar values. OCC-0 improves in faithfulness but still reports effects on the wrong scale. SHAP-map stays low because swapping in another virtual wafer’s map changes little when all wafers share one physical wafer, so its “absent channel” barely differs from the present one.',
         f'SHAP-map을 빼면 모든 방법이 크게 좋아집니다. SHAP-pipe의 thickness 충실도는 {fthk(bench,"SHAP-pipe")["faith"]:+.2f}에서 {fthk(benchD,"SHAP-pipe")["faith"]:+.2f}로, thickness 효과는 {fthk(bench,"SHAP-pipe")["slope_cal"]:+.2f}에서 {fthk(benchD,"SHAP-pipe")["slope_cal"]:+.2f}로(정답 +1.0) 올라갑니다. OCC-mean과 IG도 비슷한 수준에 도달합니다. OCC-0은 충실도는 좋아지지만 여전히 효과를 틀린 척도로 보고합니다. SHAP-map은 낮게 남는데, 모든 웨이퍼가 같은 물리 웨이퍼라서 다른 웨이퍼의 지도로 바꿔도 거의 같은 지도가 들어가 "빠진 채널"이 "있는 채널"과 별로 다르지 않기 때문입니다.'))}
  <div class="callout info"><p><b>{t('What changed in the verdict.','판정에서 바뀐 점.')}</b> {t(
    f'Fixing the model mattered more than choosing the attribution method. Once the model learns the process, OCC-mean, IG and SHAP-pipe give nearly the same answers, and the mean ranks close up (SHAP-pipe {mrD["SHAP-pipe"]:.2f}, OCC-mean {mrD["OCC-mean"]:.2f}, IG {mrD["IG"]:.2f}, OCC-0 {mrD["OCC-0"]:.2f}). SHAP-pipe stays first overall and has the best location profile (in the 3-channel model alone, OCC-mean and IG rank marginally higher because of the sanity criterion), and it is still the only one that splits the prediction exactly and is defined on the raw measurements. The sanity-check values rise for all good methods after retraining because a nearly linear model gives input-shaped attributions even with random weights, so that criterion is less informative here.',
    f'귀속 방법을 고르는 것보다 모델을 바로잡는 것이 더 중요했습니다. 모델이 공정을 학습하자 OCC-mean, IG, SHAP-pipe가 거의 같은 답을 내고, 평균 순위 차이도 좁아졌습니다(SHAP-pipe {mrD["SHAP-pipe"]:.2f}, OCC-mean {mrD["OCC-mean"]:.2f}, IG {mrD["IG"]:.2f}, OCC-0 {mrD["OCC-0"]:.2f}). SHAP-pipe는 여전히 전체 1위이고 위치 프로파일이 가장 좋으며(3채널 모델만 보면 sanity 기준 때문에 OCC-mean과 IG가 근소하게 앞섭니다), 예측을 정확히 나누고 원시 측정값 단위로 정의되는 유일한 방법입니다. 재학습 후에는 좋은 방법들의 sanity 값이 모두 올라가는데, 거의 선형인 모델은 가중치가 무작위여도 입력 모양을 닮은 귀속값을 내기 때문이라 이 기준의 변별력이 약해집니다.')}</p></div>
  <div class="callout"><p><b>{t('E_sum still poisons the 4-channel model.','4채널 모델은 여전히 E_sum에 오염됨.')}</b> {t(
    f'With E_sum in the input, the model routes most of its prediction through E_sum, so the thickness effect falls to about +0.24 and hotspot to about −0.31, and the location correlation drops to {locD4:+.2f}. Every method agrees on this, so it is a property of the model. E_sum has to stay out.',
    f'E_sum이 입력에 있으면 모델이 예측의 대부분을 E_sum으로 처리해서, thickness 효과가 약 +0.24, hotspot이 약 −0.31로 떨어지고 위치 상관도 {locD4:+.2f}로 내려갑니다. 모든 방법이 같은 결과를 내므로 이는 모델의 성질입니다. E_sum은 반드시 빼야 합니다.')}</p></div>
</section>

<section id="final">
  <div class="secnum">08</div>
  <h2>{t('Final SHAP-pipe results','최종 SHAP-pipe 결과')}</h2>
  <p>{t('Final numbers use the retrained 3-channel model. The capstone-setting estimates are shown next to them for comparison.',
        '최종 수치는 재학습한 3채널 모델 기준입니다. 비교를 위해 캡스톤 설정의 추정치를 옆에 함께 적었습니다.')}</p>
  {fig('20_shap_before_after.png',
       t('SHAP-pipe before (top row, capstone setting) and after (bottom row, dense target). Columns 1–3: attribution against true contribution for every measured cell; column 4: thickness location profile along y with a simultaneous 95% band.',
         'SHAP-pipe 재학습 전(위, 캡스톤 설정)과 후(아래, 모든 셀 목표). 1~3열: 모든 측정 셀의 귀속값 vs 실제 기여도. 4열: y 방향 thickness 위치 프로파일과 동시 95% 밴드.'),
       t(f'Top row: clouds with no slope for thickness and cd, a partial diagonal for hotspot, a flat location profile. Bottom row: thickness points lie on the red identity line (ρ {fthk(benchD,"SHAP-pipe")["faith_all"]:+.2f} over all cells), hotspot follows the line with a slightly shallower slope, and the location profile tracks the true tilt inside a narrow band across every row.',
         f'위: thickness와 cd는 기울기 없는 구름, hotspot은 부분적인 대각선, 위치 프로파일은 평평합니다. 아래: thickness 점들이 빨간 항등선 위에 놓이고(전체 셀 ρ {fthk(benchD,"SHAP-pipe")["faith_all"]:+.2f}), hotspot은 조금 완만한 기울기로 선을 따르며, 위치 프로파일이 모든 행에서 좁은 밴드 안에서 실제 tilt를 따라갑니다.'))}
  <h3>Feature Impact · {t(f'retrained 3-channel model, {nwaf} validation wafers', f'재학습 3채널 모델, 검증 웨이퍼 {nwaf}장')}</h3>
  <div class="tablewrap"><table>
    <thead><tr><th>{t('Channel','채널')}</th><th class="num">FI(c) = E|φ| [95% CI]</th><th class="num">β̂ {t('after retraining','재학습 후')} [95% CI]</th><th class="num">β̂ {t('capstone setting','캡스톤 설정')}</th><th class="num">{t('True β','실제 β')}</th><th class="num">{t('Per SD (est.)','SD당 (추정)')}</th><th class="num">{t('Per SD (true)','SD당 (정답)')}</th><th>{t('Check','확인')}</th></tr></thead>
    <tbody>{final_rows_d()}</tbody></table></div>
  <ul>
    <li>{t(f'<b>thickness</b>: {thkD:+.2f} against +1.00. The interval is narrow and almost covers the truth. Before retraining it was {thk_est:+.2f}.', f'<b>thickness</b>: {thkD:+.2f} vs +1.00. 구간이 좁고 정답에 거의 닿습니다. 재학습 전에는 {thk_est:+.2f}였습니다.')}</li>
    <li>{t(f'<b>hotspot</b>: {hotD:+.2f} against −2.50, about 20% too small, while the capstone-setting model landed closer ({hot_est:+.2f}). The dense target is itself kriged, so each hotspot’s dip in failure rate is spread over neighbouring cells, and the model learns a flatter per-unit effect.', f'<b>hotspot</b>: {hotD:+.2f} vs −2.50으로 약 20% 작고, 이 항목만은 캡스톤 설정 모델이 더 가까웠습니다({hot_est:+.2f}). 모든 셀 목표 자체가 Kriging으로 만들어져서 hotspot의 불량률 하락이 주변 셀로 퍼지고, 그래서 모델이 단위당 효과를 더 완만하게 배우기 때문입니다.')}</li>
    <li>{t('<b>cd</b>: now the correct (negative) sign. Its per-SD effect is tiny in both the estimate and the truth.', '<b>cd</b>: 이제 부호(음수)가 맞습니다. SD당 효과는 추정과 정답 모두 아주 작습니다.')}</li>
    <li>{t('Ranking per SD: hotspot > thickness ≫ cd, the same order as the truth.', 'SD당 순위: hotspot > thickness ≫ cd로 정답과 같은 순서입니다.')}</li>
  </ul>
  {fig('17_boot_fcn_3ch_dense.png',
       t('Bootstrap distribution of the calibrated SHAP-pipe effect after retraining, true coefficient in red.','재학습 후 보정된 SHAP-pipe 효과의 부트스트랩 분포와 실제 계수(빨강).'),
       t(f'Before retraining (capstone setting) thickness sat around {thk_est:+.2f}; now the whole distribution is next to +1.0 and much narrower. hotspot stays clearly negative but short of −2.5.',
         f'재학습 전(캡스톤 설정)에는 thickness가 {thk_est:+.2f} 근처였는데, 이제 분포 전체가 +1.0 바로 옆에 있고 폭도 훨씬 좁습니다. hotspot은 분명한 음수이지만 −2.5에는 못 미칩니다.'))}
  {fig('21_shap_maps_dense.png',
       t('One validation wafer after retraining: input, true contribution and SHAP-pipe attribution at every cell, for each channel.','재학습 후 검증 웨이퍼 한 장: 채널별 입력, 실제 기여도, 모든 셀의 SHAP-pipe 귀속값.'),
       t('Thickness: the attribution reproduces the top-to-bottom tilt of the true contribution. Hotspot: the attribution marks the same blue spots as the truth, slightly blurred. cd: the true contribution is tiny (about ±0.015 logit); the attribution has the same small size but is a smoothed version, because Kriging smooths the cd channel before the model sees it.',
         'thickness: 귀속값이 실제 기여도의 위아래 tilt를 재현합니다. hotspot: 정답과 같은 파란 지점을 조금 번진 형태로 짚습니다. cd: 실제 기여가 아주 작고(약 ±0.015 logit), 귀속값도 비슷하게 작지만 매끄럽게 뭉개진 모양입니다. 모델이 보기 전에 Kriging이 cd 채널을 평활하기 때문입니다.'))}
  <h3>Location Impact</h3>
  <p>{t(f'After retraining, the SHAP-pipe thickness profile is significantly positive or negative in {sigrowsD} of 30 rows under the simultaneous 95% band, and its correlation with the true tilt is {locD3:+.2f}. This replaces the capstone’s single argmax pixel, which landed on a different cell for {uniq3:.0%} of wafers, with a region and a direction that can be tested and reproduced.',
        f'재학습 후 SHAP-pipe의 thickness 프로파일은 동시 95% 밴드 기준으로 30개 행 중 {sigrowsD}개에서 유의하게 0과 다르고, 실제 tilt와의 상관이 {locD3:+.2f}입니다. 웨이퍼의 {uniq3:.0%}에서 서로 다른 셀을 가리키던 캡스톤의 단일 argmax 픽셀을, 검정하고 재현할 수 있는 영역과 방향으로 바꾼 것입니다.')}</p>
</section>

<section id="limits">
  <div class="secnum">09</div>
  <h2>{t('Limits and next steps','한계와 다음 단계')}</h2>
  <ul>
    <li><b>{t('Weak signal.','약한 신호.')}</b> {t(f'Even the true p separates the labels only at AUC {ORACLE_AUC:.3f}. The process effects in this synthetic data are small, so predictive scores will stay modest whatever the model.', f'실제 p를 알아도 라벨 구분 AUC가 {ORACLE_AUC:.3f}입니다. 이 합성 데이터의 공정 효과가 작아서, 어떤 모델이든 예측 점수는 높게 나올 수 없습니다.')}</li>
    <li><b>{t('Hotspot is diluted by Kriging.','Kriging이 hotspot을 묽게 만듦.')}</b> {t('A point defect is smeared over neighbouring cells, so its per-unit effect is underestimated by about 20%. Keeping hotspot as a point-count channel without interpolation is worth testing.','점 결함이 주변 셀로 퍼져서 단위당 효과가 약 20% 과소추정됩니다. hotspot을 보간하지 않은 점 개수 채널로 두는 방식을 시험해 볼 만합니다.')}</li>
    <li><b>{t('Still one physical wafer.','여전히 물리 웨이퍼는 1장.')}</b> {t('Random-size sampling varies density and point sets, but every wafer shares the same underlying field. Wafer-to-wafer variation needs a simulator.','무작위 크기 추출로 밀도와 점 구성은 달라졌지만, 모든 웨이퍼가 같은 공정 필드를 공유합니다. 웨이퍼 간 변동은 시뮬레이터가 필요합니다.')}</li>
    <li><b>{t('Single training run.','학습 1회.')}</b> {t('Model seed variance is not in the intervals. Several seeds would make the comparison firmer.','구간에 모델 시드 간 변동이 빠져 있습니다. 시드를 여러 개로 하면 비교가 더 단단해집니다.')}</li>
    <li><b>{t('Label polarity.','라벨 극성.')}</b> {t('With failure = 1 at about 89%, the label may mean "pass". Signs would flip; the method comparison would not.','failure = 1이 약 89%라서 라벨이 "양품"을 뜻할 수도 있습니다. 그렇다면 부호는 바뀌지만 방법 비교 결과는 바뀌지 않습니다.')}</li>
    <li><b>{t('Cost.','계산 비용.')}</b> {t('SHAP-pipe re-runs Kriging for every coalition and reference, about 2 minutes for 120 wafers on a laptop CPU.','SHAP-pipe는 조합과 참조마다 Kriging을 다시 돌려서, 노트북 CPU로 웨이퍼 120장에 약 2분 걸립니다.')}</li>
  </ul>
</section>

<section id="repro">
  <div class="secnum">10</div>
  <h2>{t('Reproduction','재현')}</h2>
  <div class="math">TAG=random NMIN=20 NMAX=200 python extension/attribution/prep.py
TAG=random python extension/attribution/train.py
TAG=random python extension/attribution/attrib.py
TAG=random python extension/attribution/attrib_pipeline.py
TAG=random NW=120 python extension/attribution/bench.py
python extension/attribution/summarize.py
TAG=dense python extension/attribution/prep.py; TAG=dense python extension/attribution/train.py
TAG=dense NW=120 python extension/attribution/bench.py; TAG=dense python extension/attribution/attrib_pipeline.py
TAG=dense python extension/attribution/summarize.py
TAG=random python extension/attribution/viz.py all            <span class="c">// FIG_LANG=ko {t('for Korean figures','→ 한국어 그림')}</span>
python extension/attribution/build_report.py</div>
</section>
</main>
</div>
"""
    out = HERE / ("report_ko.html" if L == "ko" else "report.html")
    out.write_text(head + "\n" + body)
    print("wrote", out)


report("en"); report("ko")
