"""
KAMP 3번 과제 - 오경보와 실제 이상을 채널 기여도로 구분할 수 있는가 (탐색적 진단)

분석 묶음의 채널 기여도 표에서, 오경보 윈도우는 상부 진동(AI0)만 튀고 전류는 정상 수준이었던 반면
실제 이상은 전류 오차가 정상 중앙값의 100배 이상이었다. 이 차이가 윈도우 단위로도 분리되는지 확인한다.

주의: 이 분석은 테스트 라벨을 보고 하는 '진단'이다. 임곗값이나 K를 정하는 데 쓰지 않는다.
      보고서에는 "운영자가 경보를 1차로 거르는 단서"로만 서술하고, 이상 이벤트가 1건뿐이라는 한계를 함께 적는다.

비교 대상
  FA   : 정상 테스트 윈도우 중 원점수가 임곗값을 넘은 윈도우 (오경보 후보)
  REAL : 이상 테스트 윈도우 전체
각 채널의 (윈도우 채널 오차 / 정상 윈도우 채널 오차 중앙값) 을 비교해 AUC와 분위수를 출력한다.

산출물: final/analysis/gate_check.csv, gate_check.png
사용법:  python src/kamp_gate_check.py
"""
import os, sys, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kamp_common as kc

ap = argparse.ArgumentParser()
kc.add_common_args(ap)
args, _ = ap.parse_known_args()
OUT = os.path.join(args.final_dir, "analysis")
os.makedirs(OUT, exist_ok=True)

import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

ctx = kc.load_context(args)
k7, S = ctx.k7, ctx.S
FEAT = list(k7.ALL_FEAT)
Wtn, Wta = ctx.prep(S["Wtn"]), ctx.prep(S["Wta"])

rows, store = [], {}
for s in ctx.seeds:
    ctn = ctx.ch_err(ctx.models[s], Wtn)
    cta = ctx.ch_err(ctx.models[s], Wta)
    stn = ctn.mean(axis=1)
    ok = stn <= ctx.thr[s]
    base = np.median(ctn[ok], axis=0) + 1e-12
    fa = ctn[~ok] / base
    real = cta / base
    store[s] = (fa, real)
    for i, f in enumerate(FEAT):
        auc = roc_auc_score(np.r_[np.zeros(len(fa)), np.ones(len(real))], np.r_[fa[:, i], real[:, i]]) \
            if len(fa) else np.nan
        rows.append(dict(seed=s, channel=f, n_FA_windows=len(fa), n_REAL_windows=len(real),
                         FA_median=np.median(fa[:, i]) if len(fa) else np.nan,
                         FA_max=fa[:, i].max() if len(fa) else np.nan,
                         REAL_min=real[:, i].min(), REAL_p05=np.percentile(real[:, i], 5),
                         REAL_median=np.median(real[:, i]), AUC_FA_vs_REAL=auc))
res = pd.DataFrame(rows).round(3)
res.to_csv(os.path.join(OUT, "gate_check.csv"), index=False)
print("채널별: 오경보 후보(FA) vs 실제 이상(REAL) 윈도우의 '정상 중앙값 대비 오차 배수'")
for s in ctx.seeds:
    print(f"\n--- seed{s} (FA 윈도우 {res[res.seed == s].n_FA_windows.iloc[0]}개, REAL 윈도우 {len(store[s][1])}개)")
    print(res[res.seed == s].drop(columns=["seed", "n_FA_windows", "n_REAL_windows"]).to_string(index=False))
print("\n읽는 법: AUC 1.0 = 해당 채널 오차만으로 오경보와 실제 이상이 완전히 분리,"
      " REAL_min > FA_max 이면 윈도우 단위로도 겹치지 않음")

fig, axes = plt.subplots(1, len(FEAT), figsize=(3.0 * len(FEAT), 3.4))
fa_all = np.concatenate([store[s][0] for s in ctx.seeds])
real_all = np.concatenate([store[s][1] for s in ctx.seeds])
for i, ax in enumerate(axes):
    parts = [fa_all[:, i]] if len(fa_all) else []
    lab = ["false-alarm\nwindows"] if len(fa_all) else []
    ax.boxplot(parts + [real_all[:, i]], showfliers=False)
    ax.set_xticklabels(lab + ["real anomaly\nwindows"], fontsize=7)
    ax.set_yscale("log")
    ax.set_title(FEAT[i], fontsize=9)
axes[0].set_ylabel("error / normal median (log)")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "gate_check.png"), dpi=150)
print("\n완료:", OUT)
