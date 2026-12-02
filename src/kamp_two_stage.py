"""
KAMP 3번 과제 - 탐색적 확장: (A) 채널별 단독 탐지기 / 전류 확인 규칙, (B) 짧은 버스트(20행 미만) 대응

배경
  - 채널 기여도 진단에서 오경보는 진동 채널만, 실제 이상은 전류 채널이 크게 무너지는 패턴이 나왔다.
  - 20행 미만 버스트는 윈도우가 만들어지지 않아 지금까지 평가에서 빠졌다 (정상 24.5%, 이상 38%).

원칙: 모든 임곗값은 이상 라벨 없이 정한다.
  (A) 채널별 임곗값 = 정상 검증 구간 해당 채널 오차의 분위수.  전류 확인 임곗값도 정상 검증 구간에서만 산정.
  (B) 행 단위 임곗값 = 정상 학습 구간(0~14999행) 전류 절댓값의 분위수.
  테스트는 각 규칙에 대해 한 번만 평가한다. 단, 이 확장 아이디어 자체가 테스트 진단에서 나왔으므로
  보고서에는 '탐색적 확장(사후 진단에서 착안)'으로 표기한다. 최종 모델의 규칙(Q995, K)은 바꾸지 않는다.

(A) 비교 대상 (K = 1, 최종 K)
  total                 최종 규칙 (5채널 평균 점수 > Q995)
  ch:<채널>             그 채널 오차만으로 Q995 단독 탐지
  total+curr_gate_<q>   total 초과 AND 전류 채널 오차 > 정상 검증 전류 오차의 q 분위수(Q99, Q995, max)
산출물: final/analysis/two_stage_A.csv, short_burst_B.csv
사용법:  python src/kamp_two_stage.py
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

ctx = kc.load_context(args)
k7, S, K = ctx.k7, ctx.S, ctx.K
FEAT, HZ = list(k7.ALL_FEAT), k7.HZ
CI = FEAT.index("AI2_Current")
y_t, b_t, row_t = S["y_t"], S["b_t"], S["row_t"]
Wvn, Wtn, Wta = (ctx.prep(S[k]) for k in ["Wvn", "Wtn", "Wta"])

# ---------------------------------------------------------------------
# (A) 채널별 단독 탐지기와 전류 확인 규칙
# ---------------------------------------------------------------------
rows = []
for s in ctx.seeds:
    m = ctx.models[s]
    cv, ct = ctx.ch_err(m, Wvn), np.r_[ctx.ch_err(m, Wtn), ctx.ch_err(m, Wta)]
    tot_t = ct.mean(axis=1)
    dets = {"total (final rule)": tot_t > ctx.thr[s]}
    for i, f in enumerate(FEAT):
        dets[f"ch:{f}"] = ct[:, i] > np.quantile(cv[:, i], 0.995)
    for qn, g in [("Q99", np.quantile(cv[:, CI], 0.99)), ("Q995", np.quantile(cv[:, CI], 0.995)),
                  ("max", cv[:, CI].max())]:
        dets[f"total+curr_gate_{qn}"] = (tot_t > ctx.thr[s]) & (ct[:, CI] > g)
    for name, raw in dets.items():
        for k in sorted({1, K}):
            p = k7.persistence(raw, b_t, row_t, k)
            na, nn, da, dn, dl = kc.burst_eval(p, y_t, b_t, row_t, HZ)
            rows.append(dict(seed=s, detector=name, K=k, normal_alarmed=na, normal_bursts=nn,
                             anom_detected=da, anom_bursts=dn, delay_s=dl))
A = pd.DataFrame(rows)
A.round(3).to_csv(os.path.join(OUT, "two_stage_A.csv"), index=False)
for k in sorted({1, K}):
    t = A[A.K == k].groupby("detector", sort=False).agg(
        normal_alarmed_mean=("normal_alarmed", "mean"), normal_alarmed_max=("normal_alarmed", "max"),
        anom_detected_min=("anom_detected", "min"), delay_s=("delay_s", "mean"))
    print(f"\n[A] K={k}  (정상 버스트 {A.normal_bursts.iloc[0]}개 중 오경보 / 이상 버스트 {A.anom_bursts.iloc[0]}개 중 탐지, 3시드)")
    print(t.round(2).to_string())

# ---------------------------------------------------------------------
# (B) 짧은 버스트: 행 단위 전류 규칙 (윈도우 없이)
# ---------------------------------------------------------------------
cur_n = np.abs(ctx.n_raw.AI2_Current.values.astype(float))
cur_a = np.abs(ctx.ao_raw.AI2_Current.values.astype(float))
bn, ba = ctx.bid_n, ctx.bid_a


def short_bursts(bid, lo=0):
    out = []
    for b in np.unique(bid):
        idx = np.where(bid == b)[0]
        if len(idx) < k7.SEQ and idx[0] >= lo:
            out.append(idx)
    return out


def has_run(flag, k):
    run = 0
    for v in flag:
        run = run + 1 if v else 0
        if run >= k:
            return True
    return False


sn = short_bursts(bn, k7.TRAIN_END)      # 학습에 쓰이지 않은 구간의 정상 짧은 버스트
sa = short_bursts(ba)
rows = []
for q in [0.99, 0.999, 0.9999]:
    th = np.quantile(cur_n[:k7.TRAIN_END], q)
    for kr in [1, 2, 3]:
        fa = sum(has_run(cur_n[i] > th, kr) for i in sn)
        dt = sum(has_run(cur_a[i] > th, kr) for i in sa)
        rows.append(dict(row_quantile=q, row_threshold=round(float(th), 2), K_rows=kr,
                         normal_short_bursts=len(sn), normal_alarmed=fa,
                         anomaly_short_bursts=len(sa), anomaly_detected=dt))
B = pd.DataFrame(rows)
B.to_csv(os.path.join(OUT, "short_burst_B.csv"), index=False)
print(f"\n[B] 20행 미만 버스트 행 단위 전류 규칙 (임곗값은 정상 학습 구간 전류 절댓값의 분위수)")
print(B.to_string(index=False))
print("\n완료:", OUT)
