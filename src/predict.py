"""
저장된 가중치(outputs/final/*.keras)로 테스트 예측결과를 생성한다. 재학습 없이 보고서의 최종 성능 수치를 재현한다.

입력: data/ (press_data_normal.csv, outlier_data.csv, 원본 zip), outputs/final/ (가중치, scaler.npz, final_config.json)
출력: outputs/test_predictions.csv
  set, source_row, timestamp, burst_id, label(0=정상, 1=이상),
  score(윈도우 평균 재구성오차), threshold, score_over_threshold, raw_exceed(임곗값 초과 여부),
  alarm_K{K}(연속 K개 윈도우 초과 시 경보) -- 대표 시드 기준, 나머지 시드는 *_seed{n} 열
콘솔에는 시드별 버스트 단위 성능(정상 버스트 오경보, 이상 버스트 탐지, 지연)을 출력한다.

실행:  python src/predict.py
"""
import os, sys, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kamp_common as kc

ap = argparse.ArgumentParser()
kc.add_common_args(ap)
ap.add_argument("--out", default=os.path.join(kc.ROOT, "outputs", "test_predictions.csv"))
args, _ = ap.parse_known_args()

import numpy as np, pandas as pd

ctx = kc.load_context(args)
k7, S, K = ctx.k7, ctx.S, ctx.K
y_t, row_t, b_t = S["y_t"], S["row_t"], S["b_t"]
Wt = ctx.prep(np.concatenate([S["Wtn"], S["Wta"]]))

ts_n, ts_a = ctx.n_raw.TimeStamp.values, ctx.ao_raw.TimeStamp.values
out = pd.DataFrame({"set": np.where(y_t == 0, "normal", "anomaly"), "source_row": row_t,
                    "timestamp": [ts_n[r] if y == 0 else ts_a[r] for r, y in zip(row_t, y_t)],
                    "burst_id": [f"N{b}" if y == 0 else f"A{b - 100000}" for b, y in zip(b_t, y_t)],
                    "label": y_t})
print(f"시드 {ctx.seeds}, 임곗값 규칙: {ctx.cfg['threshold_rule']}, K={K}")
for s in [ctx.primary] + [x for x in ctx.seeds if x != ctx.primary]:
    score = ctx.ch_err(ctx.models[s], Wt).mean(axis=1)
    alarm = k7.persistence(score > ctx.thr[s], b_t, row_t, K)
    na, nn, da, dn, dl = kc.burst_eval(alarm, y_t, b_t, row_t, k7.HZ)
    print(f"  seed{s}: 정상 버스트 오경보 {na}/{nn}, 이상 버스트 탐지 {da}/{dn}, 평균 지연 {dl:.2f}s")
    if s == ctx.primary:
        out["score"], out["threshold"] = score, ctx.thr[s]
        out["score_over_threshold"] = (score / ctx.thr[s]).round(4)
        out["raw_exceed"] = (score > ctx.thr[s]).astype(int)
        out[f"alarm_K{K}"] = alarm
    else:
        out[f"score_seed{s}"], out[f"alarm_K{K}_seed{s}"] = score, alarm
os.makedirs(os.path.dirname(args.out), exist_ok=True)
out.to_csv(args.out, index=False, encoding="utf-8-sig")
print(f"저장: {args.out} ({len(out)}행)")
