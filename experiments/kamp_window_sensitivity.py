"""
KAMP 3번 과제 - 윈도우 길이 민감도 (최종 규칙과 같은 프로토콜, 최종 5피처)

질문: 윈도우 20행(2초)이 최선인가? 윈도우를 줄이면 판정 가능한 버스트가 늘고 지연이 짧아지는가?
  - 버스트 중앙값 37행이라 20행 미만 버스트(정상 24.5%, 이상 38%)는 윈도우가 없어 판정 불가였다.
  - 윈도우를 줄이면 판정 범위와 지연이 개선될 수 있지만, 짧을수록 점수가 불안정해 오경보가 늘 수 있다.

모든 윈도우 길이를 최종 모델과 똑같이 학습·평가한다 (CNN_AE, 최종 5피처, jitter05_scale, mean 점수, Q995,
K는 시드별 정상 검증 오경보 0 최소 K의 최댓값). 이상 라벨은 임곗값·K 결정에 쓰지 않는다.
윈도우 길이는 CNN_AE 구조상 짝수여야 한다.

선택 기준(사전 고정): 검증 구간 지표(검증 AUC-PR, 검증 정상 오경보 0을 만족하는 K)와 판정 가능 버스트 수로 판단하고,
테스트 결과는 확인용으로만 본다. 같은 설정 재학습 편차(정상 버스트 오경보 0~4/91)보다 작은 차이는 차이로 보지 않는다.

산출물 (outputs/window/)
  window_sensitivity.csv      윈도우 길이 x 시드 x K 별 결과 (Q995)
  window_summary.csv          길이별 요약 (K=3 고정, 그리고 길이별 K_final)
지연은 두 가지로 적는다: delay_first_window_s(첫 윈도우 기준), delay_from_burst_start_s(버스트 시작 기준 = 앞의 값 + (윈도우-1)/10초)

사용법:  python src/kamp_window_sensitivity.py --data_dir <데이터 폴더> --windows 8 10 12 16 20
"""

import os, sys, glob, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

ap = argparse.ArgumentParser()
ap.add_argument("--scripts_dir", default=os.path.join(os.path.dirname(HERE), "src"))
ap.add_argument("--data_dir", default=os.path.join(ROOT, "data"))
ap.add_argument("--orig_outlier", default=None)
ap.add_argument("--out_dir", default=os.path.join(ROOT, "outputs", "window"))
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--windows", type=int, nargs="+", default=[8, 10, 12, 16, 20])
ap.add_argument("--epochs", type=int, default=500)
ap.add_argument("--patience", type=int, default=80)
ap.add_argument("--batch", type=int, default=128)
args, _ = ap.parse_known_args()
sys.path.insert(0, args.scripts_dir)
os.makedirs(args.out_dir, exist_ok=True)

import numpy as np, pandas as pd
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
import kamp_v7_experiments as k7

AUG, Q, CLIP = "jitter05_scale", 0.995, (-1.0, 3.0)
_z = glob.glob(os.path.join(args.data_dir, "*.zip"))
if not args.orig_outlier and not _z:
    sys.exit(f"원본 타임스탬프 zip을 찾지 못했습니다: {args.data_dir}\n--data_dir (데이터 3개가 있는 폴더)와 --orig_outlier (zip 경로)를 지정하세요. "
             "다른 스크립트(kamp_synth_inject.py 등)를 실행할 때 쓴 값과 같게 주면 됩니다.")
orig = args.orig_outlier or _z[0]
rows = []


def run_variant(W):
    name = f"W{W}"
    assert W % 2 == 0, "윈도우 길이는 짝수"
    k7.SEQ = W
    # k7의 피처 전역값을 바꾼다 (모델 빌더·로더가 호출 시점의 전역값을 읽음)
    k7.NEW_FEAT = ["Vib_Corr", "Curr_P2P"]
    k7.ALL_FEAT = k7.USE_COL + k7.NEW_FEAT
    k7.NF = len(k7.ALL_FEAT)
    NF = k7.NF
    Xn, Xa, bid_n, bid_a = k7.load(args.data_dir, orig)
    S = k7.build_splits(Xn, Xa, bid_n, bid_a)
    Wn, Rn = k7.windows(Xn, bid_n, k7.TRAIN_END, len(Xn))
    mv = (Rn >= k7.VAL_N[0]) & (Rn <= k7.VAL_N[1])
    Rvn = Rn[mv]
    bvn = bid_n[Rvn]
    assert len(Rvn) == len(S["Wvn"])
    mm = MinMaxScaler().fit(S["W_tr"].reshape(-1, NF))
    feat_std = mm.transform(S["W_tr"].reshape(-1, NF)).std(axis=0)
    prep = lambda W: np.clip(mm.transform(W.reshape(-1, NF)).reshape(W.shape), *CLIP).astype(np.float32)
    Wtr, Wvn, Wva, Wtn, Wta = (prep(S[k]) for k in ["W_tr", "Wvn", "Wva", "Wtn", "Wta"])
    print(f"\n=== 윈도우 {W}행: 피처 {NF}개", flush=True)
    per_seed = {}
    for seed in args.seeds:
        t0 = time.time()
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(seed)
        aug = k7.make_augment(k7.AUG_CONFIGS[AUG], feat_std)
        model = k7.build_cnn_ae()
        model.compile(optimizer=k7.optimizers.Adam(1e-3), loss="mse")
        cb = [k7.ReduceLROnPlateau(monitor="val_loss", factor=0.7, patience=50, verbose=0),
              k7.EarlyStopping(monitor="val_loss", min_delta=1e-6, patience=args.patience,
                               mode="min", restore_best_weights=True)]
        h = model.fit(k7.make_dataset(Wtr, aug, args.batch, seed), epochs=args.epochs,
                      validation_data=(Wvn, Wvn), callbacks=cb, verbose=0)
        sc = lambda W: np.square(W - model.predict(W, batch_size=512, verbose=0)).mean(axis=(1, 2))
        sv, sva, stn, sta = sc(Wvn), sc(Wva), sc(Wtn), sc(Wta)
        thr = float(np.quantile(sv, Q))
        val_alarm = {K: len(np.unique(bvn[k7.persistence(sv > thr, bvn, Rvn, K) == 1])) for K in k7.KS}
        zero = [K for K, a in val_alarm.items() if a == 0]
        K_val = min(zero) if zero else max(k7.KS)
        per_seed[seed] = K_val
        res = k7.evaluate_scores(np.r_[stn, sta], sv, sva, S)
        for r in res:
            if r["thr_mode"] != "Q995":
                continue
            rows.append(dict(variant=name, window=W, n_windows_test=len(stn) + len(sta), n_features=NF, seed=seed,
                             val_auc_pr=float(__import__("sklearn.metrics", fromlist=["x"]).average_precision_score(
                                 np.r_[np.zeros(len(sv)), np.ones(len(sva))], np.r_[sv, sva])),
                             delay_from_burst_start_s=float(r["delay_mean_s"]) + (W - 1) / 10.0, K_val=K_val, epochs_run=len(h.history["loss"]),
                             normal_max_over_thr=float(stn.max() / thr), anom_min_over_thr=float(sta.min() / thr), **r))
        print(f"  seed{seed} ep={len(h.history['loss'])} {time.time() - t0:.0f}s thr={thr:.4g} K_val={K_val} "
              f"| 정상max/thr={stn.max() / thr:.2f} 이상min/thr={sta.min() / thr:.2f}", flush=True)
    return per_seed


for W in args.windows:
    run_variant(W)

df = pd.DataFrame(rows)
df.round(4).to_csv(os.path.join(args.out_dir, "window_sensitivity.csv"), index=False)


def summarize(df, fixedK=None):
    out = []
    for v, g in df.groupby("variant", sort=False):
        K = int(fixedK if fixedK else g.K_val.max())
        t = g[g.K == K].sort_values("seed")
        out.append(dict(variant=v, window=int(t.window.iloc[0]), n_windows_test=int(t.n_windows_test.iloc[0]), K=K,
                        val_auc_pr_mean=t.val_auc_pr.mean(), delay_from_start_s=t.delay_from_burst_start_s.mean(),
                        auc_pr_mean=t.auc_pr.mean(),
                        normal_alarmed_per_seed="/".join(str(int(x)) for x in t.normal_bursts_alarmed),
                        normal_alarmed_mean=t.normal_bursts_alarmed.mean(), normal_bursts=int(t.normal_bursts.iloc[0]),
                        FP_quiet_sum=int(t.FP_quiet.sum()),
                        anom_detected_min=int(t.anom_bursts_detected.min()), anom_bursts=int(t.anom_bursts.iloc[0]),
                        delay_s=t.delay_mean_s.mean(),
                        normal_max_over_thr="/".join(f"{x:.2f}" for x in t.normal_max_over_thr),
                        anom_min_over_thr="/".join(f"{x:.2f}" for x in t.anom_min_over_thr),
                        K_val_per_seed="/".join(str(int(x)) for x in t.K_val)))
    return pd.DataFrame(out)


s3 = summarize(df, fixedK=3); s3["rule"] = "K=3 고정"
sk = summarize(df); sk["rule"] = "변형별 K_final(정상 검증 기준 최댓값)"
summ = pd.concat([s3, sk], ignore_index=True).round(3)
summ.to_csv(os.path.join(args.out_dir, "window_summary.csv"), index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250)
print("\n=== 요약 (Q995, 시드별 값은 '/'로 구분) ===")
print(summ.to_string(index=False))
print("\n해석 기준: 변형 간 정상 버스트 오경보 수 차이가 같은 설정 재학습의 편차(관측 0~4/91)보다 작으면 '차이 없음'.")
print("완료:", args.out_dir)
