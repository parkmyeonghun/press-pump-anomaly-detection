"""
KAMP 3번 과제 - 입력 피처 구성 비교 (최종 규칙과 같은 프로토콜, 3시드)

질문: 파생 피처(Vib_Corr, Curr_P2P)가 실제로 도움이 되는가? 원신호 3채널만으로도 충분한가?
  raw3      원신호 3채널 (AI0_Vibration, AI1_Vibration, AI2_Current)
  vib_corr  raw3 + Vib_Corr
  curr_p2p  raw3 + Curr_P2P
  final5    raw3 + Vib_Corr + Curr_P2P  (최종 모델의 피처)

모든 변형을 최종 모델과 똑같이 학습·평가한다 (CNN_AE, jitter05_scale, mean 점수, Q995 임곗값,
K는 시드별 정상 검증 오경보 0 최소 K의 최댓값). 이상 라벨은 임곗값·K 결정에 쓰지 않는다.
같은 설정을 다시 학습해도 오경보 수가 시드·실행에 따라 달라지므로(관측 범위 0~4/91),
변형 간 차이가 이 편차보다 클 때만 의미 있는 차이로 본다. final5도 여기서 다시 학습해 같은 조건으로 비교한다.

산출물 (outputs/ablation/)
  ablation_features.csv      변형 x 시드 x K 별 테스트 결과 (Q995)
  ablation_summary.csv       변형별 요약 (K=3 고정, 그리고 변형 자체의 K_final)

사용법:  python src/kamp_ablation_features.py                       (raw3, final5)
         python src/kamp_ablation_features.py --variants raw3 vib_corr curr_p2p final5
소요 시간: 변형 1개 x 시드 3개 x epoch 500 기준 T4에서 약 8분
"""
import os, sys, glob, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
VARIANTS = {"raw3": [], "vib_corr": ["Vib_Corr"], "curr_p2p": ["Curr_P2P"], "final5": ["Vib_Corr", "Curr_P2P"]}

ap = argparse.ArgumentParser()
ap.add_argument("--scripts_dir", default=HERE)
ap.add_argument("--data_dir", default=os.path.join(ROOT, "data"))
ap.add_argument("--orig_outlier", default=None)
ap.add_argument("--out_dir", default=os.path.join(ROOT, "outputs", "ablation"))
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--variants", nargs="+", default=["raw3", "final5"], choices=list(VARIANTS))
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
orig = args.orig_outlier or glob.glob(os.path.join(args.data_dir, "*.zip"))[0]
rows = []


def run_variant(name):
    # k7의 피처 전역값을 바꾼다 (모델 빌더·로더가 호출 시점의 전역값을 읽음)
    k7.NEW_FEAT = list(VARIANTS[name])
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
    print(f"\n=== 변형 {name}: 피처 {NF}개 {k7.ALL_FEAT}", flush=True)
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
            rows.append(dict(variant=name, n_features=NF, seed=seed, K_val=K_val, epochs_run=len(h.history["loss"]),
                             normal_max_over_thr=float(stn.max() / thr), anom_min_over_thr=float(sta.min() / thr), **r))
        print(f"  seed{seed} ep={len(h.history['loss'])} {time.time() - t0:.0f}s thr={thr:.4g} K_val={K_val} "
              f"| 정상max/thr={stn.max() / thr:.2f} 이상min/thr={sta.min() / thr:.2f}", flush=True)
    return per_seed


for v in args.variants:
    run_variant(v)

df = pd.DataFrame(rows)
df.round(4).to_csv(os.path.join(args.out_dir, "ablation_features.csv"), index=False)


def summarize(df, fixedK=None):
    out = []
    for v, g in df.groupby("variant", sort=False):
        K = int(fixedK if fixedK else g.K_val.max())
        t = g[g.K == K].sort_values("seed")
        out.append(dict(variant=v, n_features=int(t.n_features.iloc[0]), K=K,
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
summ.to_csv(os.path.join(args.out_dir, "ablation_summary.csv"), index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250)
print("\n=== 요약 (Q995, 시드별 값은 '/'로 구분) ===")
print(summ.to_string(index=False))
print("\n해석 기준: 변형 간 정상 버스트 오경보 수 차이가 같은 설정 재학습의 편차(관측 0~4/91)보다 작으면 '차이 없음'.")
print("완료:", args.out_dir)
