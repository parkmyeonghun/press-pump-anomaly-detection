"""
KAMP 3번 과제 - 최종 모델 학습·저장 (v7 설정 고정, 이상 라벨을 쓰지 않는 규칙)

확정 설정 (kamp_v7_experiments.py의 함수를 그대로 재사용 - 전처리·윈도우·모델 구조 동일)
  - 피처: v7과 동일 5개 = 원본 3채널(AI0/AI1_Vibration, AI2_Current) + Vib_Corr + Curr_P2P
  - 모델: CNN_AE, 증강 jitter05_scale, 점수 = 윈도우 평균 재구성오차(mean)
  - 임곗값: 정상 검증 점수의 99.5 분위수 (Q995)                  -> 이상 라벨 미사용
  - 지속성 K: 시드별로 "정상 검증 구간 오경보 버스트가 0이 되는 최소 K"를 구하고,
             시드 중 최댓값을 최종 K로 채택 (보수적)             -> 이상 라벨 미사용
  - 테스트셋은 위 규칙이 전부 정해진 뒤 평가에만 1회 사용

저장물 (out_dir)
  cnn_ae_seed{s}.keras   학습된 모델
  scaler.npz             MinMaxScaler 파라미터 + clip 범위 + 피처 순서 (추론 시 동일 전처리용)
  scores_seed{s}.npz     검증/테스트 점수 + 행 인덱스 + 버스트 ID (합성 이상 주입 검증에 재사용)
  final_config.json      임곗값·K·피처·주 시드 등 최종 규칙
  final_eval.csv         Q995 기준 K별 테스트 결과 (시드별, K 트레이드오프 표로 보고서에 사용)

사용법 (Colab, GPU 런타임) - 이 파일을 Kamp/scripts/ 에 올린 뒤
  python src/kamp_final_train.py
"""
import os, sys, json, glob, time, argparse

ap = argparse.ArgumentParser()
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ap.add_argument("--scripts_dir", default=HERE)
ap.add_argument("--data_dir", default=os.path.join(ROOT, "data"))
ap.add_argument("--orig_outlier", default=None, help="미지정 시 data_dir 안의 zip 자동 탐색")
ap.add_argument("--out_dir", default=os.path.join(ROOT, "outputs", "final"))
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--primary_seed", type=int, default=0,
                help="보고서·합성 이상 검증에 쓸 대표 시드 (테스트 결과 보고 고르지 말고 사전에 고정)")
ap.add_argument("--epochs", type=int, default=500)
ap.add_argument("--patience", type=int, default=80)
ap.add_argument("--batch", type=int, default=128)
ap.add_argument("--deterministic", action="store_true",
                help="TF op determinism 활성화 (GPU 비결정성 감소, 속도 저하 가능)")
ap.add_argument("--v7_scores_dir", default=os.path.join(ROOT, "outputs", "baselines", "scores"),
                help="v7 점수와 재현성 비교용 (없으면 건너뜀)")
args, _ = ap.parse_known_args()

sys.path.insert(0, args.scripts_dir)
import numpy as np, pandas as pd
import tensorflow as tf
if args.deterministic:
    tf.config.experimental.enable_op_determinism()
from sklearn.preprocessing import MinMaxScaler
import kamp_v7_experiments as k7

AUG, Q, CLIP = "jitter05_scale", 0.995, (-1.0, 3.0)
NF = k7.NF
os.makedirs(args.out_dir, exist_ok=True)
orig = args.orig_outlier or glob.glob(os.path.join(args.data_dir, "*.zip"))[0]

# ---------------------------------------------------------------------
# 1. 데이터 (v7과 완전히 동일한 경로)
# ---------------------------------------------------------------------
Xn, Xa, bid_n, bid_a = k7.load(args.data_dir, orig)
S = k7.build_splits(Xn, Xa, bid_n, bid_a)
Wn, Rn = k7.windows(Xn, bid_n, k7.TRAIN_END, len(Xn))
mv = (Rn >= k7.VAL_N[0]) & (Rn <= k7.VAL_N[1])
Rvn = Rn[mv]
bvn = bid_n[Rvn]
assert len(Rvn) == len(S["Wvn"]), "검증 윈도우 행 인덱스가 build_splits와 어긋남"
print("GPU:", tf.config.list_physical_devices("GPU"))
print(f"피처 {NF}개: {k7.ALL_FEAT}")
print(f"train {len(S['W_tr'])} / valid N {len(S['Wvn'])} (버스트 {len(np.unique(bvn))}) / "
      f"test N {len(S['Wtn'])} A {len(S['Wta'])}")

mm = MinMaxScaler().fit(S["W_tr"].reshape(-1, NF))
feat_std = mm.transform(S["W_tr"].reshape(-1, NF)).std(axis=0)
np.savez(os.path.join(args.out_dir, "scaler.npz"),
         data_min=mm.data_min_, data_max=mm.data_max_, scale=mm.scale_, min=mm.min_,
         clip=np.array(CLIP), features=np.array(k7.ALL_FEAT))


def prep(W):
    return np.clip(mm.transform(W.reshape(-1, NF)).reshape(W.shape), *CLIP).astype(np.float32)


def score(model, W):
    return np.square(W - model.predict(W, batch_size=512, verbose=0)).mean(axis=(1, 2))


Wtr, Wvn, Wva, Wtn, Wta = (prep(S[k]) for k in ["W_tr", "Wvn", "Wva", "Wtn", "Wta"])

# ---------------------------------------------------------------------
# 2. 시드별 학습 -> 저장 -> 검증 정상만으로 임곗값·K 결정
# ---------------------------------------------------------------------
per_seed = {}
for seed in args.seeds:
    t0 = time.time()
    tf.keras.utils.set_random_seed(seed)                 # v7 dl_scores와 같은 순서로 RNG 소비
    aug = k7.make_augment(k7.AUG_CONFIGS[AUG], feat_std)
    model = k7.build_cnn_ae()
    model.compile(optimizer=k7.optimizers.Adam(1e-3), loss="mse")
    cb = [k7.ReduceLROnPlateau(monitor="val_loss", factor=0.7, patience=50, verbose=0),
          k7.EarlyStopping(monitor="val_loss", min_delta=1e-6, patience=args.patience,
                           mode="min", restore_best_weights=True)]
    h = model.fit(k7.make_dataset(Wtr, aug, args.batch, seed), epochs=args.epochs,
                  validation_data=(Wvn, Wvn), callbacks=cb, verbose=0)
    model_path = os.path.join(args.out_dir, f"cnn_ae_seed{seed}.keras")
    model.save(model_path)

    sv, sva, stn, sta = (score(model, W) for W in [Wvn, Wva, Wtn, Wta])
    thr = float(np.quantile(sv, Q))                      # 정상 검증만 사용

    val_alarm = {}
    for K in k7.KS:
        p = k7.persistence(sv > thr, bvn, Rvn, K)
        val_alarm[K] = int(len(np.unique(bvn[p == 1])))
    zero_K = [K for K, a in val_alarm.items() if a == 0]
    if zero_K:
        K_val = min(zero_K)
    else:
        K_val = max(k7.KS)
        print(f"  [경고] seed{seed}: 검증 구간에서 어떤 K로도 오경보 0이 안 됨 -> K={K_val} 사용")

    np.savez_compressed(os.path.join(args.out_dir, f"scores_seed{seed}.npz"),
                        s_vn=sv, s_va=sva, s_tn=stn, s_ta=sta, thr=thr,
                        y_t=S["y_t"], row_t=S["row_t"], b_t=S["b_t"], row_vn=Rvn, b_vn=bvn)

    repro = None
    p7 = os.path.join(args.v7_scores_dir, f"s{seed}_{AUG}_CNN_AE.npz")
    if os.path.exists(p7):
        v7_sv = np.load(p7)["mean__Wvn"]
        if len(v7_sv) == len(sv):
            repro = float(np.corrcoef(v7_sv, sv)[0, 1])

    per_seed[seed] = dict(sv=sv, sva=sva, stn=stn, sta=sta, thr=thr, K_val=K_val,
                          val_alarm=val_alarm, epochs_run=len(h.history["loss"]),
                          best_val=float(min(h.history["val_loss"])), repro=repro,
                          model_path=model_path)
    print(f"seed{seed} ep={len(h.history['loss']):3d} {time.time() - t0:5.0f}s | thr={thr:.4g} | "
          f"검증 오경보버스트 " + " ".join(f"K{K}:{a}" for K, a in val_alarm.items()) +
          f" -> K_val={K_val}" + (f" | v7 대비 검증점수 상관 r={repro:.3f}" if repro is not None else ""),
          flush=True)

K_final = max(d["K_val"] for d in per_seed.values())
print(f"\n최종 K = {K_final} (시드별 K_val {[d['K_val'] for d in per_seed.values()]} 중 최댓값)")

# ---------------------------------------------------------------------
# 3. 규칙 확정 후 테스트 1회 평가 (Q995 전 K를 저장 - 트레이드오프 표용)
# ---------------------------------------------------------------------
rows = []
for seed, d in per_seed.items():
    s_t = np.r_[d["stn"], d["sta"]]
    for r in k7.evaluate_scores(s_t, d["sv"], d["sva"], S):
        if r["thr_mode"] != "Q995":
            continue
        rows.append(dict(seed=seed, is_final_K=(r["K"] == K_final),
                         normal_max_over_thr=round(float(d["stn"].max() / d["thr"]), 3),
                         anom_min_over_thr=round(float(d["sta"].min() / d["thr"]), 3), **r))
ev = pd.DataFrame(rows)
ev.to_csv(os.path.join(args.out_dir, "final_eval.csv"), index=False)

show = ["seed", "K", "normal_bursts_alarmed", "normal_bursts", "FP_quiet",
        "anom_bursts_detected", "anom_bursts", "delay_mean_s", "f1",
        "normal_max_over_thr", "anom_min_over_thr"]
print("\n=== 최종 규칙(Q995, K=%d) 테스트 결과 ===" % K_final)
print(ev[ev.is_final_K][show].to_string(index=False))
print("\n=== K 트레이드오프 (시드 평균) ===")
print(ev.groupby("K")[["normal_bursts_alarmed", "FP_quiet", "anom_bursts_detected",
                       "delay_mean_s", "f1"]].mean().round(3).to_string())

# ---------------------------------------------------------------------
# 4. 최종 규칙 저장
# ---------------------------------------------------------------------
cfg = dict(
    model="CNN_AE", aug=AUG, score="mean squared reconstruction error over window",
    features=list(k7.ALL_FEAT), seq=k7.SEQ, burst_gap_s=k7.GAP, hz=k7.HZ, clip=list(CLIP),
    scaler_file="scaler.npz",
    threshold_rule=f"quantile {Q} of normal-validation window scores (no anomaly labels)",
    K_rule="per seed: min K with 0 alarmed normal-validation bursts; final: max over seeds",
    K_final=int(K_final), primary_seed=args.primary_seed,
    splits=dict(train_end=k7.TRAIN_END, val_normal=k7.VAL_N, test_normal=k7.TEST_N,
                val_anom=k7.VAL_A, test_anom=k7.TEST_A),
    seeds={str(s): dict(model_file=os.path.basename(d["model_path"]), thr=d["thr"],
                        K_val=d["K_val"], val_alarmed_bursts_by_K={str(k): v for k, v in d["val_alarm"].items()},
                        epochs_run=d["epochs_run"], best_val=d["best_val"],
                        repro_corr_vs_v7=d["repro"]) for s, d in per_seed.items()},
)
with open(os.path.join(args.out_dir, "final_config.json"), "w", encoding="utf-8") as f:
    json.dump(cfg, f, ensure_ascii=False, indent=2)

print("\n완료. 저장 위치:", args.out_dir)
for f in sorted(os.listdir(args.out_dir)):
    print(" -", f)
