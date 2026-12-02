"""
KAMP 3번 과제 - E단계 1: 배포 모델 학습 (정상 전체, 윈도우 10행, 시드 3개)

사전 고정 (결과를 보기 전에 정함, 결정 기록 2 참고)
  - 모델/학습: 블록 CV와 동일 (CNN_AE, 5피처, jitter05_scale, 최대 500 epoch, patience 80, batch 128)
  - 학습 데이터: 정상 버스트 중 길이 >= SEQ 전부 (블록 CV 경계에서 버린 16개도 포함: 배포 모델에는 경계가 없다)
  - 분할: 시간순으로 놓고 5개마다 1개 = 보정 세트(20%), 나머지 80% 학습  (블록 CV와 같은 규칙)
  - 임곗값 = 보정 버스트 점수(윈도우 점수의 버스트 내 최댓값)의 Q995, K=1
  - 시드 0, 1, 2 모두 학습·보고. 대표 시드 = 0 (사전 고정). 결과를 보고 다시 학습하지 않는다.
  - 이상 버스트는 학습·임곗값에 쓰지 않고, 학습이 끝난 뒤 판정 가능한 것만 점수를 낸다.
  - 정상 버스트의 평가는 블록 CV의 폴드 밖 점수를 쓴다(이 스크립트는 정상 점수를 평가용으로 내지 않는다).

실행 (Kaggle/Colab GPU):
  python kamp_step3_deploy.py --data_dir <데이터 폴더> --orig_outlier <ms 타임스탬프 원본 csv> \
      --step0_dir <step0> --out_dir <출력 폴더>
  빠른 동작 확인: --seeds 0 --epochs 2 --out_dir <임시 폴더>

kamp_step1_blockcv.py(CNNFold, burst_windows)와 kamp_v7_experiments.py를 같은 폴더에서 불러온다.
"""
import os, sys, glob, json, argparse, time, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
HZ = 10.0
CAL_EVERY = 5
MAIN_Q = 0.995


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scripts_dir", default=os.path.join(os.path.dirname(HERE), "src"))
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--orig_outlier", default=None)
    ap.add_argument("--step0_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--seq", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--patience", type=int, default=80)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--deterministic", action="store_true", help="tf op determinism (느려질 수 있음)")
    ap.add_argument("--rep_seed", type=int, default=0, help="대표 시드 (사전 고정: 0)")
    args = ap.parse_args()
    assert args.seq % 2 == 0, "CNN 구조상 윈도우 길이는 짝수여야 합니다"
    os.makedirs(os.path.join(args.out_dir, "models"), exist_ok=True)

    sys.path.insert(0, args.scripts_dir)
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import tensorflow as tf
    import kamp_step1_blockcv as bc
    import kamp_v7_experiments as k7
    bc.SEQ = args.seq           # burst_windows가 모듈 전역 SEQ를 쓴다
    k7.SEQ = args.seq           # build_cnn_ae가 모듈 전역 SEQ로 입력 크기를 정한다
    if args.deterministic:
        tf.config.experimental.enable_op_determinism()
    print("GPU:", tf.config.list_physical_devices("GPU"))

    # ---- 버스트 표 (0단계 산출물)
    bt = pd.read_csv(os.path.join(args.step0_dir, "burst_table.csv"))
    bt["purged"] = bt.purged.astype(str).str.lower().eq("true")
    nb = bt[(bt.file == "normal") & (bt.length >= args.seq)].sort_values("start").reset_index(drop=True)
    ab = bt[(bt.file == "anomaly") & (bt.length >= args.seq)].sort_values("start").reset_index(drop=True)
    cal_mask = (np.arange(len(nb)) % CAL_EVERY) == CAL_EVERY - 1
    fit, cal = nb[~cal_mask], nb[cal_mask]
    print(f"윈도우 {args.seq}행 | 정상 {len(nb)}버스트(학습 {len(fit)}, 보정 {len(cal)}) | "
          f"이상 판정 가능 {len(ab)}/{int((bt.file == 'anomaly').sum())}")

    # ---- 윈도우 (블록 CV와 같은 전처리)
    orig = args.orig_outlier or glob.glob(os.path.join(args.data_dir, "*.zip"))[0]
    Xn, Xa, _, _ = k7.load(args.data_dir, orig)
    WIN = {}
    for df, X in [(nb, Xn), (ab, Xa)]:
        for r in df.itertuples():
            WIN[(r.file, r.burst_id)] = bc.burst_windows(X, r.start, r.end)
    key = lambda df: list(zip(df.file, df.burst_id))

    rows, cfg_seeds = [], {}
    for seed in args.seeds:
        t0 = time.time()
        cnn = bc.CNNFold(k7, WIN, key(fit), key(cal), seed, args)
        cnn.save(os.path.join(args.out_dir, "models", f"CNN_AE_deploy_s{seed}"))
        s_c, _, own_c, _ = cnn.window_scores(key(cal))
        cal_scores = pd.Series(s_c).groupby(own_c).max().to_numpy()
        thr = float(np.quantile(cal_scores, MAIN_Q))
        s, ch, own, pos = cnn.window_scores(key(ab))
        # 행 단위 예측 파일용: 이상 버스트의 윈도우 점수 저장 (1단계 windows/*.npz와 같은 형식)
        np.savez_compressed(os.path.join(args.out_dir, "models", f"CNN_AE_deploy_s{seed}_anom_windows.npz"),
                            thr=thr, anom_score=s, anom_ch=ch, anom_owner=own, anom_pos=pos,
                            anom_burst=ab.burst_id.to_numpy())
        for i, r in enumerate(ab.itertuples()):
            m = own == i
            sc = float(s[m].max())
            hit = pos[m][s[m] > thr]
            rows.append(dict(seed=seed, file=r.file, burst_id=r.burst_id, start=r.start, end=r.end,
                             length=r.length, state=r.state, score=sc, threshold=thr, ratio=sc / thr,
                             alarm=bool(sc > thr), alarm_s=(hit.min() + 1) / HZ if len(hit) else np.nan))
        cfg_seeds[seed] = dict(threshold=thr, epochs_run=int(cnn.epochs_run), best_val=float(cnn.best_val),
                               n_fit_windows=int(cnn.n_fit_windows), sec=round(time.time() - t0, 1))
        d = pd.DataFrame([x for x in rows if x["seed"] == seed])
        print(f"시드 {seed} | {cfg_seeds[seed]['sec']:.0f}s | epoch {cnn.epochs_run} | 임곗값 {thr:.5f} | "
              f"이상 탐지 {int(d.alarm.sum())}/{len(d)} | 최소 점수비 {d.ratio.min():.2f} | "
              f"경보 시점 중앙값 {d.alarm_s.median():.2f}초", flush=True)
        tf.keras.backend.clear_session()

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(args.out_dir, "deploy_anomaly_scores.csv"), index=False)
    json.dump(dict(seq=args.seq, seeds=args.seeds, representative_seed=args.rep_seed, n_normal=len(nb), n_fit=len(fit),
                   n_cal=len(cal), n_anomaly_judged=len(ab), cal_every=CAL_EVERY, main_q=MAIN_Q,
                   epochs=args.epochs, patience=args.patience, batch=args.batch, per_seed=cfg_seeds),
              open(os.path.join(args.out_dir, "deploy_config.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("저장 완료:", args.out_dir)


if __name__ == "__main__":
    main()
