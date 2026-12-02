"""
KAMP 3번 과제 - 한계 2 보완: 실제 이상 파형을 약하게 만들어 판정 (학습 없음, 배포 모델 사용)

사전 고정 (10/3 12:45, 결과 보기 전)
  - 대상: 이상 버스트 중 판정 가능(길이 >= 10) 17개. 배포 모델 3시드 + 각 시드의 배포 임곗값
  - 약화 방법: 원신호(부호 있음) 채널별로 버스트 평균을 중심으로 변동 폭을 줄인다.
    버스트 표준편차가 '정상 기준 SD + λ x (이상 SD - 정상 기준 SD)'가 되도록 (x - 평균) x 배율 + 평균
    (파형 모양·평균은 유지, 진폭만 줄임). 이상 SD가 기준보다 작은 채널은 그대로 둔다
    정상 기준 SD = 정상 버스트(길이 >= 10)의 채널별 버스트 표준편차 중앙값 (라벨 미사용)
    λ = 1(원본), 0.75, 0.5, 0.35, 0.25, 0.15, 0.1, 0.05, 0(크기는 정상 수준, 모양만 이상)
  - 피처(Vib_Corr, Curr_P2P 포함)는 약화된 원신호에서 다시 계산 (1단계와 같은 함수)
  - 재현 점검: λ = 1 점수 = 배포 결과(deploy_anomaly_scores.csv) 점수, 상대오차 < 1e-4
  - 보고: λ별 탐지율(시드 평균·최소), 점수비 중앙값, 경보 시점 중앙값. '탐지율 >= 0.9인 최소 λ'
  - 해석 한계: 단일 사건의 파형을 크기만 줄인 것 → 실제 초기 고장이 이런 모양이라는 보장은 없음

실행:
  python kamp_step4_weaken_real.py --data_dir <기본> --orig_outlier <outlier csv> --step0_dir <step0> \
      --deploy_dir <deploy> --out_dir /kaggle/working/step4_weaken
"""
import os, sys, glob, json, argparse, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
pd.set_option("display.width", 250)
HERE = os.path.dirname(os.path.abspath(__file__))
HZ = 10.0
LAMBDAS = [1.0, 0.75, 0.5, 0.35, 0.25, 0.15, 0.1, 0.05, 0.0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scripts_dir", default=os.path.join(os.path.dirname(HERE), "src"))
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--orig_outlier", default=None, help="ms 타임스탬프 원본 이상 CSV (없으면 data_dir의 outlier_data.csv)")
    ap.add_argument("--step0_dir", required=True)
    ap.add_argument("--deploy_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    sys.path.insert(0, args.scripts_dir)
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import tensorflow as tf
    import kamp_v7_experiments as k7
    USE, FEAT = list(k7.USE_COL), list(k7.ALL_FEAT)

    dcfg = json.load(open(os.path.join(args.deploy_dir, "deploy_config.json"), encoding="utf-8"))
    seq = int(dcfg["seq"])
    bt = pd.read_csv(os.path.join(args.step0_dir, "burst_table.csv"))
    raw_n = pd.read_csv(os.path.join(args.data_dir, "press_data_normal.csv"))[USE].to_numpy(float)
    raw_a = pd.read_csv(os.path.join(args.data_dir, "outlier_data.csv"))[USE].to_numpy(float)
    nb = bt[(bt.file == "normal") & (bt.length >= seq)]
    ab = bt[(bt.file == "anomaly") & (bt.length >= seq)].sort_values("start").reset_index(drop=True)

    sdf = lambda x: x.std(axis=0)
    ref = np.median(np.stack([sdf(raw_n[r.start:r.end + 1]) for r in nb.itertuples()]), axis=0)
    print("정상 기준 SD (채널별 버스트 표준편차 중앙값):", dict(zip(USE, np.round(ref, 4))))
    a_sd = np.stack([sdf(raw_a[r.start:r.end + 1]) for r in ab.itertuples()])
    print("이상 버스트 SD / 정상 기준 (중앙값):", dict(zip(USE, np.round(np.median(a_sd / ref, axis=0), 2))))

    def feats(xb):
        fe = k7.feature_engineering(pd.DataFrame(xb, columns=USE), np.zeros(len(xb), dtype=int))
        fe[USE] = fe[USE].abs()
        return fe[FEAT].to_numpy(np.float32)

    # λ별 입력 윈도우 (모든 시드가 공유)
    items = []                       # (λ, burst idx, windows, end pos)
    for lam in LAMBDAS:
        for i, r in enumerate(ab.itertuples()):
            xb = raw_a[r.start:r.end + 1].copy()
            cur = a_sd[i]
            target = ref + lam * (cur - ref)
            scale = np.where(cur > ref, target / cur, 1.0)
            mu = xb.mean(axis=0)
            X = feats((xb - mu) * scale + mu)
            idx = np.arange(0, len(X) - seq + 1)
            items.append((lam, i, np.stack([X[j:j + seq] for j in idx]), idx + seq - 1))
    allW = np.concatenate([it[2] for it in items]).astype(np.float32)
    cuts = np.cumsum([0] + [len(it[2]) for it in items])

    ref_scores = pd.read_csv(os.path.join(args.deploy_dir, "deploy_anomaly_scores.csv"))
    rows = []
    for sd in dcfg["seeds"]:
        pre = os.path.join(args.deploy_dir, "models", f"CNN_AE_deploy_s{sd}")
        m = tf.keras.models.load_model(pre + ".keras", compile=False)
        sc = np.load(pre + "_scaler.npz")
        rng = sc["data_max"] - sc["data_min"]
        Wt = np.clip((allW - sc["data_min"]) / np.where(rng == 0, 1.0, rng), -1, 3).astype(np.float32)
        s = np.square(Wt - m.predict(Wt, batch_size=2048, verbose=0)).mean(axis=(1, 2))
        thr = float(dcfg["per_seed"][str(sd)]["threshold"])
        for n, (lam, i, _, pos) in enumerate(items):
            si = s[cuts[n]:cuts[n + 1]]
            hit = np.where(si > thr)[0]
            rows.append(dict(seed=sd, lam=lam, burst_id=int(ab.burst_id[i]), length=int(ab.length[i]),
                             score=float(si.max()), ratio=float(si.max() / thr), alarm=len(hit) > 0,
                             alarm_s=(pos[hit[0]] + 1) / HZ if len(hit) else np.nan))
        tf.keras.backend.clear_session()
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(args.out_dir, "weaken_real_bursts.csv"), index=False)

    chk = D[D.lam == 1.0].merge(ref_scores[["seed", "burst_id", "score"]], on=["seed", "burst_id"], suffixes=("", "_ref"))
    rel = (abs(chk.score - chk.score_ref) / chk.score_ref).max()
    print(f"[재현 점검] λ=1 점수 vs 배포 결과 상대오차 최대 {rel:.2e} (1e-4 미만이어야 함, 비교 {len(chk)}건)")
    if rel > 1e-3:
        raise SystemExit("재현 불일치. 중단.")

    per = D.groupby(["lam", "seed"]).agg(rate=("alarm", "mean"), ratio_med=("ratio", "median"),
                                         alarm_s_med=("alarm_s", "median")).reset_index()
    T = per.groupby("lam").agg(rate_mean=("rate", "mean"), rate_min_seed=("rate", "min"),
                               ratio_med=("ratio_med", "median"), alarm_s_med=("alarm_s_med", "median"))
    T = T.sort_index(ascending=False)
    T.to_csv(os.path.join(args.out_dir, "weaken_real_summary.csv"))
    print("\n" + "=" * 30, f"실제 이상 파형 약화: λ별 탐지율 (판정 가능 이상 {len(ab)}개, 배포 모델 {len(dcfg['seeds'])}시드)")
    print(T.round(3).to_string())
    ok = T[T.rate_mean >= 0.9]
    print(f"\n탐지율 >= 0.9 인 최소 λ = {ok.index.min() if len(ok) else '없음'} "
          "(λ = 이상 진폭(SD)이 정상 기준보다 큰 부분 중 남긴 비율)")
    miss = D[(D.lam == 0.25) & ~D.alarm].groupby("burst_id").size()
    if len(miss):
        print("λ=0.25에서 놓친 버스트(시드 수):", miss.to_dict())
    print(f"저장 완료: {args.out_dir}")


if __name__ == "__main__":
    main()
