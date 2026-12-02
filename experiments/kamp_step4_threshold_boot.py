"""
KAMP 3번 과제 - 한계 4 정량화: 임곗값 추정 불확실성 (학습 없음, 저장된 모델로 보정 점수만 다시 계산)

사전 고정 (10/3 12:45, 결과 보기 전)
  - 대상: 채택 설정(10행) 블록 CV 폴드 모델 15개 + 배포 모델 3개
  - 폴드마다 보정 버스트 점수(버스트 내 윈도우 최댓값)를 다시 계산 → 재현 점검(Q995 = 저장 임곗값, 상대오차 < 1e-4)
  - [1] 부트스트랩(B=2000): 보정 세트를 복원 추출해 Q995 재계산 → 그 임곗값을 같은 폴드의 평가용 정상 버스트에 적용한 오경보율
        시드마다 폴드 5개를 독립 재추출해 합산 → 시드별 오경보율의 2.5/50/97.5 백분위
  - [2] 보정 크기 효과: 보정 버스트를 비복원으로 n개(20, 35, 50, 전체)만 뽑아 같은 계산(B=2000) → n이 늘면 범위가 얼마나 줄어드는지
  - [3] 배포 모델: 보정 106버스트 부트스트랩 → 임곗값 95% 구간(점수 단위와 현재 임곗값 대비 배수)
  - 채택 규칙·임곗값은 바꾸지 않는다. 불확실성을 숫자로 보고하는 용도

실행:
  python kamp_step4_threshold_boot.py --data_dir <기본> --orig_outlier <outlier csv> --step0_dir <step0> \
      --step1_dir <step1_w10> --deploy_dir <deploy> --out_dir /kaggle/working/step4_boot
"""
import os, sys, glob, json, argparse, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
pd.set_option("display.width", 250)
HERE = os.path.dirname(os.path.abspath(__file__))
CAL_EVERY, Q, B = 5, 0.995, 2000
SIZES = [20, 35, 50]


def burst_max_scores(model, dmin, rng, X, df, seq):
    Ws, own = [], []
    for i, r in enumerate(df.itertuples()):
        idx = np.arange(r.start, r.end - seq + 2)
        Ws.append(np.stack([X[j:j + seq] for j in idx]))
        own.append(np.full(len(idx), i))
    W = np.concatenate(Ws).astype(np.float32)
    Wt = np.clip((W - dmin) / rng, -1, 3).astype(np.float32)
    s = np.square(Wt - model.predict(Wt, batch_size=2048, verbose=0)).mean(axis=(1, 2))
    return pd.Series(s).groupby(np.concatenate(own)).max().to_numpy()


def load_model(prefix):
    import tensorflow as tf
    m = tf.keras.models.load_model(prefix + ".keras", compile=False)
    sc = np.load(prefix + "_scaler.npz")
    rng = sc["data_max"] - sc["data_min"]
    return m, sc["data_min"], np.where(rng == 0, 1.0, rng)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scripts_dir", default=os.path.join(os.path.dirname(HERE), "src"))
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--orig_outlier", default=None)
    ap.add_argument("--step0_dir", required=True)
    ap.add_argument("--step1_dir", required=True)
    ap.add_argument("--deploy_dir", default=None)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    sys.path.insert(0, args.scripts_dir)
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import tensorflow as tf
    import kamp_v7_experiments as k7

    cfg = json.load(open(os.path.join(args.step1_dir, "step1_config.json"), encoding="utf-8"))
    seq, L_eval = int(cfg["seq"]), int(cfg["L_eval"])
    orig = args.orig_outlier or glob.glob(os.path.join(args.data_dir, "*.zip"))[0]
    Xn, _, _, _ = k7.load(args.data_dir, orig)
    bt = pd.read_csv(os.path.join(args.step0_dir, "burst_table.csv"))
    bt["purged"] = bt.purged.astype(str).str.lower().eq("true")
    nb = bt[(bt.file == "normal") & ~bt.purged & (bt.length >= L_eval)].sort_values("start").reset_index(drop=True)
    S = pd.concat([pd.read_csv(p) for p in glob.glob(os.path.join(args.step1_dir, "scores", "CNN_AE_*.csv"))])
    seeds, folds = sorted(S.seed.unique()), sorted(S.fold.unique())
    rs = np.random.default_rng(0)

    cal_sc, test_sc, rows = {}, {}, []
    for sd in seeds:
        for k in folds:
            m, dmin, rng = load_model(os.path.join(args.step1_dir, "models", f"CNN_AE_s{sd}_f{k}"))
            pool = nb[nb.block != k].reset_index(drop=True)
            cal = pool[(np.arange(len(pool)) % CAL_EVERY) == CAL_EVERY - 1]
            c = burst_max_scores(m, dmin, rng, Xn, cal, seq)
            g = S[(S.seed == sd) & (S.fold == k) & (S.role == "test")]
            thr_saved = float(g.thr_q995.iloc[0])
            rows.append(dict(seed=sd, fold=k, n_cal=len(c), thr_saved=thr_saved,
                             rel_diff=abs(np.quantile(c, Q) - thr_saved) / thr_saved))
            cal_sc[(sd, k)], test_sc[(sd, k)] = c, g.score.to_numpy()
            tf.keras.backend.clear_session()
    R = pd.DataFrame(rows)
    print(f"[재현 점검] 다시 계산한 보정 Q995 vs 저장 임곗값 상대오차 최대 {R.rel_diff.max():.2e} (1e-4 미만이어야 함)")
    if R.rel_diff.max() > 1e-3:
        raise SystemExit("재현 불일치. 중단.")

    def boot(n=None):
        out = []
        for sd in seeds:
            n_test = sum(len(test_sc[(sd, k)]) for k in folds)
            fa = np.zeros(B)
            for k in folds:
                c, t = cal_sc[(sd, k)], test_sc[(sd, k)]
                for b in range(B):
                    smp = rs.choice(c, len(c), replace=True) if n is None else rs.choice(c, min(n, len(c)), replace=False)
                    fa[b] += (t > np.quantile(smp, Q)).sum()
            out.append(dict(seed=sd, n_cal=("전체(복원)" if n is None else n), n_test=n_test,
                            fa_p025=np.percentile(fa, 2.5) / n_test, fa_p50=np.percentile(fa, 50) / n_test,
                            fa_p975=np.percentile(fa, 97.5) / n_test))
        return out

    print("\n" + "=" * 30, "[1] 보정 세트 부트스트랩 → 시드별 정상 오경보율 범위 (5폴드 합산)")
    obs = S[S.role == "test"].groupby("seed").apply(lambda g: (g.score > g.thr_q995).mean())
    T1 = pd.DataFrame(boot())
    T1["observed"] = T1.seed.map(obs)
    print(T1.round(4).to_string(index=False))

    print("\n" + "=" * 30, "[2] 보정 크기별 오경보율 범위 (비복원 부분추출)")
    T2 = pd.DataFrame([r for n in SIZES for r in boot(n)])
    T2["width"] = T2.fa_p975 - T2.fa_p025
    print(T2.groupby("n_cal")[["fa_p025", "fa_p50", "fa_p975", "width"]].mean().round(4).to_string())
    T1.to_csv(os.path.join(args.out_dir, "boot_fa_full.csv"), index=False)
    T2.to_csv(os.path.join(args.out_dir, "boot_fa_by_size.csv"), index=False)

    if args.deploy_dir:
        dcfg = json.load(open(os.path.join(args.deploy_dir, "deploy_config.json"), encoding="utf-8"))
        ball = bt[(bt.file == "normal") & (bt.length >= seq)].sort_values("start").reset_index(drop=True)
        dcal = ball[(np.arange(len(ball)) % CAL_EVERY) == CAL_EVERY - 1]
        rows = []
        for sd in dcfg["seeds"]:
            m, dmin, rng = load_model(os.path.join(args.deploy_dir, "models", f"CNN_AE_deploy_s{sd}"))
            c = burst_max_scores(m, dmin, rng, Xn, dcal, seq)
            thr = float(dcfg["per_seed"][str(sd)]["threshold"])
            bt_thr = np.array([np.quantile(rs.choice(c, len(c), replace=True), Q) for _ in range(B)])
            rows.append(dict(seed=sd, n_cal=len(c), thr=thr, rel_diff=abs(np.quantile(c, Q) - thr) / thr,
                             thr_p025=np.percentile(bt_thr, 2.5), thr_p975=np.percentile(bt_thr, 97.5),
                             ratio_p025=np.percentile(bt_thr, 2.5) / thr, ratio_p975=np.percentile(bt_thr, 97.5) / thr))
            tf.keras.backend.clear_session()
        T3 = pd.DataFrame(rows)
        print("\n" + "=" * 30, "[3] 배포 모델 임곗값 95% 부트스트랩 구간 (보정 106버스트)")
        print(T3.round(5).to_string(index=False))
        T3.to_csv(os.path.join(args.out_dir, "boot_deploy_threshold.csv"), index=False)
    print(f"\n저장 완료: {args.out_dir}")


if __name__ == "__main__":
    main()
