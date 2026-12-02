"""
KAMP 3번 과제 - F4: 이상 파일의 어떤 특성이 탐지를 만드는가 (학습 없음, 저장 모델만 사용)

배경: 이상 파일은 정상과 수집일이 다르고 사건이 1건이다. 17/17 탐지가 '고장'인지 '수집 조건 차이'인지는
      이 데이터로 가를 수 없다. 이 분석은 가르는 대신 두 가지를 본다. 채택 모델·제출물은 어떤 결과가 나와도 바꾸지 않는다.

[A] 사건 내부 용량-반응 (같은 날 안의 변화)
    - 판정 가능 이상 17개의 배포 모델 점수비(3시드 평균, log)가 버스트의 물리량(채널별 평균·SD, 시간 순서)과
      같이 움직이는지 Spearman 순위상관으로 본다. 날짜는 파일 안에서 일정하므로, 점수가 물리량과 같이 움직이면
      '날짜 하나로는 설명되지 않는' 정보다. 단 n=17, 이웃 버스트의 시계열 상관, 7개 기술량을 동시에 보는 탐색이다.
    - 읽는 기준(사전 고정): |rho| >= 0.5 이고 순열 p < 0.05/7(≈0.007)인 기술량만 '점수와 같이 움직임'으로 쓴다.
      그 외는 '관찰하지 못함'(n이 작아 검정력이 낮으므로 '없다'로 쓰지 않는다).

[B] 요인 하나씩 정상 버스트에 이식 (CV 폴드 모델, 폴드 밖 정상 버스트)
    - 각 폴드의 평가용 정상 버스트(길이 >= SEQ, 경계 제외)에 이상 버스트의 실측 요인을 하나씩 얹고 그 폴드 모델·임곗값으로 판정.
      오프셋: 이상 버스트의 채널별 평균 - 정상 버스트 평균의 중앙값 (부호 포함 그대로)
      진폭  : 이상 버스트의 채널별 SD / 정상 버스트 SD 중앙값, 버스트 평균을 중심으로 배율 적용
      이식할 이상 버스트는 17개를 순서대로 돌려 쓴다 (정상 버스트 i에 이상 버스트 i % 17의 요인).
    - 조건: none, off_AI0/AI1/AI2, off_all, gain_AI0/AI1/AI2, gain_all, off_gain_all
    - 읽는 기준(사전 고정): 탐지율(시드 평균) >= 0.9면 '그 요인만으로 탐지기가 반응', < 0.1이면 '그 요인만으로는 반응 안 함',
      사이는 '부분'. 이것은 '요인이 탐지기를 움직이는가'이지 '이상 파일의 원인이 무엇인가'가 아니다.
      none 조건은 CV 오경보(시드별 9/1/6)를 재현해야 한다(재현 점검).

실행:
  python kamp_step4_attribution.py --data_dir <기본> --orig_outlier <outlier csv> --step0_dir <step0> \
      --step1_dir <step1_w10> --deploy_dir <deploy> --out_dir /kaggle/working/step4_attr
"""
import os, sys, glob, json, argparse, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 300)
HERE = os.path.dirname(os.path.abspath(__file__))
GROUP_NAMES = ["AI0", "AI1", "AI2"]
COND = {"none": ((0, 0, 0), (0, 0, 0)),
        "off_AI0": ((1, 0, 0), (0, 0, 0)), "off_AI1": ((0, 1, 0), (0, 0, 0)), "off_AI2": ((0, 0, 1), (0, 0, 0)),
        "off_all": ((1, 1, 1), (0, 0, 0)),
        "gain_AI0": ((0, 0, 0), (1, 0, 0)), "gain_AI1": ((0, 0, 0), (0, 1, 0)), "gain_AI2": ((0, 0, 0), (0, 0, 1)),
        "gain_all": ((0, 0, 0), (1, 1, 1)),
        "off_gain_all": ((1, 1, 1), (1, 1, 1))}


def spearman_perm(x, y, n_perm=20000, seed=0):
    rx, ry = pd.Series(x).rank().to_numpy(), pd.Series(y).rank().to_numpy()
    rho = float(np.corrcoef(rx, ry)[0, 1])
    rng = np.random.default_rng(seed)
    cnt = sum(abs(np.corrcoef(rx, rng.permutation(ry))[0, 1]) >= abs(rho) - 1e-12 for _ in range(n_perm))
    return rho, (cnt + 1) / (n_perm + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scripts_dir", default=os.path.join(os.path.dirname(HERE), "src"))
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--orig_outlier", default=None)
    ap.add_argument("--step0_dir", required=True)
    ap.add_argument("--step1_dir", required=True, help="10행 블록 CV 결과(step1_w10)")
    ap.add_argument("--deploy_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    sys.path.insert(0, args.scripts_dir)
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import tensorflow as tf
    import kamp_v7_experiments as k7
    USE, FEAT = list(k7.USE_COL), list(k7.ALL_FEAT)

    cfg = json.load(open(os.path.join(args.step1_dir, "step1_config.json"), encoding="utf-8"))
    SEQ = int(cfg.get("seq", 10))
    bt = pd.read_csv(os.path.join(args.step0_dir, "burst_table.csv"))
    bt["purged"] = bt.purged.astype(str).str.lower().eq("true")
    raw_n = pd.read_csv(os.path.join(args.data_dir, "press_data_normal.csv"))[USE].to_numpy(float)
    raw_a = pd.read_csv(os.path.join(args.data_dir, "outlier_data.csv"))[USE].to_numpy(float)
    nb_all = bt[(bt.file == "normal") & (bt.length >= SEQ)]
    nbt = bt[(bt.file == "normal") & ~bt.purged & (bt.length >= SEQ)].sort_values("start")
    ab = bt[(bt.file == "anomaly") & (bt.length >= SEQ)].sort_values("start").reset_index(drop=True)

    def feats(xb):
        fe = k7.feature_engineering(pd.DataFrame(xb, columns=USE), np.zeros(len(xb), dtype=int))
        fe[USE] = fe[USE].abs()
        return fe[FEAT].to_numpy(np.float32)

    # ---- 피처 재계산 점검 (1단계와 같은 함수인지)
    orig = args.orig_outlier or glob.glob(os.path.join(args.data_dir, "*.zip"))[0]
    Xn, _, _, _ = k7.load(args.data_dir, orig)
    chk = max(float(np.abs(feats(raw_n[r.start:r.end + 1]) - Xn[r.start:r.end + 1]).max()) for r in nbt.head(20).itertuples())
    print(f"[점검] 버스트 단위 피처 재계산 vs k7.load 최대 차이 = {chk:.2e}")
    if chk > 1e-4:
        raise SystemExit("피처 재계산이 1단계와 다릅니다. 중단.")

    # ---- 요인 (라벨은 이상 버스트를 고르는 데만 쓰고, 정상 기준은 정상 버스트만 사용)
    mu_n = np.stack([raw_n[r.start:r.end + 1].mean(axis=0) for r in nb_all.itertuples()])
    sd_n = np.stack([raw_n[r.start:r.end + 1].std(axis=0) for r in nb_all.itertuples()])
    ref_mu, ref_sd = np.median(mu_n, axis=0), np.median(sd_n, axis=0)
    mu_a = np.stack([raw_a[r.start:r.end + 1].mean(axis=0) for r in ab.itertuples()])
    sd_a = np.stack([raw_a[r.start:r.end + 1].std(axis=0) for r in ab.itertuples()])
    OFF, GAIN = mu_a - ref_mu, sd_a / ref_sd
    print("정상 기준 평균(중앙값):", {u: round(float(v), 4) for u, v in zip(USE, ref_mu)}, "| 기준 SD:", {u: round(float(v), 4) for u, v in zip(USE, ref_sd)})
    print("이상 버스트 오프셋 중앙값 / 최소~최대:", {u: (round(float(np.median(OFF[:, i])), 3), round(float(OFF[:, i].min()), 3), round(float(OFF[:, i].max()), 3)) for i, u in enumerate(USE)})
    print("이상 버스트 SD배율 중앙값 / 최소~최대:", {u: (round(float(np.median(GAIN[:, i])), 2), round(float(GAIN[:, i].min()), 2), round(float(GAIN[:, i].max()), 2)) for i, u in enumerate(USE)})

    # ================================================================ [A] 용량-반응
    D = pd.read_csv(os.path.join(args.deploy_dir, "deploy_anomaly_scores.csv"))
    r_a = D.groupby("burst_id").ratio.mean()
    A = ab[["burst_id", "start", "length"]].copy()
    A["order"] = np.arange(len(A))
    for i, u in enumerate(USE):
        A[f"mean_{u}"], A[f"sd_{u}"] = mu_a[:, i], sd_a[:, i]
    A["log10_ratio"] = np.log10(A.burst_id.map(r_a).to_numpy())
    A.to_csv(os.path.join(args.out_dir, "dose_response_bursts.csv"), index=False)
    desc = ["order"] + [f"mean_{u}" for u in USE] + [f"sd_{u}" for u in USE]
    rows = []
    for c in desc:
        rho, p = spearman_perm(A[c].to_numpy(), A.log10_ratio.to_numpy())
        rows.append(dict(descriptor=c, rho=round(rho, 3), perm_p=round(p, 4), usable=bool(abs(rho) >= 0.5 and p < 0.05 / 7)))
    RA = pd.DataFrame(rows)
    RA.to_csv(os.path.join(args.out_dir, "dose_response_corr.csv"), index=False)
    print("\n" + "=" * 30, f"[A] 사건 내부 용량-반응: 이상 {len(A)}개 버스트, log10 점수비(3시드 평균) vs 기술량 (Spearman)")
    print(f"점수비 범위 {10 ** A.log10_ratio.min():.1f} ~ {10 ** A.log10_ratio.max():.1f}배, 중앙값 {10 ** A.log10_ratio.median():.1f}배")
    print(RA.to_string(index=False))
    print(f"usable=True 인 기술량만 '점수와 같이 움직임'으로 보고, 나머지는 '관찰하지 못함'으로 쓴다 (n={len(A)}, 탐색; order는 물리량이 아니라 시간 순서)")

    # ================================================================ [B] 요인 이식
    S = pd.concat([pd.read_csv(p) for p in glob.glob(os.path.join(args.step1_dir, "scores", "CNN_AE_*.csv"))])
    thr = S.groupby(["seed", "fold"]).thr_q995.first().to_dict()
    seeds, folds = sorted(S.seed.unique()), sorted(S.fold.unique())
    exp_fa = S[S.role == "test"].assign(a=lambda d: d.score > d.thr_q995).groupby("seed").a.sum().astype(int).to_dict()

    def windows(X):
        n = len(X) - SEQ + 1
        return np.stack([X[i:i + SEQ] for i in range(n)]) if n > 0 else np.zeros((0, SEQ, X.shape[1]), np.float32)

    out, cnt = [], 0
    for k in folds:
        blk = nbt[nbt.block == k]
        items = []                                      # (cond, burst_id, windows)
        for r in blk.itertuples():
            xb = raw_n[r.start:r.end + 1]
            j = cnt % len(ab)
            cnt += 1
            mu = xb.mean(axis=0)
            for cn, (om, gm) in COND.items():
                x = (xb - mu) * np.where(np.array(gm) == 1, GAIN[j], 1.0) + mu
                x = x + np.where(np.array(om) == 1, OFF[j], 0.0)
                items.append((cn, r.burst_id, windows(feats(x))))
        allW = np.concatenate([w for _, _, w in items]).astype(np.float32)
        cuts = np.cumsum([0] + [len(w) for _, _, w in items])
        for sd in seeds:
            pre = os.path.join(args.step1_dir, "models", f"CNN_AE_s{sd}_f{k}")
            m = tf.keras.models.load_model(pre + ".keras", compile=False)
            sc = np.load(pre + "_scaler.npz")
            rng_ = np.where((sc["data_max"] - sc["data_min"]) == 0, 1.0, sc["data_max"] - sc["data_min"])
            Wt = np.clip((allW - sc["data_min"]) / rng_, -1, 3).astype(np.float32)
            s = np.square(Wt - m.predict(Wt, batch_size=2048, verbose=0)).mean(axis=(1, 2))
            t = float(thr[(sd, k)])
            for n, (cn, bid, _) in enumerate(items):
                peak = float(s[cuts[n]:cuts[n + 1]].max())
                out.append(dict(seed=sd, fold=k, cond=cn, burst_id=bid, ratio=peak / t, alarm=peak > t))
            tf.keras.backend.clear_session()
        print(f"폴드 {k} 완료 (정상 평가 버스트 {len(blk)}개)", flush=True)

    B = pd.DataFrame(out)
    B.to_csv(os.path.join(args.out_dir, "attribution_bursts.csv"), index=False)
    chk_fa = B[B.cond == "none"].groupby("seed").alarm.sum().astype(int).to_dict()
    print(f"\n[재현 점검] none 조건 오경보 {chk_fa} vs CV 저장 점수 {exp_fa}")
    if any(abs(chk_fa.get(sd, -9) - exp_fa.get(sd, 99)) > 1 for sd in seeds):
        raise SystemExit("none 조건이 CV 오경보를 재현하지 못했습니다. 중단.")
    per = B.groupby(["cond", "seed"]).agg(rate=("alarm", "mean"), ratio_med=("ratio", "median")).reset_index()
    T = per.groupby("cond").agg(rate_mean=("rate", "mean"), rate_min_seed=("rate", "min"), ratio_med=("ratio_med", "median"))
    T = T.reindex(list(COND))
    T["판정"] = np.where(T.rate_mean >= 0.9, "요인만으로 반응", np.where(T.rate_mean < 0.1, "요인만으로는 반응 안 함", "부분"))
    T.loc["none", "판정"] = "(대조: 오경보율)"
    T.to_csv(os.path.join(args.out_dir, "attribution_summary.csv"))
    print("\n" + "=" * 30, f"[B] 요인 이식 탐지율 (정상 평가 버스트 {B[B.cond == 'none'].burst_id.nunique()}개 x 시드 {len(seeds)})")
    print("   참고: 이상 파일 자체는 3시드 모두 17/17 탐지, 최소 점수비 4.1~5.6")
    print(T.round(3).to_string())
    print(f"\n저장 완료: {args.out_dir}")


if __name__ == "__main__":
    main()
