"""
KAMP 3번 과제 - G1: 2장 모델 비교를 합성 이상으로 (학습 없음. 사이클 모델은 결정적 재적합, CNN은 저장 폴드 모델)

사전 고정 (10/3 16:15, 결과 보기 전)
  - 비교 대상: CNN_AE(채택, 10행, step1_w10 폴드 모델) vs 사이클 모델 4종(C_Stat3Sigma, C_Mahalanobis, C_PCA_SPE, C_IForest,
    1단계 20행 블록 CV와 같은 특징 12개·같은 적합 규칙·같은 보정 Q995). 사이클 모델은 sklearn 결정적 적합이라 다시 맞춰도
    1단계 점수와 같아야 한다(재현 점검)
  - 주입: D2와 같은 정의(kamp_step2c_synth.inject): 6유형 x 강도 5단계 x 지속 3종(5행/20행/끝까지), 버스트 20행째 시작,
    각 폴드의 평가용 정상 버스트 중 길이 >= 25 (모든 모델이 판정 가능)
  - 점수: 배포 판정 규칙 그대로 '버스트 전체' 점수. CNN = 버스트 안 모든 10행 윈도우 오차의 최댓값,
    사이클 모델 = 주입된 버스트 전체로 다시 계산한 사이클 특징의 점수. 점수비 = 점수 / 그 폴드 임곗값
  - 지표: (1) 운영 임곗값 탐지율 (2) 같은 오경보 수준 탐지율: 모델·시드마다 주입 없음(none) 점수비의 (1-alpha) 분위수로
    배수를 정함(폴드 통합), alpha = 1%, 2% (3) AUC(주입 vs none)
  - 판정(사전 고정, 주 지표 = 같은 오경보 1%, 지속 rest): 어느 모델이든 탐지율이 0.1~0.95 사이인 '정보 있는 조건'에서
    CNN − 각 모델 탐지율 차이의 중앙값과 CNN이 높은 조건 수. 지속 5행·20행도 같은 방식으로 보고
  - CNN이 불리하게 나와도 채택 모델은 바꾸지 않고 그대로 2장에 보고한다
  - 주의: 사이클 모델은 판정 대상이 길이 >= 20(1단계 20행 설정), CNN은 >= 10. 여기서는 길이 >= 25 버스트만 쓰므로 같은 버스트 비교.
    사이클 모델은 버스트가 끝나야 판정(경보 시점 비교는 하지 않음)

실행:
  python kamp_step5_model_synth.py --data_dir <기본> --orig_outlier <outlier csv> --step0_dir <step0> \
      --step1_20_dir <step1 (20행, 사이클 모델 포함)> --step1_w10_dir <step1_w10> --out_dir /kaggle/working/step5_models
"""
import os, sys, glob, json, argparse, time, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 300)
HERE = os.path.dirname(os.path.abspath(__file__))
CYCLE = ["C_Stat3Sigma", "C_Mahalanobis", "C_PCA_SPE", "C_IForest"]
SHORT = {"CNN_AE": "CNN", "C_Stat3Sigma": "Z", "C_Mahalanobis": "MAH", "C_PCA_SPE": "PCA", "C_IForest": "IF"}
ALPHAS = [0.01, 0.02]
MIN_LEN = 25


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scripts_dir", default=os.path.join(os.path.dirname(HERE), "src"))
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--orig_outlier", default=None)
    ap.add_argument("--step0_dir", required=True)
    ap.add_argument("--step1_20_dir", required=True)
    ap.add_argument("--step1_w10_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--max_bursts", type=int, default=None, help="폴드별 버스트 수 제한(동작 확인용)")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    sys.path.insert(0, args.scripts_dir)
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import tensorflow as tf
    import kamp_v7_experiments as k7
    import kamp_step0_check as s0
    import kamp_step1_blockcv as s1
    import kamp_step2c_synth as s2c
    USE, FEAT = list(k7.USE_COL), list(k7.ALL_FEAT)

    cfg20 = json.load(open(os.path.join(args.step1_20_dir, "step1_config.json"), encoding="utf-8"))
    cfg10 = json.load(open(os.path.join(args.step1_w10_dir, "step1_config.json"), encoding="utf-8"))
    cfeats, L20 = cfg20["features"], int(cfg20.get("L_eval", cfg20["L_min"]))
    SEQ = int(cfg10["seq"])

    ncsv = pd.read_csv(os.path.join(args.data_dir, "press_data_normal.csv"))
    raw = ncsv[USE].to_numpy(float)
    sd_all = raw.std(axis=0)
    bt = pd.read_csv(os.path.join(args.step0_dir, "burst_table.csv"))
    bt["purged"] = bt.purged.astype(str).str.lower().eq("true")
    ft = pd.read_csv(os.path.join(args.step0_dir, "burst_features.csv"))
    orig = args.orig_outlier or glob.glob(os.path.join(args.data_dir, "*.zip"))[0]
    Xn, _, _, _ = k7.load(args.data_dir, orig)

    def cnn_feats(xb):
        fe = k7.feature_engineering(pd.DataFrame(xb, columns=USE), np.zeros(len(xb), dtype=int))
        fe[USE] = fe[USE].abs()
        return fe[FEAT].to_numpy(np.float32)
    nbt = bt[(bt.file == "normal") & ~bt.purged].sort_values("start")
    chk = max(float(np.abs(cnn_feats(raw[r.start:r.end + 1]) - Xn[r.start:r.end + 1]).max()) for r in nbt.head(20).itertuples())
    print(f"[점검] CNN 피처 재계산 차이 {chk:.2e}")
    if chk > 1e-4:
        raise SystemExit("피처 재계산 불일치. 중단.")

    S20 = pd.concat([pd.read_csv(p) for p in glob.glob(os.path.join(args.step1_20_dir, "scores", "C_*.csv"))])
    S10 = pd.concat([pd.read_csv(p) for p in glob.glob(os.path.join(args.step1_w10_dir, "scores", "CNN_AE_*.csv"))])
    thr10 = S10.groupby(["seed", "fold"]).thr_q995.first().to_dict()
    cnn_seeds = sorted(S10.seed.unique())
    folds = sorted(S10.fold.unique())
    conds = [(None, 0.0, "rest")] + [(t, l, d) for t, ls in s2c.LEVELS.items() for l in ls for d in s2c.DURS]

    nb20 = bt[(bt.file == "normal") & ~bt.purged & (bt.length >= L20)].sort_values("start").reset_index(drop=True)
    nb20 = nb20.merge(ft[["file", "burst_id"] + cfeats], on=["file", "burst_id"], how="left")
    rows, repro, t0 = [], [], time.time()
    for k in folds:
        blk = bt[(bt.file == "normal") & ~bt.purged & (bt.block == k) & (bt.length >= MIN_LEN)].sort_values("start")
        if args.max_bursts:
            blk = blk.head(args.max_bursts)
        # ---- 주입 (원신호 공유)
        P = []          # (cond idx, burst row, injected raw)
        for r in blk.itertuples():
            xb = raw[r.start:r.end + 1]
            L = len(xb)
            for ci, (t, l, d) in enumerate(conds):
                e = L if d == "rest" else s2c.START + int(d)
                if L < e:
                    continue
                P.append((ci, r, s2c.inject(xb, t, l, s2c.START, e, sd_all)))
        # ---- 사이클 모델: 1단계 규칙으로 다시 적합 + 재현 점검
        pool = nb20[nb20.block != k].reset_index(drop=True)
        cal_mask = (np.arange(len(pool)) % s1.CAL_EVERY) == s1.CAL_EVERY - 1
        fit, cal = pool[~cal_mask], pool[cal_mask]
        Fin = pd.DataFrame([s0.burst_feats(x) for _, _, x in P])[cfeats]
        test_saved = nb20[nb20.block == k]
        for m in CYCLE:
            for sd in sorted(S20[S20.model == m].seed.unique()):
                f = s1.cycle_fit(m, fit, sd, cfeats)
                thr = float(np.quantile(f(cal), 0.995))
                sv = S20[(S20.model == m) & (S20.seed == sd) & (S20.fold == k) & (S20.role == "test")].set_index("burst_id").score
                now = pd.Series(f(test_saved), index=test_saved.burst_id.values)
                repro.append(dict(model=m, seed=sd, fold=k,
                                  thr_rel=abs(thr - float(S20[(S20.model == m) & (S20.seed == sd) & (S20.fold == k)].thr_q995.iloc[0])) / thr,
                                  score_rel=float((abs(now[sv.index] - sv) / sv.abs().clip(lower=1e-12)).max())))
                sc = f(Fin)
                for n, (ci, r, _) in enumerate(P):
                    t, l, d = conds[ci]
                    rows.append(dict(model=m, seed=sd, fold=k, burst_id=r.burst_id, type=t or "none", level=l,
                                     duration=str(d), ratio=float(sc[n] / thr)))
        # ---- CNN: 저장 폴드 모델, 버스트 전체 윈도우 최댓값
        Wl = []
        for _, _, x in P:
            X = cnn_feats(x)
            Wl.append(np.stack([X[i:i + SEQ] for i in range(len(X) - SEQ + 1)]))
        allW = np.concatenate(Wl).astype(np.float32)
        cuts = np.cumsum([0] + [len(w) for w in Wl])
        for sd in cnn_seeds:
            pre = os.path.join(args.step1_w10_dir, "models", f"CNN_AE_s{sd}_f{k}")
            mdl = tf.keras.models.load_model(pre + ".keras", compile=False)
            sc_ = np.load(pre + "_scaler.npz")
            rng = np.where((sc_["data_max"] - sc_["data_min"]) == 0, 1.0, sc_["data_max"] - sc_["data_min"])
            Wt = np.clip((allW - sc_["data_min"]) / rng, -1, 3).astype(np.float32)
            s = np.square(Wt - mdl.predict(Wt, batch_size=2048, verbose=0)).mean(axis=(1, 2))
            thr = float(thr10[(sd, k)])
            sv = S10[(S10.seed == sd) & (S10.fold == k) & (S10.role == "test")].set_index("burst_id").score
            for n, (ci, r, _) in enumerate(P):
                t, l, d = conds[ci]
                v = float(s[cuts[n]:cuts[n + 1]].max())
                if t is None and r.burst_id in sv.index:
                    repro.append(dict(model="CNN_AE", seed=sd, fold=k, thr_rel=0.0,
                                      score_rel=abs(v - sv[r.burst_id]) / sv[r.burst_id]))
                rows.append(dict(model="CNN_AE", seed=sd, fold=k, burst_id=r.burst_id, type=t or "none", level=l,
                                 duration=str(d), ratio=v / thr))
            tf.keras.backend.clear_session()
        print(f"폴드 {k}: 버스트 {len(blk)}개 x {len(conds)}조건 ({time.time() - t0:.0f}s)", flush=True)

    RP = pd.DataFrame(repro)
    rp = RP.groupby("model")[["thr_rel", "score_rel"]].max()
    print("\n[재현 점검] 모델별 최대 상대오차 (1e-4 미만이어야 함)\n" + rp.to_string())
    if (rp.max(axis=1) > 1e-3).any():
        raise SystemExit("재현 불일치. 중단.")

    R = pd.DataFrame(rows)
    R["level"] = R.level.astype(float)
    R["alarm"] = R.ratio > 1
    R["m"] = R.model.map(SHORT)
    R.to_csv(os.path.join(args.out_dir, "model_synth_bursts.csv"), index=False)
    order = [SHORT[x] for x in ["CNN_AE"] + CYCLE]

    # (1) 운영 임곗값
    op = R.groupby(["m", "type", "level", "duration", "seed"]).alarm.mean().groupby(["m", "type", "level", "duration"]).mean()
    print("\n" + "=" * 30, "[1] 운영 임곗값 탐지율 (지속 rest, 시드 평균). none = 오경보율")
    print(op.xs("rest", level="duration").unstack("m")[order].sort_index().round(2).to_string())

    # (2) 같은 오경보 수준
    out = []
    for a in ALPHAS:
        for (m, sd), g in R.groupby(["m", "seed"]):
            for dur in ["rest", "20", "5"]:
                base = g[(g.type == "none")].ratio.to_numpy()
                c = float(np.quantile(base, 1 - a))
                h = g[(g.type != "none") & (g.duration == dur)]
                for (t, l), hh in h.groupby(["type", "level"]):
                    out.append(dict(alpha=a, m=m, seed=sd, duration=dur, type=t, level=l, rate=float((hh.ratio > c).mean())))
    M = pd.DataFrame(out).groupby(["alpha", "duration", "type", "level", "m"]).rate.mean().unstack("m")[order]
    M.to_csv(os.path.join(args.out_dir, "model_synth_matched.csv"))
    print("\n" + "=" * 30, "[2] 같은 오경보 수준 1% 탐지율 (지속 rest, 시드 평균)")
    print(M.loc[(0.01, "rest")].sort_index().round(2).to_string())

    print("\n" + "=" * 30, "[판정] 정보 있는 조건(어느 모델이든 0.1~0.95)에서 CNN − 각 모델 (사전 고정 주 지표 = 1%, rest)")
    summ = []
    for (a, dur), g in M.groupby(level=["alpha", "duration"]):
        info = g[((g >= 0.1) & (g <= 0.95)).any(axis=1)]
        for m in order[1:]:
            d = info["CNN"] - info[m]
            summ.append(dict(alpha=a, duration=dur, vs=m, n_info=len(d), median_diff=round(float(d.median()), 3),
                             cnn_higher=int((d > 0).sum()), cnn_lower=int((d < 0).sum())))
    SM = pd.DataFrame(summ)
    SM.to_csv(os.path.join(args.out_dir, "model_synth_verdict.csv"), index=False)
    print(SM.to_string(index=False))

    # (3) AUC
    from sklearn.metrics import roc_auc_score
    auc = []
    for (m, sd), g in R.groupby(["m", "seed"]):
        base = g[g.type == "none"].ratio.to_numpy()
        for (t, l), hh in g[(g.type != "none") & (g.duration == "rest")].groupby(["type", "level"]):
            y = np.r_[np.zeros(len(base)), np.ones(len(hh))]
            auc.append(dict(m=m, seed=sd, type=t, level=l, auc=roc_auc_score(y, np.r_[base, hh.ratio])))
    A = pd.DataFrame(auc).groupby(["type", "level", "m"]).auc.mean().unstack("m")[order]
    A.to_csv(os.path.join(args.out_dir, "model_synth_auc.csv"))
    print("\n" + "=" * 30, "[3] AUC 주입 vs none (지속 rest, 시드 평균)")
    print(A.sort_index().round(3).to_string())
    print(f"\n저장 완료: {args.out_dir} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
