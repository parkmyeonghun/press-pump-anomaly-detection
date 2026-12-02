"""
KAMP 3번 과제 - D1단계: 채택 윈도우(10행) 폴드 모델 분석 (학습 없음, 저장된 모델만 사용)

  [0] 재현 점검: 저장 모델로 다시 계산한 점수 = 1단계 저장 점수인지, 다시 계산한 보정 Q995 = 저장 임곗값인지
  [1] 오경보 버스트 목록 (시드 간 겹침, 폴드 2 구간, 버스트 569)
  [2] 버스트 길이별 오경보율 (버스트 점수 = 윈도우 최댓값 → 긴 버스트 불리 가설)
  [3] 지속 규칙 K=1~5: K마다 보정 세트로 임곗값을 다시 정한 뒤 오경보·탐지·경보 시점
  [4] 피처별 재구성 오차 기여: 오경보 버스트 vs 이상 버스트 (최고 점수 윈도우, 버스트 단위 중복 제거, 사후 분석)
  [5] 공통 버스트로 10행 vs 20행 (이상 13개 점수비, 정상 439개 분위수별 초과율, 쌍 부트스트랩) - 탐색적
  [6] 경보 등급: 시간순 인접 판정 가능 사이클 2개 연속 경보 = 긴급 (사전 정의, 탐색적. 주 결과는 K=1)

실행 (Kaggle 예):
  python kamp_step2b_analysis.py --data_dir <기본 데이터 폴더> --step0_dir <step0> --step1_dir <step1_w10> \
      --out_dir /kaggle/working/step2b
"""
import os, sys, glob, json, argparse, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 200)
HERE = os.path.dirname(os.path.abspath(__file__))
HZ, CAL_EVERY = 10.0, 5
KS = [1, 2, 3, 4, 5]
LEN_BINS = [10, 20, 30, 40, 51]


def burst_windows(X, start, end, seq):
    idx = np.arange(start, end - seq + 2)
    if len(idx) == 0:
        return np.zeros((0, seq, X.shape[1]), np.float32), np.zeros(0, int)
    return np.stack([X[i:i + seq] for i in idx]).astype(np.float32), (idx + seq - 1) - start


def k_score(s, pos, K, thr=None):
    """윈도우 점수 s(시간순)에서 '연속 K개 윈도우의 최솟값'의 최댓값. thr가 있으면 첫 경보 시각(초)도."""
    if len(s) < K:
        return -np.inf, np.nan
    m = np.lib.stride_tricks.sliding_window_view(s, K).min(axis=1) if K > 1 else s
    t = np.nan
    if thr is not None:
        hit = np.where(m > thr)[0]
        if len(hit):
            t = (pos[hit[0] + K - 1] + 1) / HZ
    return float(m.max()), t


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def main():
    ap = argparse.ArgumentParser()
    root = os.path.join(os.path.dirname(HERE), "outputs")
    ap.add_argument("--scripts_dir", default=os.path.join(os.path.dirname(HERE), "src"))
    ap.add_argument("--data_dir", default=os.path.join(os.path.dirname(HERE), "data"))
    ap.add_argument("--orig_outlier", default=None)
    ap.add_argument("--step0_dir", default=f"{root}/step0")
    ap.add_argument("--step1_dir", default=f"{root}/step1_w10")
    ap.add_argument("--step1_20_dir", default=f"{root}/step1", help="20행 1단계 결과 ([5] 비교용). 빈 문자열이면 생략")
    ap.add_argument("--out_dir", default=f"{root}/step2b")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    sys.path.insert(0, args.scripts_dir)
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import tensorflow as tf
    import kamp_v7_experiments as k7

    cfg = json.load(open(os.path.join(args.step1_dir, "step1_config.json"), encoding="utf-8"))
    SEQ, L_eval = int(cfg["seq"]), int(cfg["L_eval"])
    FEAT = list(k7.ALL_FEAT)
    print(f"윈도우 {SEQ}행, 판정 대상 길이 >= {L_eval}행, 피처 {FEAT}")

    bt = pd.read_csv(os.path.join(args.step0_dir, "burst_table.csv"))
    bt["purged"] = bt.purged.astype(str).str.lower().eq("true")
    nb = bt[(bt.file == "normal") & ~bt.purged & (bt.length >= L_eval)].sort_values("start").reset_index(drop=True)
    ab = bt[(bt.file == "anomaly") & (bt.length >= L_eval)].sort_values("start").reset_index(drop=True)
    orig = args.orig_outlier or glob.glob(os.path.join(args.data_dir, "*.zip"))[0]
    Xn, Xa, _, _ = k7.load(args.data_dir, orig)

    S = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(os.path.join(args.step1_dir, "scores", "CNN_AE_*.csv")))],
                  ignore_index=True)
    seeds, folds = sorted(S.seed.unique()), sorted(S.fold.unique())

    # ---------------------------------------------------------------- 저장 모델로 윈도우 점수 재계산
    W = {}       # (seed, fold, role, burst_id) -> (s, ch, pos)
    repro = []
    for sd in seeds:
        for k in folds:
            pre = os.path.join(args.step1_dir, "models", f"CNN_AE_s{sd}_f{k}")
            model = tf.keras.models.load_model(pre + ".keras", compile=False)
            sc = np.load(pre + "_scaler.npz")
            dmin, rng = sc["data_min"], sc["data_max"] - sc["data_min"]
            rng = np.where(rng == 0, 1.0, rng)
            pool = nb[nb.block != k].reset_index(drop=True)
            cal = pool[(np.arange(len(pool)) % CAL_EVERY) == CAL_EVERY - 1]
            parts = [("cal", cal, Xn), ("test", nb[nb.block == k], Xn), ("anom", ab, Xa)]
            for role, df, X in parts:
                Ws, owners, poss = [], [], []
                for i, r in enumerate(df.itertuples()):
                    w, p = burst_windows(X, r.start, r.end, SEQ)
                    Ws.append(w); owners.append(np.full(len(w), i)); poss.append(p)
                Wa = np.concatenate(Ws)
                Wt = np.clip((Wa - dmin) / rng, -1, 3).astype(np.float32)
                e = np.square(Wt - model.predict(Wt, batch_size=1024, verbose=0))
                s_all, ch_all = e.mean(axis=(1, 2)), e.mean(axis=1)
                own, pos = np.concatenate(owners), np.concatenate(poss)
                for i, b in enumerate(df.burst_id.values):
                    m = own == i
                    W[(sd, k, role, b)] = (s_all[m], ch_all[m], pos[m])
            # 재현 점검
            g = S[(S.seed == sd) & (S.fold == k)]
            saved = g.set_index(["role", "burst_id"]).score
            diffs = [abs(W[(sd, k, ro, b)][0].max() - v) / max(abs(v), 1e-12) for (ro, b), v in saved.items()]
            cal_q = np.quantile([W[(sd, k, "cal", b)][0].max() for b in cal.burst_id], 0.995)
            thr_saved = float(g.thr_q995.iloc[0])
            repro.append(dict(seed=sd, fold=k, max_rel_score_diff=max(diffs),
                              thr_saved=thr_saved, thr_recalc=cal_q, thr_rel_diff=abs(cal_q - thr_saved) / thr_saved))
            tf.keras.backend.clear_session()
    R = pd.DataFrame(repro)
    R.to_csv(os.path.join(args.out_dir, "repro_check.csv"), index=False)
    print("\n" + "=" * 30, "[0] 재현 점검 (상대 오차, 1e-4 미만이면 정상)")
    print(f"버스트 점수 최대 {R.max_rel_score_diff.max():.2e}, 임곗값 최대 {R.thr_rel_diff.max():.2e}")
    if R.max_rel_score_diff.max() > 1e-3 or R.thr_rel_diff.max() > 1e-3:
        print("!! 재현 불일치. 아래 분석을 믿지 말고 원인부터 확인하세요.")
        print(R.to_string(index=False))

    # ---------------------------------------------------------------- [1] 오경보 버스트
    print("\n" + "=" * 30, "[1] 오경보 버스트 (K=1, Q995)")
    te = S[S.role == "test"].merge(bt[["file", "burst_id", "start", "end"]], on=["file", "burst_id"])
    te["ratio"] = te.score / te.thr_q995
    fa = te[te.ratio > 1]
    pb = fa.groupby("burst_id").agg(fold=("fold", "first"), state=("state", "first"), start=("start", "first"),
                                    length=("length", "first"), seeds=("seed", "nunique"),
                                    max_ratio=("ratio", "max")).reset_index()
    pb = pb.sort_values(["seeds", "max_ratio"], ascending=False)
    pb.to_csv(os.path.join(args.out_dir, "fa_bursts.csv"), index=False)
    print(f"고유 {len(pb)}개, 시드 수별: {pb.seeds.value_counts().sort_index(ascending=False).to_dict()}")
    print(pb.round(2).to_string(index=False))
    for b in [178, 258, 295, 569]:
        r = te[te.burst_id == b]
        if len(r):
            print(f"  20행에서 반복 오경보였던 버스트 {b}: 10행 점수비 " +
                  ", ".join(f"s{int(x.seed)} {x.ratio:.2f}" for x in r.itertuples()))

    # ---------------------------------------------------------------- [2] 길이별 오경보율
    print("\n" + "=" * 30, "[2] 버스트 길이별 오경보율 (시드 평균)")
    te["len_bin"] = pd.cut(te.length, LEN_BINS, right=False, labels=[f"{a}-{b - 1}" for a, b in zip(LEN_BINS, LEN_BINS[1:])])
    te["n_win"] = te.length - SEQ + 1
    lb = te.groupby(["len_bin", "seed"]).agg(n=("ratio", "size"), fa=("ratio", lambda x: int((x > 1).sum())))
    lb = lb.groupby("len_bin").agg(n_bursts=("n", "first"), fa_mean=("fa", "mean"))
    lb["fa_rate"] = lb.fa_mean / lb.n_bursts
    lb["win_per_burst"] = te.groupby("len_bin").n_win.mean()
    print(lb.round(4).to_string())
    lb.to_csv(os.path.join(args.out_dir, "fa_by_length.csv"))

    # ---------------------------------------------------------------- [3] 지속 규칙 K
    print("\n" + "=" * 30, "[3] 지속 규칙 K (K마다 보정 세트 Q995로 임곗값 재설정)")
    rows = []
    for K in KS:
        for sd in seeds:
            for k in folds:
                calk = [k_score(*W[(sd, k, "cal", b)][::2], K)[0] for b in nb[nb.block != k].reset_index(drop=True)
                        .pipe(lambda p: p[(np.arange(len(p)) % CAL_EVERY) == CAL_EVERY - 1]).burst_id]
                calk = np.array([c for c in calk if np.isfinite(c)])
                thr = float(np.quantile(calk, 0.995))
                for role, df in [("test", nb[nb.block == k]), ("anom", ab)]:
                    for b, L in zip(df.burst_id, df.length):
                        s, _, pos = W[(sd, k, role, b)]
                        v, t = k_score(s, pos, K, thr)
                        rows.append(dict(K=K, seed=sd, fold=k, role=role, burst_id=b, length=L,
                                         judgeable=np.isfinite(v), alarm=v > thr, alarm_s=t))
    KD = pd.DataFrame(rows)
    KD.to_csv(os.path.join(args.out_dir, "k_rule_bursts.csv"), index=False)
    out = []
    for K, g in KD.groupby("K"):
        t, a = g[g.role == "test"], g[g.role == "anom"]
        per = t.groupby("seed").alarm.sum()
        n_t = t.groupby("seed").size().iloc[0]
        ci = [wilson(x, n_t) for x in per]
        det = a.groupby(["seed", "fold"]).alarm.sum()
        out.append(dict(K=K, fa_per_seed="/".join(str(int(x)) for x in per), n_test=int(n_t),
                        fa_rate=per.mean() / n_t, ci_lo=min(c[0] for c in ci), ci_hi=max(c[1] for c in ci),
                        unjudgeable_normal=int((~t.judgeable).sum() / len(seeds)),
                        det_min=int(det.min()), n_anom=int(a.groupby(["seed", "fold"]).size().iloc[0]),
                        unjudgeable_anom=int((~a[(a.seed == seeds[0]) & (a.fold == folds[0])].judgeable).sum()),
                        alarm_s_median=a.alarm_s.median(), alarm_s_max=a.alarm_s.max()))
    KO = pd.DataFrame(out)
    KO.to_csv(os.path.join(args.out_dir, "k_rule_summary.csv"), index=False)
    print(KO.round(4).to_string(index=False))

    # ---------------------------------------------------------------- [4] 피처별 오차 기여
    print("\n" + "=" * 30, "[4] 최고 점수 윈도우의 피처별 오차 비중 (사후 분석)")
    rows = []
    for (sd, k, role, b), (s, ch, pos) in W.items():
        if role == "cal" or len(s) == 0:
            continue
        j = int(np.argmax(s))
        tr = te[(te.seed == sd) & (te.fold == k) & (te.burst_id == b)]
        kind = "anomaly" if role == "anom" else ("false_alarm" if len(tr) and tr.ratio.iloc[0] > 1 else "normal_ok")
        share = ch[j] / ch[j].sum()
        rows.append(dict(seed=sd, fold=k, burst_id=b, kind=kind, **{f: share[i] for i, f in enumerate(FEAT)},
                         **{f"abs_{f}": ch[j][i] for i, f in enumerate(FEAT)}))
    C = pd.DataFrame(rows)
    C.to_csv(os.path.join(args.out_dir, "channel_contrib.csv"), index=False)
    # 같은 버스트가 시드·폴드마다 반복되므로 버스트 단위로 평균 (중복 제거)
    CU = C.groupby(["kind", "burst_id"])[FEAT + [f"abs_{f}" for f in FEAT]].mean().reset_index()
    print("고유 버스트 수:", CU.kind.value_counts().to_dict())
    print("구성비 (버스트 단위 중앙값):")
    print(CU.groupby("kind")[FEAT].median().round(3).to_string())
    print("\n절대 오차 (버스트 단위 중앙값):")
    print(CU.groupby("kind")[[f"abs_{f}" for f in FEAT]].median().round(5).to_string())
    from sklearn.metrics import roc_auc_score
    sub = CU[CU.kind.isin(["false_alarm", "anomaly"])]
    if sub.kind.nunique() == 2:
        y = (sub.kind == "anomaly").astype(int)
        print("\n오경보 vs 이상 구분 AUC, 버스트 단위 (사후 진단)")
        print("  절대 오차:", {f: round(roc_auc_score(y, sub[f"abs_{f}"]), 3) for f in FEAT})
        print("  구성비   :", {f: round(roc_auc_score(y, sub[f]), 3) for f in FEAT},
              "← 이상이 전체적으로 강해서 절대 오차 AUC는 어느 채널이든 높게 나옴. 채널 특이성은 구성비로 판단")

    # ---------------------------------------------------------------- [5] 공통 버스트로 10행 vs 20행
    if args.step1_20_dir:
        print("\n" + "=" * 30, "[5] 공통 버스트 비교 (탐색적, 사후)")
        S20 = pd.concat([pd.read_csv(p) for p in
                         sorted(glob.glob(os.path.join(args.step1_20_dir, "scores", "CNN_AE_*.csv")))], ignore_index=True)
        S10 = S.copy()
        for X_ in (S10, S20):
            X_["ratio"] = X_.score / X_.thr_q995
        a10 = S10[S10.role == "anom"].groupby("burst_id").agg(length=("length", "first"), min_ratio_w10=("ratio", "min"))
        a20 = S20[S20.role == "anom"].groupby("burst_id").ratio.min().rename("min_ratio_w20")
        A = a10.join(a20).sort_values("min_ratio_w10")
        A.to_csv(os.path.join(args.out_dir, "common_anom_ratio.csv"))
        print("이상 버스트별 최소 점수비 (w20이 NaN = 20행에서는 판정 불가였던 버스트):")
        print(A.round(2).to_string())
        com = A.dropna()
        print(f"공통 {len(com)}개 기준 가장 약한 이상: 10행 {com.min_ratio_w10.min():.2f}, 20행 {com.min_ratio_w20.min():.2f}")

        t10 = S10[(S10.role == "test") & (S10.length >= 20)]
        t20 = S20[S20.role == "test"]
        print("\n공통 정상 버스트의 분위수별 초과율 (시드 평균, 꼬리로 갈수록 임곗값 추정 잡음이 커짐):")
        rows = []
        for name, t in [("w10", t10), ("w20", t20)]:
            r = dict(window=name, n=int(t.groupby("seed").size().iloc[0]))
            for q in ["q950", "q990", "q995", "max"]:
                r[q] = (t.score > t[f"thr_{q}"]).groupby(t.seed).mean().mean()
            rows.append(r)
        print(pd.DataFrame(rows).round(4).to_string(index=False))

        m = t10.merge(t20, on=["seed", "fold", "burst_id"], suffixes=("10", "20"))
        b = m.groupby("burst_id").agg(fold=("fold", "first"), f10=("ratio10", lambda x: int((x > 1).sum())),
                                      f20=("ratio20", lambda x: int((x > 1).sum())))
        b["d"] = b.f20 - b.f10
        print(f"\n공통 정상 {len(b)}버스트, 3시드 합 오경보: 10행 {b.f10.sum()}, 20행 {b.f20.sum()} "
              f"| 10행만 더 경보 {(b.d < 0).sum()}개, 20행만 더 경보 {(b.d > 0).sum()}개")
        print("시드별 (10행 / 20행):", m.groupby("seed").apply(
            lambda g: f"{int((g.ratio10 > 1).sum())}/{int((g.ratio20 > 1).sum())}").to_dict())
        rng = np.random.default_rng(0)
        d = b.d.to_numpy()
        ci_b = np.percentile([rng.choice(d, len(d)).sum() for _ in range(10000)], [2.5, 97.5])
        fold_sums = b.groupby("fold").d.sum().to_numpy()
        ci_f = np.percentile([rng.choice(fold_sums, len(fold_sums)).sum() for _ in range(10000)], [2.5, 97.5])
        print(f"20행-10행 차이(합 {d.sum()}) 95% 구간: 버스트 단위 {ci_b}, 폴드(블록) 단위 {ci_f}")
        print("  주의: 두 구간 모두 모델(시드)과 임곗값 추정 변동을 반영하지 못함 → 탐색적 결과로만 보고")
        b.to_csv(os.path.join(args.out_dir, "common_normal_paired.csv"))

    # ---------------------------------------------------------------- [6] 연속 2사이클 경보 등급
    print("\n" + "=" * 30, "[6] 경보 등급: 연속 2사이클 = 긴급 (사전 정의, 탐색적)")
    tsn = pd.to_datetime(pd.read_csv(os.path.join(args.data_dir, "press_data_normal.csv")).TimeStamp)
    if orig.endswith(".zip"):
        import zipfile
        with zipfile.ZipFile(orig) as z:
            nm = [x for x in z.namelist() if x.lower().endswith("outlier_data.csv")][0]
            with z.open(nm) as f:
                tsa = pd.to_datetime(pd.read_csv(f).TimeStamp)
    else:
        tsa = pd.to_datetime(pd.read_csv(orig).TimeStamp)
    tstart = {("normal", r.burst_id): tsn.iloc[r.start] for r in nb.itertuples()}
    tstart.update({("anomaly", r.burst_id): tsa.iloc[r.start] for r in ab.itertuples()})

    def gaps(df, file):
        t = np.array([tstart[(file, b)] for b in df.sort_values("start").burst_id], dtype="datetime64[ns]")
        return np.diff(t).astype("timedelta64[ms]").astype(float) / 1000
    g_n = np.concatenate([gaps(nb[nb.block == k], "normal") for k in folds])
    g_a = gaps(ab, "anomaly")
    print("인접 판정 가능 사이클의 시작 간격(초) - 정상:", np.round(np.percentile(g_n, [10, 50, 90]), 1),
          "| 이상:", np.round(np.percentile(g_a, [10, 50, 90]), 1), "(10/50/90 백분위)")

    rows = []
    for (sd, k), g in S.groupby(["seed", "fold"]):
        for role, file in [("test", "normal"), ("anom", "anomaly")]:
            h = g[g.role == role].merge(bt[["file", "burst_id", "start"]], on=["file", "burst_id"]).sort_values("start")
            al = (h.score > h.thr_q995).to_numpy()
            urgent = np.r_[False, al[1:] & al[:-1]]
            r = dict(seed=sd, fold=k, role=role, n=len(h), single=int(al.sum()), urgent=int(urgent.sum()))
            if role == "anom":
                t0 = tstart[("anomaly", h.burst_id.iloc[0])]
                hs = [i for i in range(len(h)) if al[i]]
                hu = [i for i in range(len(h)) if urgent[i]]
                f = lambda i: (tstart[("anomaly", h.burst_id.iloc[i])] - t0).total_seconds() + h.alarm_s.iloc[i]
                r["first_single_s"] = f(hs[0]) if hs else np.nan
                r["first_urgent_s"] = f(hu[0]) if hu else np.nan
            rows.append(r)
    U = pd.DataFrame(rows)
    U.to_csv(os.path.join(args.out_dir, "alarm_grade.csv"), index=False)
    un, ua = U[U.role == "test"], U[U.role == "anom"]
    print("정상 - 시드별 단일 경보(주의):", un.groupby("seed").single.sum().tolist(),
          "/ 연속 2사이클(긴급):", un.groupby("seed").urgent.sum().tolist(), f"(시드당 {int(un.groupby('seed').n.sum().iloc[0])}사이클)")
    print("이상 - 첫 판정 가능 이상 사이클 시작 기준 첫 경보까지(초): 주의 중앙값",
          round(ua.first_single_s.median(), 2), "/ 긴급 중앙값", round(ua.first_urgent_s.median(), 2),
          f"(최대 {ua.first_urgent_s.max():.2f})")
    print("  주의: 이상 파일은 모든 사이클이 이상이므로 '연속 경보'는 실데이터로 검증되지 않음. 1회성 충격 고장은 '주의'로만 잡힘")
    print(f"\n저장 완료: {args.out_dir}")


if __name__ == "__main__":
    main()
