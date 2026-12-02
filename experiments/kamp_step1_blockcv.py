"""
KAMP 3번 과제 - 1단계: 시간 블록 교차검증 평가 틀 (사이클 모델 4종 + CNN_AE, 동일 조건)

사전 고정 규칙 (결과를 보기 전에 정함, 이상 라벨 미사용)
  - 판정 단위: 버스트(사이클). 판정 가능 = 길이 >= L_min (0단계에서 정상만으로 결정)
  - 분할: 0단계 블록 5개(경계 버림 버스트 제외). 폴드 k = 블록 k 평가, 나머지 4블록 학습
  - 보정 세트: 학습 4블록의 판정 가능 버스트를 시간순으로 놓고 5개마다 1개(20%). 나머지 80%로 학습
  - 임곗값: 보정 세트 버스트 점수의 Q995 (민감도: Q95, Q99, 최댓값)
  - 사이클 모델 특징: 0단계 prefix 안정성 기준을 L_min에서 통과한 특징만. 양수 특징은 log 후 표준화
  - CNN_AE: v7 구조·학습 그대로(jitter05_scale, mean 점수), 윈도우 점수의 버스트 내 최댓값 = 버스트 점수(K=1)
            조기종료 검증에도 보정 세트를 사용 (기존 final과 같은 구조)
  - 이상 버스트: 학습·임곗값·선택에 쓰지 않고, 각 폴드 모델로 판정 가능 버스트 전부를 평가

실행 (Colab, GPU):
  python experiments/kamp_step1_blockcv.py --data_dir data
  빠른 동작 확인: --seeds 0 --epochs 2 --out_dir /content/step1_test
  중간에 끊겨도 같은 명령을 다시 실행하면 끝난 (모델, 시드, 폴드)는 건너뛴다.
"""
import os, sys, glob, json, argparse, time, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
HZ, SEQ = 10.0, 20               # SEQ는 --seq로 바꿀 수 있음 (윈도우 길이 실험)
COMMON_LEN = 20                  # 윈도우 길이와 무관하게 모든 설정이 판정하는 공통 버스트 기준
QS = [0.95, 0.99, 0.995, 1.0]
MAIN_Q = 0.995
CAL_EVERY = 5
GROUP = {"train_zone": "general", "pre_quiet": "general", "quiet": "quiet", "active": "active",
         "anomaly": "anomaly"}
CYCLE_MODELS = ["C_Stat3Sigma", "C_Mahalanobis", "C_PCA_SPE", "C_IForest"]
DETERMINISTIC = {"C_Stat3Sigma", "C_Mahalanobis", "C_PCA_SPE"}   # 시드 무관 → 첫 시드만 실행
ALL_MODELS = CYCLE_MODELS + ["CNN_AE"]


def qname(q):
    return "max" if q == 1.0 else f"q{int(round(q * 1000)):03d}"


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


# ---------------------------------------------------------------- 사이클 모델
def cycle_fit(name, Ffit, seed, feats):
    from sklearn.preprocessing import StandardScaler
    pos = [c for c in feats if c != "vib_corr"]

    def T(F):
        X = F[feats].astype(float).copy()
        for c in pos:
            X[c] = np.log(np.maximum(X[c].to_numpy(), 1e-12))
        return X.to_numpy()

    ss = StandardScaler().fit(T(Ffit))
    Z = lambda F: ss.transform(T(F))
    Zf = Z(Ffit)
    if name == "C_Stat3Sigma":
        return lambda F: np.abs(Z(F)).max(axis=1)
    if name == "C_Mahalanobis":
        from sklearn.covariance import LedoitWolf
        lw = LedoitWolf().fit(Zf)
        return lambda F: lw.mahalanobis(Z(F))
    if name == "C_PCA_SPE":
        from sklearn.decomposition import PCA
        pca = PCA(n_components=0.9, random_state=seed).fit(Zf)
        return lambda F: np.mean((Z(F) - pca.inverse_transform(pca.transform(Z(F)))) ** 2, axis=1)
    if name == "C_IForest":
        from sklearn.ensemble import IsolationForest
        iso = IsolationForest(n_estimators=300, random_state=seed).fit(Zf)
        return lambda F: -iso.score_samples(Z(F))
    raise ValueError(name)


# ---------------------------------------------------------------- CNN (윈도우 → 버스트)
def burst_windows(X, start, end):
    idx = np.arange(start, end - SEQ + 2)
    W = np.stack([X[i:i + SEQ] for i in idx]).astype(np.float32)
    return W, (idx + SEQ - 1) - start            # pos = 윈도우 끝 행의 버스트 내 위치


class CNNFold:
    def __init__(self, k7, WIN, fit_keys, cal_keys, seed, args):
        import tensorflow as tf
        from sklearn.preprocessing import MinMaxScaler
        NF = k7.NF
        Wfit = np.concatenate([WIN[k][0] for k in fit_keys])
        Wcal = np.concatenate([WIN[k][0] for k in cal_keys])
        mm = MinMaxScaler().fit(Wfit.reshape(-1, NF))
        self.tr = lambda W: np.clip(mm.transform(W.reshape(-1, NF)).reshape(W.shape), -1, 3).astype(np.float32)
        Wf, Wc = self.tr(Wfit), self.tr(Wcal)
        feat_std = Wf.reshape(-1, NF).std(axis=0)
        tf.keras.utils.set_random_seed(seed)
        aug = k7.make_augment(k7.AUG_CONFIGS["jitter05_scale"], feat_std)
        # k7.train_keras_ae("CNN_AE", ...)와 같은 내용. 모델 객체를 저장하려고 직접 작성
        m = k7.build_cnn_ae()
        m.compile(optimizer=k7.optimizers.Adam(1e-3), loss="mse")
        cb = [k7.ReduceLROnPlateau(monitor="val_loss", factor=0.7, patience=50, verbose=0),
              k7.EarlyStopping(monitor="val_loss", min_delta=1e-6, patience=args.patience,
                               mode="min", restore_best_weights=True)]
        h = m.fit(k7.make_dataset(Wf, aug, args.batch, seed), epochs=args.epochs,
                  validation_data=(Wc, Wc), callbacks=cb, verbose=0)
        self.model, self.mm = m, mm
        self.pred = lambda W: m.predict(W, batch_size=512, verbose=0)
        self.epochs_run, self.best_val = len(h.history["loss"]), float(min(h.history["val_loss"]))
        self.n_fit_windows = len(Wf)
        self.WIN = WIN

    def save(self, prefix):
        self.model.save(prefix + ".keras")
        np.savez(prefix + "_scaler.npz", data_min=self.mm.data_min_, data_max=self.mm.data_max_)

    def window_scores(self, keys):
        W = np.concatenate([self.WIN[k][0] for k in keys])
        Ws = self.tr(W)
        e = np.square(Ws - self.pred(Ws))
        s, ch = e.mean(axis=(1, 2)), e.mean(axis=1)
        owner = np.concatenate([[i] * len(self.WIN[k][1]) for i, k in enumerate(keys)])
        pos = np.concatenate([self.WIN[k][1] for k in keys])
        return s, ch, owner, pos


# ---------------------------------------------------------------- 요약
def summarize(S, out_dir):
    from sklearn import metrics
    fold_rows = []
    for (m, sd, k), g in S.groupby(["model", "seed", "fold"]):
        te, an = g[g.role == "test"], g[g.role == "anom"]
        thr = float(g[f"thr_{qname(MAIN_Q)}"].iloc[0])
        y = np.r_[np.zeros(len(te)), np.ones(len(an))]
        sc = np.r_[te.score, an.score]
        r = dict(model=m, seed=sd, fold=k, thr=thr, n_test=len(te), fa=int((te.score > thr).sum()),
                 n_anom=len(an), det=int((an.score > thr).sum()),
                 auc_pr=metrics.average_precision_score(y, sc), roc_auc=metrics.roc_auc_score(y, sc),
                 norm_max_ratio=te.score.max() / thr, anom_min_ratio=an.score.min() / thr)
        for grp in ["general", "quiet", "active"]:
            t = te[te.group == grp]
            r[f"n_{grp}"], r[f"fa_{grp}"] = len(t), int((t.score > thr).sum())
        for q in QS:
            tq = float(g[f"thr_{qname(q)}"].iloc[0])
            r[f"fa_{qname(q)}"], r[f"det_{qname(q)}"] = int((te.score > tq).sum()), int((an.score > tq).sum())
        dt = an.loc[an.score > thr, "alarm_s"]
        r["alarm_s_median"] = float(dt.median()) if len(dt) else np.nan
        tec, anc = te[te.length >= COMMON_LEN], an[an.length >= COMMON_LEN]
        r.update(n_test_common=len(tec), fa_common=int((tec.score > thr).sum()),
                 n_anom_common=len(anc), det_common=int((anc.score > thr).sum()))
        fold_rows.append(r)
    F = pd.DataFrame(fold_rows)
    F.to_csv(os.path.join(out_dir, "step1_fold_summary.csv"), index=False)

    model_rows = []
    for m, g in F.groupby("model", sort=False):
        per_seed = g.groupby("seed").agg(fa=("fa", "sum"), n=("n_test", "sum"))
        # 시드는 같은 버스트를 다시 평가하므로 합산하지 않는다. CI는 시드별 Wilson 구간의 합집합.
        cis = [wilson(a, b) for a, b in zip(per_seed.fa, per_seed.n)]
        r = dict(model=m, n_seeds=len(per_seed),
                 fa_per_seed="/".join(str(int(x)) for x in per_seed.fa), n_test_bursts=int(per_seed.n.iloc[0]),
                 fa_rate=float((per_seed.fa / per_seed.n).mean()),
                 fa_ci_lo=min(c[0] for c in cis), fa_ci_hi=max(c[1] for c in cis),
                 det_min=int(g.det.min()), det_max=int(g.det.max()), n_anom=int(g.n_anom.iloc[0]),
                 auc_pr_mean=g.auc_pr.mean(), auc_pr_min=g.auc_pr.min(),
                 norm_max_ratio=g.norm_max_ratio.max(), anom_min_ratio=g.anom_min_ratio.min(),
                 separated_folds=f"{int((g.norm_max_ratio < g.anom_min_ratio).sum())}/{len(g)}",
                 alarm_s_median=g.alarm_s_median.median())
        pc = g.groupby("seed").agg(fa=("fa_common", "sum"), n=("n_test_common", "sum"))
        r.update(fa_common_per_seed="/".join(str(int(x)) for x in pc.fa), n_test_common=int(pc.n.iloc[0]),
                 fa_common_rate=float((pc.fa / pc.n).mean()),
                 det_common_min=int(g.det_common.min()), n_anom_common=int(g.n_anom_common.iloc[0]))
        for grp in ["general", "quiet", "active"]:      # 시드 평균 오경보 / 시드당 버스트 수
            gs = g.groupby("seed")[[f"fa_{grp}", f"n_{grp}"]].sum()
            r[f"fa_{grp}"] = f"{gs[f'fa_{grp}'].mean():.2g}/{int(gs[f'n_{grp}'].iloc[0])}"
        for q in QS:
            r[f"fa_{qname(q)}"] = round(g[f"fa_{qname(q)}"].sum() / len(per_seed), 2)
            r[f"detmin_{qname(q)}"] = int(g[f"det_{qname(q)}"].min())
        model_rows.append(r)
    M = pd.DataFrame(model_rows)
    M.to_csv(os.path.join(out_dir, "step1_model_summary.csv"), index=False)
    return F, M


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scripts_dir", default=os.path.join(os.path.dirname(HERE), "src"))
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--orig_outlier", default=None)
    ap.add_argument("--step0_dir", default="outputs/step0")
    ap.add_argument("--out_dir", default="outputs/step1")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--models", nargs="+", default=ALL_MODELS, choices=ALL_MODELS)
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--patience", type=int, default=80)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--deterministic", action="store_true", help="tf op determinism (느려질 수 있음)")
    ap.add_argument("--seq", type=int, default=20, help="CNN 윈도우 길이 (짝수)")
    ap.add_argument("--eval_min_len", type=int, default=None,
                    help="판정 대상 최소 버스트 길이. 기본값 max(L_min, seq). 윈도우 실험에서는 seq와 같게")
    ap.add_argument("--feat_set", choices=["all", "raw3"], default="all",
                    help="CNN 입력 피처. all = 5피처(채택), raw3 = 원신호 3채널만(롤링 피처 제외, 진단용)")
    args = ap.parse_args()
    if args.feat_set != "all" and any(m in CYCLE_MODELS for m in args.models):
        raise SystemExit("--feat_set raw3는 CNN 전용입니다. --models CNN_AE로 실행하세요.")
    global SEQ
    SEQ = args.seq
    assert SEQ % 2 == 0, "CNN 구조(풀링 2배)상 윈도우 길이는 짝수여야 합니다"
    os.makedirs(os.path.join(args.out_dir, "scores"), exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "windows"), exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "models"), exist_ok=True)

    # ---- 0단계 산출물 (정상만으로 정한 값)
    s0 = json.load(open(os.path.join(args.step0_dir, "step0_summary.json"), encoding="utf-8"))
    L_min = s0["L_min"] or 20
    piv = pd.read_csv(os.path.join(args.step0_dir, "prefix_stability_pivot.csv"), index_col=0)
    piv.columns = [int(float(c)) for c in piv.columns]
    feats = piv.index[piv[L_min] >= s0["stab_thr"]].tolist()
    bt = pd.read_csv(os.path.join(args.step0_dir, "burst_table.csv"))
    ft = pd.read_csv(os.path.join(args.step0_dir, "burst_features.csv"))
    bt = bt.merge(ft[["file", "burst_id"] + feats], on=["file", "burst_id"], how="left")
    for c in ["purged", "judgeable"]:
        bt[c] = bt[c].astype(str).str.lower().eq("true")
    bt["group"] = bt.state.map(GROUP)
    L_eval = args.eval_min_len or max(L_min, SEQ)   # 기본: 모든 모델(CNN 포함)이 같은 버스트를 판정
    assert L_eval >= SEQ, f"판정 길이({L_eval})가 윈도우({SEQ})보다 짧으면 CNN이 판정할 수 없습니다"
    if L_eval < L_min and any(m in CYCLE_MODELS for m in args.models):
        raise SystemExit(f"사이클 모델은 L_min({L_min}) 미만 버스트를 판정하지 않습니다. --models CNN_AE로 실행하세요.")
    print(f"윈도우 {SEQ}행, 판정 대상 길이 >= {L_eval}행")
    bt["judgeable"] = bt.length >= L_eval
    nb = bt[(bt.file == "normal") & ~bt.purged & bt.judgeable].sort_values("start").reset_index(drop=True)
    ab = bt[(bt.file == "anomaly") & bt.judgeable].sort_values("start").reset_index(drop=True)
    n_blocks = int(s0["n_blocks"])
    print(f"L_min={L_min}, 사이클 특징 {len(feats)}개: {feats}")
    print(f"평가 대상: 정상 {len(nb)}버스트(경계 버림·판정불가 제외), 이상 {len(ab)}/"
          f"{int((bt.file == 'anomaly').sum())}버스트")
    json.dump(dict(L_min=L_min, seq=SEQ, L_eval=L_eval, feat_set=args.feat_set, features=feats, cal_every=CAL_EVERY, main_q=MAIN_Q, qs=QS,
                   n_normal_eval=len(nb), n_anom_eval=len(ab), seeds=args.seeds, epochs=args.epochs,
                   patience=args.patience), open(os.path.join(args.out_dir, "step1_config.json"), "w"),
              ensure_ascii=False, indent=2)

    # ---- CNN용 윈도우 (k7 전처리 그대로)
    WIN, k7 = None, None
    if "CNN_AE" in args.models:
        sys.path.insert(0, args.scripts_dir)
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        import tensorflow as tf
        import kamp_v7_experiments as k7
        k7.SEQ = SEQ                 # build_cnn_ae가 모듈 전역 SEQ로 입력 크기를 정함
        if args.deterministic:
            tf.config.experimental.enable_op_determinism()
        print("GPU:", tf.config.list_physical_devices("GPU"))
        orig = args.orig_outlier or glob.glob(os.path.join(args.data_dir, "*.zip"))[0]
        Xn, Xa, _, _ = k7.load(args.data_dir, orig)
        if args.feat_set == "raw3":          # 롤링 피처(Vib_Corr, Curr_P2P) 제외. 모델 입력·출력 크기도 3으로
            n_raw = len(k7.USE_COL)
            Xn, Xa = Xn[:, :n_raw], Xa[:, :n_raw]
            k7.NF, k7.ALL_FEAT = n_raw, list(k7.USE_COL)
            print("피처: 원신호 3채널만 (진단용, 채택 모델 아님)")
        WIN = {}
        for df, X in [(nb, Xn), (ab, Xa)]:
            for r in df.itertuples():
                WIN[(r.file, r.burst_id)] = burst_windows(X, r.start, r.end)

    key = lambda df: list(zip(df.file, df.burst_id))
    log_path = os.path.join(args.out_dir, "step1_train_log.csv")

    for seed in args.seeds:
        for model in args.models:
            if model in DETERMINISTIC and seed != args.seeds[0]:
                continue
            for k in range(n_blocks):
                path = os.path.join(args.out_dir, "scores", f"{model}_s{seed}_f{k}.csv")
                if os.path.exists(path):
                    continue
                t0 = time.time()
                test = nb[nb.block == k]
                pool = nb[nb.block != k].reset_index(drop=True)
                cal_mask = (np.arange(len(pool)) % CAL_EVERY) == CAL_EVERY - 1
                fit, cal = pool[~cal_mask], pool[cal_mask]
                parts = [("cal", cal), ("test", test), ("anom", ab)]
                extra = dict(epochs_run=np.nan, best_val=np.nan, n_fit_windows=np.nan)   # 로그 열 수를 모델과 무관하게 고정

                if model == "CNN_AE":
                    cnn = CNNFold(k7, WIN, key(fit), key(cal), seed, args)
                    cnn.save(os.path.join(args.out_dir, "models", f"{model}_s{seed}_f{k}"))
                    scores, alarm_pos = {}, {}
                    win_save = {}
                    for role, df in parts:
                        s, ch, owner, pos = cnn.window_scores(key(df))
                        scores[role] = pd.Series(s).groupby(owner).max().reindex(range(len(df))).to_numpy()
                        alarm_pos[role] = (s, owner, pos)
                        if role != "cal":
                            win_save.update({f"{role}_score": s, f"{role}_ch": ch, f"{role}_owner": owner,
                                             f"{role}_pos": pos,
                                             f"{role}_burst": df.burst_id.to_numpy()})
                    extra = dict(epochs_run=cnn.epochs_run, best_val=cnn.best_val, n_fit_windows=cnn.n_fit_windows)
                else:
                    f = cycle_fit(model, fit, seed, feats)
                    scores = {role: f(df) for role, df in parts}

                thr = {qname(q): float(np.quantile(scores["cal"], q)) for q in QS}
                rows = []
                for role, df in parts:
                    d = pd.DataFrame(dict(model=model, seed=seed, fold=k, role=role, file=df.file.values,
                                          burst_id=df.burst_id.values, state=df.state.values,
                                          group=df.group.values, length=df.length.values,
                                          score=scores[role]))
                    for qn, v in thr.items():
                        d[f"thr_{qn}"] = v
                    tm = thr[qname(MAIN_Q)]
                    if model == "CNN_AE":       # 첫 경보 윈도우 끝 행까지의 시간 (버스트 시작 기준)
                        s, owner, pos = alarm_pos[role]
                        hit = pd.Series(pos[s > tm]).groupby(owner[s > tm]).min()
                        d["alarm_s"] = [(hit[i] + 1) / HZ if i in hit.index else np.nan for i in range(len(df))]
                    else:                       # 사이클 판정은 사이클이 끝나야 가능
                        d["alarm_s"] = np.where(d.score > tm, d.length / HZ, np.nan)
                    rows.append(d)
                out = pd.concat(rows, ignore_index=True)
                if model == "CNN_AE":
                    np.savez_compressed(os.path.join(args.out_dir, "windows", f"{model}_s{seed}_f{k}.npz"),
                                        thr=thr[qname(MAIN_Q)], **win_save)
                out.to_csv(path, index=False)
                te, an = out[out.role == "test"], out[out.role == "anom"]
                tm = thr[qname(MAIN_Q)]
                el = time.time() - t0
                pd.DataFrame([dict(model=model, seed=seed, fold=k, sec=round(el, 1), n_fit=len(fit),
                                   n_cal=len(cal), n_test=len(te), **extra)]).to_csv(
                    log_path, mode="a", header=not os.path.exists(log_path), index=False)
                print(f"{model:13s} s{seed} f{k} {el:6.0f}s | 오경보 {int((te.score > tm).sum()):2d}/{len(te)} "
                      f"| 이상 {int((an.score > tm).sum())}/{len(an)} "
                      f"| 정상max/thr {te.score.max() / tm:5.2f} 이상min/thr {an.score.min() / tm:6.2f}"
                      + (f" | ep {extra['epochs_run']}" if model == "CNN_AE" else ""), flush=True)

    S = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(os.path.join(args.out_dir, "scores", "*.csv")))],
                  ignore_index=True)
    S = S[S.model.isin(args.models)]
    F, M = summarize(S, args.out_dir)
    pd.set_option("display.width", 250)
    cols = ["model", "n_seeds", "fa_per_seed", "n_test_bursts", "fa_rate", "fa_ci_lo", "fa_ci_hi",
            "fa_general", "fa_quiet", "fa_active", "det_min", "det_max", "n_anom", "auc_pr_mean",
            "separated_folds", "norm_max_ratio", "anom_min_ratio", "alarm_s_median",
            "fa_common_per_seed", "fa_common_rate", "det_common_min", "n_anom_common"]
    print("\n=== 모델 요약 (Q995, 폴드 5개 합산) ===")
    print(M[cols].round(3).to_string(index=False))
    print("\n=== 임곗값 민감도 (시드 평균 오경보 수 / 폴드 최소 이상 탐지 수) ===")
    sens = [c for q in QS for c in (f"fa_{qname(q)}", f"detmin_{qname(q)}")]
    print(M[["model"] + sens].to_string(index=False))
    print("\n=== 블록별 (시드 평균) ===")
    print(F.groupby(["model", "fold"])[["fa", "n_test", "fa_quiet", "fa_active", "det"]].mean()
          .round(2).unstack("fold").to_string())
    print(f"\n저장 완료: {args.out_dir}")


if __name__ == "__main__":
    main()
