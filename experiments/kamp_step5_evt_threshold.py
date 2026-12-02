"""
KAMP 3번 과제 - G2: 임곗값 추정 방식 비교 (학습 없음, 10행 폴드 모델로 보정 점수만 다시 계산)

사전 고정 (10/3 16:15, 결과 보기 전)
  - 배경: F2에서 오경보율 변동의 주원인이 보정 약 70개로 정한 Q995(사실상 최댓값)의 추정 잡음이었다
  - 비교할 추정기 (모두 같은 보정 버스트 점수만 사용, 이상 라벨 미사용):
      EMP  : 경험적 Q995 (현재 채택 규칙)
      GPD  : 꼬리 적합. u = 보정 점수의 80% 분위수, 초과분(약 14개)에 일반화 파레토(위치 0) 적합 →
             Q995 = u + GPD.ppf((0.995 - 0.8) / 0.2). 적합 실패 시 EMP로 대체하고 횟수 보고
      LOGN : 보정 점수 전체에 로그정규 적합 → Q995
  - 평가 (10행 블록 CV, 시드 3 x 폴드 5): 시드별 정상 오경보율, 이상 17개 탐지(폴드·시드 최소), 이상 최소 점수비
    + 부트스트랩(B=1000, 보정 세트 복원 추출)로 시드별 오경보율 95% 범위 폭
  - 판정(사전 고정): 어떤 추정기가 EMP보다 (a) 시드 평균 오경보율이 명목 0.5%에 더 가깝고 (b) 부트스트랩 범위 폭이 좁으며
    (c) 이상 17/17을 모든 폴드·시드에서 유지하면 '개선안 후보'. 하나라도 어기면 '개선 근거 없음'
  - 채택 규칙(EMP)은 바꾸지 않는다. 4장 개선안의 근거로만 보고
  - 주의: 보정 약 70개 중 꼬리 14개로 적합하므로 GPD도 불안정할 수 있음 — 그 자체가 결과

실행:
  python kamp_step5_evt_threshold.py --data_dir <기본> --orig_outlier <outlier csv> --step0_dir <step0> \
      --step1_dir <step1_w10> --out_dir /kaggle/working/step5_evt
"""
import os, sys, glob, json, argparse, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
pd.set_option("display.width", 250)
HERE = os.path.dirname(os.path.abspath(__file__))
CAL_EVERY, Q, U_Q, B = 5, 0.995, 0.80, 1000


def est_emp(c):
    return float(np.quantile(c, Q)), False


def est_gpd(c):
    from scipy.stats import genpareto
    u = np.quantile(c, U_Q)
    exc = c[c > u] - u
    try:
        if len(exc) < 5:
            raise ValueError
        xi, _, beta = genpareto.fit(exc, floc=0)
        v = u + genpareto.ppf((Q - U_Q) / (1 - U_Q), xi, loc=0, scale=beta)
        if not np.isfinite(v) or v <= 0:
            raise ValueError
        return float(v), False
    except Exception:
        return float(np.quantile(c, Q)), True


def est_logn(c):
    from scipy.stats import norm
    lc = np.log(np.maximum(c, 1e-12))
    return float(np.exp(lc.mean() + norm.ppf(Q) * lc.std(ddof=1))), False


EST = {"EMP": est_emp, "GPD": est_gpd, "LOGN": est_logn}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scripts_dir", default=os.path.join(os.path.dirname(HERE), "src"))
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--orig_outlier", default=None)
    ap.add_argument("--step0_dir", required=True)
    ap.add_argument("--step1_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    sys.path.insert(0, args.scripts_dir)
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import tensorflow as tf
    import kamp_v7_experiments as k7
    from kamp_step4_threshold_boot import burst_max_scores, load_model

    cfg = json.load(open(os.path.join(args.step1_dir, "step1_config.json"), encoding="utf-8"))
    seq, L_eval = int(cfg["seq"]), int(cfg["L_eval"])
    orig = args.orig_outlier or glob.glob(os.path.join(args.data_dir, "*.zip"))[0]
    Xn, _, _, _ = k7.load(args.data_dir, orig)
    bt = pd.read_csv(os.path.join(args.step0_dir, "burst_table.csv"))
    bt["purged"] = bt.purged.astype(str).str.lower().eq("true")
    nb = bt[(bt.file == "normal") & ~bt.purged & (bt.length >= L_eval)].sort_values("start").reset_index(drop=True)
    S = pd.concat([pd.read_csv(p) for p in glob.glob(os.path.join(args.step1_dir, "scores", "CNN_AE_*.csv"))])
    seeds, folds = sorted(S.seed.unique()), sorted(S.fold.unique())

    D = {}
    for sd in seeds:
        for k in folds:
            m, dmin, rng = load_model(os.path.join(args.step1_dir, "models", f"CNN_AE_s{sd}_f{k}"))
            pool = nb[nb.block != k].reset_index(drop=True)
            cal = pool[(np.arange(len(pool)) % CAL_EVERY) == CAL_EVERY - 1]
            c = burst_max_scores(m, dmin, rng, Xn, cal, seq)
            g = S[(S.seed == sd) & (S.fold == k)]
            rel = abs(np.quantile(c, Q) - g.thr_q995.iloc[0]) / g.thr_q995.iloc[0]
            if rel > 1e-3:
                raise SystemExit(f"재현 불일치 (seed {sd}, fold {k}, {rel:.2e}). 중단.")
            D[(sd, k)] = (c, g[g.role == "test"].score.to_numpy(), g[g.role == "anom"].score.to_numpy())
            tf.keras.backend.clear_session()
    print("[재현 점검] 다시 계산한 보정 Q995 = 저장 임곗값 (전 폴드·시드 상대오차 < 1e-3) 통과")

    rs = np.random.default_rng(0)
    rows, fold_rows = [], []
    for name, fn in EST.items():
        for sd in seeds:
            fa, n, det_min, ratio_min, fails = 0, 0, 99, np.inf, 0
            boot = np.zeros(B)
            for k in folds:
                c, t, a = D[(sd, k)]
                thr, failed = fn(c)
                fails += failed
                fa += int((t > thr).sum()); n += len(t)
                det_min = min(det_min, int((a > thr).sum()))
                ratio_min = min(ratio_min, float(a.min() / thr))
                fold_rows.append(dict(est=name, seed=sd, fold=k, thr=thr, thr_emp=float(np.quantile(c, Q)),
                                      fa=int((t > thr).sum()), n_test=len(t), det=int((a > thr).sum()), n_anom=len(a)))
                for b in range(B):
                    boot[b] += (t > fn(rs.choice(c, len(c), replace=True))[0]).sum()
            rows.append(dict(est=name, seed=sd, fa=fa, n_test=n, fa_rate=fa / n, det_min=det_min,
                             n_anom=len(D[(sd, folds[0])][2]), anom_min_ratio=ratio_min, fit_fail=fails,
                             boot_p025=np.percentile(boot, 2.5) / n, boot_p975=np.percentile(boot, 97.5) / n))
    R = pd.DataFrame(rows)
    R["boot_width"] = R.boot_p975 - R.boot_p025
    R.to_csv(os.path.join(args.out_dir, "evt_by_seed.csv"), index=False)
    pd.DataFrame(fold_rows).to_csv(os.path.join(args.out_dir, "evt_by_fold.csv"), index=False)
    print("\n" + "=" * 30, "시드별 결과")
    print(R.round(4).to_string(index=False))

    T = R.groupby("est").agg(fa_rate_mean=("fa_rate", "mean"), fa_per_seed=("fa", lambda x: "/".join(map(str, x))),
                             det_min=("det_min", "min"), anom_min_ratio=("anom_min_ratio", "min"),
                             boot_width_mean=("boot_width", "mean"), fit_fail=("fit_fail", "sum")).reindex(list(EST))
    e = T.loc["EMP"]
    T["closer_to_0.5%"] = (T.fa_rate_mean - 0.005).abs() < abs(e.fa_rate_mean - 0.005)
    T["narrower"] = T.boot_width_mean < e.boot_width_mean
    T["keeps_17"] = T.det_min == T.loc["EMP", "det_min"]
    T["verdict"] = np.where(T.index == "EMP", "(기준: 채택 규칙)",
                            np.where(T["closer_to_0.5%"] & T.narrower & T.keeps_17, "개선안 후보", "개선 근거 없음"))
    T.to_csv(os.path.join(args.out_dir, "evt_summary.csv"))
    print("\n" + "=" * 30, "추정기 요약 (사전 고정 판정)")
    print(T.round(4).to_string())
    print(f"\n저장 완료: {args.out_dir}")


if __name__ == "__main__":
    main()
