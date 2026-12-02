"""
KAMP 3번 과제 - B단계: 1단계 결과 들여다보기 (학습 없음, 몇 초)
  [A] 산출물 점검: 저장된 폴드 모델 수, 폴드별 학습·보정·평가 버스트 수
  [B1] 오경보 버스트 목록: 어느 블록·상태·행인지, CNN 시드 간·모델 간 겹침
  [B2] 운전 상태별 CNN 점수 분포 + 점수와 신호 진폭의 관계 (조용한 구간 가설의 1차 확인)
  [B3] 이상 버스트: 모델별 최소 분리 여유, 놓친 버스트, CNN 경보 시점
실행: python experiments/kamp_step2a_inspect.py
"""
import os, glob, argparse
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 200)
SHORT = {"CNN_AE": "CNN", "C_PCA_SPE": "PCA", "C_Mahalanobis": "MAH", "C_IForest": "IF", "C_Stat3Sigma": "Z"}
CNN_EXTRA = ["epochs_run", "best_val", "n_fit_windows"]


def read_mixed_log(path):
    """1단계 초판은 사이클 모델 행(7열)과 CNN 행(10열)을 같은 CSV에 써서 열 수가 섞여 있다. 그대로 읽는다."""
    import csv
    with open(path, encoding="utf-8") as f:
        rows = list(csv.reader(f))
    head = rows[0]
    out = []
    for r in rows[1:]:
        if r == head or not r:
            continue
        names = head + [c for c in CNN_EXTRA if c not in head]
        out.append(dict(zip(names, r)))
    df = pd.DataFrame(out)
    for c in df.columns:
        if c != "model":
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step0_dir", default="outputs/step0")
    ap.add_argument("--step1_dir", default="outputs/step1")
    ap.add_argument("--out_dir", default="outputs/step2a")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    bt = pd.read_csv(os.path.join(args.step0_dir, "burst_table.csv"))
    ft = pd.read_csv(os.path.join(args.step0_dir, "burst_features.csv"))
    S = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(os.path.join(args.step1_dir, "scores", "*.csv")))],
                  ignore_index=True)
    S = S.merge(bt[["file", "burst_id", "start", "end"]], on=["file", "burst_id"], how="left")
    S["ratio"] = S.score / S.thr_q995
    S["m"] = S.model.map(SHORT)

    # ------------------------------------------------------------ [A] 산출물 점검
    print("=" * 30, "[A] 산출물 점검")
    nk = len(glob.glob(os.path.join(args.step1_dir, "models", "CNN_AE_*.keras")))
    ns = len(glob.glob(os.path.join(args.step1_dir, "models", "CNN_AE_*_scaler.npz")))
    nw = len(glob.glob(os.path.join(args.step1_dir, "windows", "CNN_AE_*.npz")))
    print(f"CNN 모델 {nk}개, 스케일러 {ns}개, 윈도우 점수 {nw}개 (기대: 각 15)")
    log = read_mixed_log(os.path.join(args.step1_dir, "step1_train_log.csv"))
    log = log.drop_duplicates(["model", "seed", "fold"], keep="last")
    sz = log[log.model == "CNN_AE"].groupby("fold")[["n_fit", "n_cal", "n_test"]].first()
    print("폴드별 버스트 수 (학습 / 보정 / 평가):")
    print(sz.to_string())
    if "n_fit_windows" in log.columns:
        print("CNN 학습 윈도우 수:", log[log.model == "CNN_AE"].groupby("fold").n_fit_windows.first().to_dict())

    # ------------------------------------------------------------ [B1] 오경보 버스트
    print("\n" + "=" * 30, "[B1] 오경보 버스트")
    te = S[S.role == "test"]
    fa = te[te.ratio > 1].copy()
    fa[["model", "seed", "fold", "burst_id", "state", "group", "start", "end", "length", "ratio"]].to_csv(
        os.path.join(args.out_dir, "fa_bursts_all.csv"), index=False)

    def per_burst(g):
        c = g[g.model == "CNN_AE"]
        o = g[g.model != "CNN_AE"]
        return pd.Series(dict(fold=int(g.fold.iloc[0]), state=g.state.iloc[0], start=int(g.start.iloc[0]),
                              length=int(g.length.iloc[0]), cnn_seeds=int(c.seed.nunique()),
                              cnn_max_ratio=round(float(c.ratio.max()), 2) if len(c) else np.nan,
                              others=",".join(sorted(o.m.unique()))))
    pb = fa.groupby("burst_id").apply(per_burst).reset_index()
    pb.to_csv(os.path.join(args.out_dir, "fa_bursts_overlap.csv"), index=False)

    cnn_pb = pb[pb.cnn_seeds > 0].sort_values(["cnn_seeds", "cnn_max_ratio"], ascending=False)
    print(f"CNN 오경보 버스트 (고유 {len(cnn_pb)}개) - 시드 3개 중 몇 개에서 경보:",
          cnn_pb.cnn_seeds.value_counts().sort_index(ascending=False).to_dict())
    print(cnn_pb.to_string(index=False))

    print("\n활발한 구간 오경보 (모든 모델):")
    act = fa[fa.group == "active"]
    print(act[["m", "seed", "fold", "burst_id", "start", "length", "ratio"]].round(2).to_string(index=False)
          if len(act) else "없음")

    print("\n모델 간 겹침: 사이클 모델 오경보 버스트 중 CNN도 경보한 비율")
    for m in [x for x in SHORT if x != "CNN_AE"]:
        b = set(fa[fa.model == m].burst_id)
        if b:
            both = b & set(fa[fa.model == "CNN_AE"].burst_id)
            print(f"  {SHORT[m]:4s}: {len(both)}/{len(b)}")

    # ------------------------------------------------------------ [B2] 상태별 점수 + 진폭 관계
    print("\n" + "=" * 30, "[B2] 운전 상태별 점수 (점수 / 임곗값)")
    te = te.copy()
    te["where"] = np.where(te.fold == 4, "f4_", "f0-3_") + te.group
    rows = []
    for (m, w), g in te.groupby(["m", "where"]):
        rows.append(dict(model=m, where=w, n=len(g), median=g.ratio.median(), q90=g.ratio.quantile(.9),
                         max=g.ratio.max(), fa_rate=(g.ratio > 1).mean()))
    st = pd.DataFrame(rows)
    st.to_csv(os.path.join(args.out_dir, "score_by_state.csv"), index=False)
    print(st.pivot(index="where", columns="model", values="median").round(3).to_string())
    print("\n(최댓값)")
    print(st.pivot(index="where", columns="model", values="max").round(2).to_string())

    print("\n점수와 신호 진폭의 순위 상관 (정상 평가 버스트, 시드 평균 점수비)")
    amp = ft[ft.file == "normal"][["burst_id", "v0_rms", "v1_rms", "cur_rms"]]
    rows = []
    for m, g in te.groupby("m"):
        a = g.groupby("burst_id").agg(ratio=("ratio", "mean"), group=("group", "first")).reset_index()
        a = a.merge(amp, on="burst_id")
        for scope, d in [("all", a), ("general", a[a.group == "general"])]:
            r = dict(model=m, scope=scope, n=len(d))
            for c in ["v0_rms", "v1_rms", "cur_rms"]:
                r[c] = spearmanr(d.ratio, d[c]).correlation
            rows.append(r)
    cr = pd.DataFrame(rows)
    cr.to_csv(os.path.join(args.out_dir, "score_amplitude_corr.csv"), index=False)
    print(cr.round(2).to_string(index=False))

    # ------------------------------------------------------------ [B3] 이상 버스트
    print("\n" + "=" * 30, "[B3] 이상 버스트")
    an = S[S.role == "anom"]
    rows = []
    for m, g in an.groupby("m"):
        pb_a = g.groupby("burst_id").ratio.min()
        missed = pb_a[pb_a <= 1]
        rows.append(dict(model=m, min_ratio=pb_a.min(), median_ratio=pb_a.median(),
                         missed_bursts=",".join(map(str, missed.index.tolist())) or "-"))
    print(pd.DataFrame(rows).round(2).to_string(index=False))

    missed_ids = set()
    for m, g in an.groupby("m"):
        missed_ids |= set(g[g.ratio <= 1].burst_id)
    for b in sorted(missed_ids):
        g = an[an.burst_id == b]
        info = g.iloc[0]
        print(f"\n놓친 이상 버스트 {b} (행 {int(info.start)}~{int(info.end)}, 길이 {int(info.length)}): "
              "모델별 최소 점수비 " + ", ".join(f"{k} {v:.2f}" for k, v in g.groupby("m").ratio.min().items()))

    c = an[an.model == "CNN_AE"]
    print("\nCNN 이상 버스트 경보 시점 (버스트 시작 기준, 초):",
          c.alarm_s.describe()[["min", "50%", "max"]].round(2).to_dict())
    print(f"\n저장 완료: {args.out_dir}")


if __name__ == "__main__":
    main()
