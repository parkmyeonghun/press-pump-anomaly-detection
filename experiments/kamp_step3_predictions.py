"""
KAMP 3번 과제 - E단계 2: 테스트 예측결과 파일 생성 (학습·추론 없음, 저장된 점수 CSV만 사용)

별도 테스트 데이터는 없으므로 '테스트 예측결과' = 우리가 정한 평가 구간의 예측이다.
  - 정상: 블록 교차검증에서 그 버스트를 학습·보정에 쓰지 않은 모델의 점수 (source = cv_oof, 시드 0~2)
  - 이상: 이상 파일은 학습·임곗값에 쓰이지 않았다.
          cv_fold_model = 블록 CV 폴드 모델(5폴드 x 3시드)의 점수,  deploy = 정상 전체로 학습한 배포 모델(3시드)의 점수
  - 판정 불가(길이 < 윈도우) 버스트와 CV 경계에서 버린 정상 버스트도 빠뜨리지 않고 status로 표시한다.
  - label(Equipment_state)은 평가용 열이다 (정상 0, 이상 1). 모델 입력이 아니다.

출력
  predictions_long.csv     : 버스트 x 모델(시드·폴드) 한 줄씩
  predictions_summary.csv  : 버스트 한 줄. 정상 = CV 폴드 밖 점수, 이상 = 배포 모델 점수 (대표 시드 0 + 3시드 경보 수)
  predictions_row.csv      : 행 단위(대표 시드). 그 행에서 끝나는 윈도우의 점수·임곗값·경보
                             (정상 = cv_dir/windows, 이상 = deploy_dir/models/*_anom_windows.npz)
  --data_dir를 주면 원본 Equipment_state(버스트 내 최댓값)를 평가용 열로 붙이고 파일 기준 라벨과 대조한다.
  마지막에 1단계 요약의 시드별 오경보와 일치하는지 점검한다.

실행:
  python kamp_step3_predictions.py --step0_dir <step0> --cv_dir <step1_w10> --deploy_dir <deploy 출력> \
      --out_dir <출력> --data_dir <데이터 폴더>
"""
import os, glob, argparse
import numpy as np
import pandas as pd

REP_SEED = 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step0_dir", required=True)
    ap.add_argument("--cv_dir", required=True, help="블록 CV 결과 폴더(scores/CNN_AE_*.csv 포함)")
    ap.add_argument("--deploy_dir", required=True, help="kamp_step3_deploy.py 출력 폴더")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--min_len", type=int, default=10)
    ap.add_argument("--data_dir", default=None, help="주면 원본 Equipment_state를 평가용 열로 붙이고 파일 기준 라벨과 대조")
    ap.add_argument("--rep_seed", type=int, default=REP_SEED)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    bt = pd.read_csv(os.path.join(args.step0_dir, "burst_table.csv"))
    bt["purged"] = bt.purged.astype(str).str.lower().eq("true")
    bt["label"] = (bt.file == "anomaly").astype(int)          # 파일 기준 라벨 (정상 0, 이상 1)
    eq = {}
    if args.data_dir:                                          # 원본 Equipment_state (평가용, 모델 입력 아님)
        for f, name in [("normal", "press_data_normal.csv"), ("anomaly", "outlier_data.csv")]:
            p = os.path.join(args.data_dir, name)
            if os.path.exists(p):
                eq[f] = pd.read_csv(p).Equipment_state.to_numpy()
    if eq:
        bt["equipment_state_max"] = [int(eq[r.file][r.start:r.end + 1].max()) if r.file in eq else np.nan
                                     for r in bt.itertuples()]
        mism = bt[bt.equipment_state_max != bt.label]
        print(f"[라벨 대조] 파일 기준 라벨과 Equipment_state(버스트 내 최댓값)가 다른 버스트: {len(mism)}개"
              + (f" → {mism.groupby('file').size().to_dict()}" if len(mism) else ""))
    else:
        bt["equipment_state_max"] = np.nan
    base = bt[["file", "burst_id", "start", "end", "length", "state", "label", "equipment_state_max", "purged"]].rename(
        columns={"start": "start_row", "end": "end_row"})

    # ---- CV 점수
    S = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(os.path.join(args.cv_dir, "scores", "CNN_AE_*.csv")))],
                  ignore_index=True)
    S = S[S.role.isin(["test", "anom"])].copy()
    S["source"] = np.where(S.role == "test", "cv_oof", "cv_fold_model")
    S["threshold"] = S.thr_q995
    cv = S[["file", "burst_id", "source", "seed", "fold", "score", "threshold", "alarm_s"]].copy()

    # ---- 배포 모델 점수 (이상 버스트)
    D = pd.read_csv(os.path.join(args.deploy_dir, "deploy_anomaly_scores.csv"))
    D["source"], D["fold"] = "deploy", np.nan
    dp = D[["file", "burst_id", "source", "seed", "fold", "score", "threshold", "alarm_s"]].copy()

    L = pd.concat([cv, dp], ignore_index=True)
    L["ratio"] = L.score / L.threshold
    L["alarm"] = L.score > L.threshold
    L.loc[~L.alarm, "alarm_s"] = np.nan
    L = L.merge(base, on=["file", "burst_id"], how="left")
    L["status"] = "judged"

    # ---- 점수가 없는 버스트: 판정 불가 / CV 경계 제외
    have = set(zip(L.file, L.burst_id))
    miss = base[[(f, b) not in have for f, b in zip(base.file, base.burst_id)]].copy()
    miss["status"] = np.where(miss.length < args.min_len, f"unjudgeable_short(<{args.min_len}rows)",
                              np.where((miss.file == "normal") & miss.purged, "cv_boundary_excluded", "not_scored"))
    miss["source"] = ""
    for c in ["seed", "fold", "score", "threshold", "ratio", "alarm_s"]:
        miss[c] = np.nan
    miss["alarm"] = np.nan
    cols = ["file", "burst_id", "start_row", "end_row", "length", "state", "label", "equipment_state_max", "status", "source",
            "seed", "fold", "score", "threshold", "ratio", "alarm", "alarm_s"]
    LONG = pd.concat([L, miss], ignore_index=True)[cols].sort_values(["file", "start_row", "source", "seed", "fold"])
    LONG.to_csv(os.path.join(args.out_dir, "predictions_long.csv"), index=False)

    # ---- 요약: 버스트 한 줄
    sel = pd.concat([L[(L.file == "normal") & (L.source == "cv_oof")], L[(L.file == "anomaly") & (L.source == "deploy")]])
    rows = []
    for (f, b), g in sel.groupby(["file", "burst_id"]):
        r0 = g[g.seed == args.rep_seed].iloc[0]
        rows.append(dict(file=f, burst_id=b, source=r0.source, ratio_seed0=r0.ratio, alarm_seed0=bool(r0.alarm),
                         alarm_s_seed0=r0.alarm_s, n_alarm_seeds=int(g.alarm.sum()), n_seeds=int(g.seed.nunique()),
                         ratio_max_over_seeds=g.ratio.max()))
    SUM = base.merge(pd.DataFrame(rows), on=["file", "burst_id"], how="left")
    SUM["status"] = np.where(SUM.source.notna(), "judged",
                             np.where(SUM.length < args.min_len, f"unjudgeable_short(<{args.min_len}rows)",
                                      np.where((SUM.file == "normal") & SUM.purged, "cv_boundary_excluded", "not_scored")))
    SUM = SUM.drop(columns="purged")
    SUM.to_csv(os.path.join(args.out_dir, "predictions_summary.csv"), index=False)

    # ---- 행 단위: 그 행에서 끝나는 윈도우의 점수·경보 (대표 시드). 정상 = CV 폴드 밖, 이상 = 배포 모델
    start_of = dict(zip(zip(bt.file, bt.burst_id), bt.start))
    rows_r = []
    for f in sorted(glob.glob(os.path.join(args.cv_dir, "windows", f"CNN_AE_s{args.rep_seed}_f*.npz"))):
        z = np.load(f)
        thr = float(z["thr"])
        fold = int(os.path.basename(f).split("_f")[-1].split(".")[0])
        for sc, ow, po in zip(z["test_score"], z["test_owner"], z["test_pos"]):
            b = int(z["test_burst"][ow])
            rows_r.append(("normal", start_of[("normal", b)] + int(po), b, "cv_oof", fold, float(sc), thr))
    dz = os.path.join(args.deploy_dir, "models", f"CNN_AE_deploy_s{args.rep_seed}_anom_windows.npz")
    if os.path.exists(dz):
        z = np.load(dz)
        thr = float(z["thr"])
        for sc, ow, po in zip(z["anom_score"], z["anom_owner"], z["anom_pos"]):
            b = int(z["anom_burst"][ow])
            rows_r.append(("anomaly", start_of[("anomaly", b)] + int(po), b, "deploy", np.nan, float(sc), thr))
    else:
        print("주의: 배포 모델 윈도우 점수 파일이 없어 행 단위 파일에 이상 행이 빠집니다:", dz)
    R = pd.DataFrame(rows_r, columns=["file", "row", "burst_id", "source", "fold", "window_score", "threshold"])
    R["ratio"] = R.window_score / R.threshold
    R["alarm"] = R.window_score > R.threshold
    R["seed"] = args.rep_seed
    R = R.sort_values(["file", "row"])
    R.to_csv(os.path.join(args.out_dir, "predictions_row.csv"), index=False)
    print(f"행 단위 파일: {len(R)}행 (윈도우 끝 행만 기록. 버스트 첫 {args.min_len - 1}행과 판정 불가 버스트는 행이 없음)")

    j = SUM[SUM.status == "judged"]
    n, a = j[j.label == 0], j[j.label == 1]
    print(f"버스트 {len(SUM)}개 | judged {len(j)} (정상 {len(n)}, 이상 {len(a)}) | "
          f"판정 불가 {int(SUM.status.str.startswith('unjudgeable').sum())} | CV 경계 제외 {int((SUM.status == 'cv_boundary_excluded').sum())}")
    print(f"대표 시드 {args.rep_seed}: 정상 오경보 {int(n.alarm_seed0.sum())}/{len(n)} | 이상 탐지 {int(a.alarm_seed0.sum())}/{len(a)}")
    fa_seed = sel[(sel.file == 'normal')].groupby('seed').alarm.sum().astype(int)
    print("시드별 정상 오경보:", fa_seed.to_dict(),
          "| 시드별 이상 탐지(배포):", sel[(sel.file == 'anomaly')].groupby('seed').alarm.sum().astype(int).to_dict())

    # ---- 일관성 점검: 1단계 요약의 시드별 오경보와 같아야 함 (같은 점수 파일을 다시 읽는 것)
    ms = os.path.join(args.cv_dir, "step1_model_summary.csv")
    if os.path.exists(ms):
        M = pd.read_csv(ms)
        ref = str(M[M.model == "CNN_AE"].fa_per_seed.iloc[0])
        now = "/".join(str(v) for v in fa_seed.sort_index().to_numpy())
        print(f"[일관성] 1단계 요약 오경보 {ref} vs 이 파일 {now} → {'일치' if ref == now else '불일치! 확인 필요'}")
    print("저장 완료:", args.out_dir)


if __name__ == "__main__":
    main()
