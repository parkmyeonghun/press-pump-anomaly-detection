"""
KAMP 3번 과제 - 사이클 앞부분 점수 상승의 원인 분해 (학습·추론 없음)

질문: 사이클 앞부분 윈도우의 높은 재구성 오차는
  (가) 롤링 피처(Vib_Corr, Curr_P2P)의 워밍업 아티팩트인가
       kamp_v7_experiments.feature_engineering: rolling(window=10, min_periods=1), 버스트별 계산, NaN은 0
       → 버스트 0~8행은 표본 1~9개로 계산됨(0행 Vib_Corr = 0, Curr_P2P = 0)
  (나) 원신호(AI0, AI1, AI2) 자체가 사이클 시작에서 다르게 움직이는 물리적 과도 구간인가

[A] 입력 피처 직접 확인 (모델 없음): 길이 >= MIN_LEN 정상 버스트의 행 위치별 피처 중앙값·표준편차
    - 롤링 피처만 0~8행에서 튀고 9행부터 평평 → (가)
    - 원신호도 시작부에서 서서히 변하며 한동안 유지 → (나)
[B] 모델 오차 분해 (step1 windows npz): 윈도우가 워밍업 행(0~8)을 포함하는지로 경계를 나눔
    - 경계 = 끝 위치 SEQ+8 (10행 윈도우 18, 20행 윈도우 28). 이보다 앞은 워밍업 행 포함
    - 길이 >= MIN_LEN 버스트만 사용 (두 구간의 버스트 모집단을 같게)
    - 경계에서 롤링 피처 오차가 계단식으로 떨어지고 원신호 오차는 평평하면 (가)
    - 단, 오토인코더는 병목을 공유하므로 피처별 오차는 독립이 아님 → 주원인에 대한 힌트까지만
읽는 기준은 실행 전 고정 (10/3 11:50)

실행:
  python kamp_step2f_poschannel.py --dirs <step1_w10> <step1> \
      --data_dir <기본> --orig_outlier <outlier csv> --step0_dir <step0> --scripts_dir <scripts 폴더>
  ([A]가 필요 없으면 --data_dir 이하를 생략)
"""
import os, sys, glob, json, argparse
import numpy as np
import pandas as pd

pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 100)
FEAT = ["AI0_Vibration", "AI1_Vibration", "AI2_Current", "Vib_Corr", "Curr_P2P"]
ROLL = 10            # kamp_v7_experiments.feature_engineering의 window 기본값


def input_check(args):
    sys.path.insert(0, args.scripts_dir)
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import inspect
    import kamp_v7_experiments as k7
    src = inspect.getsource(k7.feature_engineering)
    print("feature_engineering 기본 window =", inspect.signature(k7.feature_engineering).parameters["window"].default,
          "| min_periods=1 사용:", "min_periods=1" in src)
    orig = args.orig_outlier or glob.glob(os.path.join(args.data_dir, "*.zip"))[0]
    Xn, _, _, _ = k7.load(args.data_dir, orig)          # 열: AI0, AI1, AI2(절댓값), Vib_Corr, Curr_P2P
    bt = pd.read_csv(os.path.join(args.step0_dir, "burst_table.csv"))
    nb = bt[(bt.file == "normal") & (bt.length >= args.min_len)]
    L = args.min_len
    P = np.stack([Xn[r.start:r.start + L] for r in nb.itertuples()])      # (버스트, L, 5)
    ref = slice(ROLL + 10, L)                                            # 기준: 워밍업이 끝나고 충분히 지난 구간
    med = pd.DataFrame(np.median(P, axis=0), columns=FEAT)
    sd = pd.DataFrame(P.std(axis=0), columns=FEAT)
    print("=" * 30, f"[A] 입력 피처: 길이 >= {L} 정상 버스트 {len(nb)}개, 행 위치별 (기준 구간 = {ref.start}~{L - 1}행)")
    print("위치별 중앙값")
    print(med.iloc[:ROLL + 6].round(3).to_string())
    print(f"기준 구간 중앙값: {med.iloc[ref].median().round(3).to_dict()}")
    print("\n위치별 표준편차 / 기준 구간 표준편차")
    print((sd.iloc[:ROLL + 6] / sd.iloc[ref].median()).round(2).to_string())
    print("  읽는 법: 롤링 피처만 0~8행에서 크게 벗어나고 9행부터 1 근처 → 워밍업 아티팩트. 원신호도 시작부에서 벗어나면 물리적 과도\n")


def model_check(args):
    for d in args.dirs:
        seq = int(json.load(open(os.path.join(d, "step1_config.json"))).get("seq", 20))
        bnd = seq + ROLL - 2                     # 끝 위치 >= bnd 인 윈도우는 워밍업 행(0~ROLL-2)을 포함하지 않음
        frames = []
        for f in sorted(glob.glob(os.path.join(d, "windows", "CNN_AE_*.npz"))):
            z = np.load(f)
            df = pd.DataFrame(z["test_ch"], columns=FEAT)
            df["pos"], df["own"] = z["test_pos"], z["test_owner"]
            df["file"] = os.path.basename(f)
            n_win = df.groupby(["file", "own"]).pos.transform("size")
            df["blen"] = n_win + seq - 1                         # 버스트 길이 = 윈도우 수 + SEQ - 1
            frames.append(df)
        D = pd.concat(frames, ignore_index=True)
        D = D[D.blen >= args.min_len]
        D["part"] = np.where(D.pos < bnd, "warmup", "stable")
        med = D.groupby("part")[FEAT].median()
        ratio = med.loc["warmup"] / med.loc["stable"]
        mean = D.groupby("part")[FEAT].mean()
        inc = (mean.loc["warmup"] - mean.loc["stable"]).clip(lower=0)
        share = inc / inc.sum() if inc.sum() > 0 else inc
        n_b = D.groupby("file").own.nunique().sum()
        print("=" * 30, f"[B] 윈도우 {seq}행: 경계 = 끝 위치 {bnd} (이전은 워밍업 행 포함), "
              f"길이 >= {args.min_len} 버스트 {n_b}개(폴드·시드 합), 윈도우 {len(D)}개")
        print(pd.DataFrame({"warmup_median": med.loc["warmup"], "stable_median": med.loc["stable"],
                            "warmup/stable": ratio, "share_of_excess(mean)": share}).round(5).to_string())
        edges = sorted({seq - 1, seq + 2, seq + 5, bnd - 2, bnd, bnd + 3, bnd + 8, args.min_len + 1})
        D["bin"] = pd.cut(D.pos, edges, right=False)
        print(f"\n끝 위치 구간별 피처 오차 중앙값 (stable 대비 배수). 경계 {bnd}에서 계단이 있는지 볼 것")
        print((D.groupby("bin", observed=True)[FEAT].median() / med.loc["stable"]).round(2).to_string())
        print("  주의: 오토인코더는 병목을 공유하므로 피처별 오차는 독립이 아님 → 주원인에 대한 힌트까지만\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--min_len", type=int, default=30, help="두 윈도우 모두 워밍업·안정 구간을 갖도록 30행 이상")
    ap.add_argument("--data_dir", default=None)
    ap.add_argument("--orig_outlier", default=None)
    ap.add_argument("--step0_dir", default=None)
    ap.add_argument("--scripts_dir", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
    args = ap.parse_args()
    if args.data_dir and args.step0_dir:
        input_check(args)
    model_check(args)


if __name__ == "__main__":
    main()
