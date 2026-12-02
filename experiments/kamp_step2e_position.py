"""
KAMP 3번 과제 - 버스트 안 위치별 점수 점검 (학습·추론 없음, step1 windows/*.npz만 사용)

질문: 10행 모델의 임곗값(보정 버스트 최댓값의 Q995)이 '사이클 앞부분 윈도우'의 높은 점수에 끌려 올라가서
      사이클 중간에서는 보수적으로 작동하는가? (D2 보조에서 10행 배수 c ≈ 0.4~0.5, 20행 ≈ 0.9~1.0)
확인: 정상 평가 버스트에서 윈도우 끝 위치(버스트 내 행)를 앞부분(< 20행) / 중간 이후(>= 20행)로 나눠
      ① 버스트 최고 점수 윈도우가 앞부분에 있는 비율 ② 경보 윈도우가 앞부분에 있는 비율
      ③ 위치 구간별 점수/임곗값 분위수 를 10행·20행으로 비교한다. (20행은 첫 윈도우가 19행에서 끝나므로 앞부분 = 19행 하나)

실행: python kamp_step2e_position.py --dirs <step1_w10> <step1>
"""
import os, glob, json, argparse
import numpy as np
import pandas as pd

pd.set_option("display.width", 250)
EDGES = [0, 10, 15, 20, 30, 40, 51]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--early", type=int, default=20, help="앞부분 = 윈도우 끝 행 위치 < early")
    args = ap.parse_args()
    summ, bins = [], []
    for d in args.dirs:
        seq = int(json.load(open(os.path.join(d, "step1_config.json"))).get("seq", 20))
        for f in sorted(glob.glob(os.path.join(d, "windows", "CNN_AE_*.npz"))):
            z = np.load(f)
            s, own, pos, thr = z["test_score"], z["test_owner"], z["test_pos"], float(z["thr"])
            r = s / thr
            df = pd.DataFrame(dict(r=r, own=own, pos=pos))
            arg = df.loc[df.groupby("own").r.idxmax()]
            al = df[df.r > 1]
            summ.append(dict(seq=seq, file=os.path.basename(f),
                             win_early_share=(df.pos < args.early).mean(),
                             max_in_early=(arg.pos < args.early).mean(),
                             alarm_windows=len(al), alarm_in_early=(al.pos < args.early).mean() if len(al) else np.nan,
                             early_q99=df[df.pos < args.early].r.quantile(.99),
                             late_q99=df[df.pos >= args.early].r.quantile(.99)))
            df["bin"] = pd.cut(df.pos, EDGES, right=False)
            b = df.groupby("bin", observed=True).r.agg(n="size", median="median", q99=lambda x: x.quantile(.99), max="max")
            b["seq"] = seq
            bins.append(b.reset_index())
    S = pd.DataFrame(summ)
    print("=" * 30, f"앞부분(윈도우 끝 < {args.early}행) 비중 — 폴드·시드 평균")
    print(S.groupby("seq")[["win_early_share", "max_in_early", "alarm_in_early", "early_q99", "late_q99"]].mean().round(3).to_string())
    print("경보 윈도우 수 합:", S.groupby("seq").alarm_windows.sum().to_dict())
    print("  읽는 법: max_in_early가 win_early_share보다 훨씬 크면 버스트 최고 점수가 앞부분에 몰린다는 뜻")
    B = pd.concat(bins)
    print("\n" + "=" * 30, "윈도우 끝 위치 구간별 점수/임곗값 (폴드·시드 통합)")
    print(B.groupby(["seq", "bin"], observed=True)[["n", "median", "q99", "max"]]
          .agg({"n": "sum", "median": "median", "q99": "median", "max": "max"}).round(3).to_string())


if __name__ == "__main__":
    main()
